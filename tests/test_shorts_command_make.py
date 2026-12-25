"""`shorts.py make`: assets in, a checked and fixed video out. The format, checks and fix are stand-ins, so the
tests do not move when the real libraries grow; one test runs against whatever checks and fixes exist."""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

READY = all(importlib.util.find_spec(name) for name in ("numpy", "cv2", "PIL")) and shutil.which("ffmpeg") \
    and shutil.which("ffprobe")

if READY:
    from shorts import cli
    from shorts.checks import Check, failed, passed, skipped
    from shorts.checks import registry as checks
    from shorts.commands.make import load_assets
    from shorts.fixes import Fix
    from shorts.fixes import registry as fixes
    from shorts.formats import Format
    from shorts.formats import registry as formats
    from shorts.library import locked
    from shorts.render import render
    from shorts.timeline import Clip, Text, Timeline, Track
    from shorts_media import ffmpeg

FORMAT = "test_make_stills"


def _build(assets, options):
    """The pictures one after another over the song; the seed picks which comes first."""
    pictures = [a for a in assets if a.kind == "image"]
    first = options["seed"] % len(pictures) if not options.get("same") else 0
    ordered = pictures[first:] + pictures[:first]
    seconds = options.get("seconds", 1.0)
    each = seconds / len(ordered)
    width, height = options.get("size", (270, 480))
    return Timeline(clips=[Clip(a.path, i * each, each, motion="zoom_in") for i, a in enumerate(ordered)],
                    texts=[Text(options["title"], 0, each, role="hook")] if options.get("title") else [],
                    tracks=[Track(a.path) for a in assets if a.kind == "audio"],
                    width=width, height=height, fps=options.get("fps", 10), meta={"format": FORMAT})


def _marked(media):
    if media.probe.get("format", {}).get("tags", {}).get("comment") == "repaired":
        return passed()
    return failed("not repaired yet", fixes=("test.repair",))


def _repair(media, out):
    ffmpeg("-i", str(media.path), "-map", "0", "-c", "copy", "-metadata", "comment=repaired", str(out))
    return True


def _useless(media, out):
    shutil.copyfile(media.path, out)
    return True


@unittest.skipUnless(READY, "needs ffmpeg, numpy, opencv and Pillow")
class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name).resolve()
        cls.media = cls.dir / "media"
        cls.media.mkdir()
        for name, color in (("a.png", "red"), ("b.png", "green"), ("c.png", "blue")):
            ffmpeg("-f", "lavfi", "-i", f"color=c={color}:size=270x480", "-frames:v", "1", str(cls.media / name))
        ffmpeg("-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=8", str(cls.media / "song.wav"))
        (cls.media / "b.meta.json").write_text(json.dumps(
            {"ai_generated": True, "credit": "A. Maker", "license": "CC0"}), encoding="utf-8")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        formats.all()
        formats.add(FORMAT, Format(FORMAT, "stand-in", _build, ("image",)))
        self.addCleanup(formats._items.pop, FORMAT)
        self.out = self.dir / self.id().rsplit(".", 1)[-1]
        self.library = self.dir / "no-library-here"

    def stand_ins(self, check_list, fix_list=()):
        for registry, items in ((checks, check_list), (fixes, fix_list)):
            registry.all()
            for attribute, value in (("_items", {item.id: item for item in items}), ("broken", {})):
                patch = mock.patch.object(registry, attribute, value)
                patch.start()
                self.addCleanup(patch.stop)

    def make(self, *extra, assets=None, out=None, ident=FORMAT):
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            code = cli.main(["make", ident, "--assets", *map(str, assets or [self.media]),
                             "-o", str(out or self.out), *extra])
        return code, printed.getvalue()

    def read(self, name):
        return json.loads((self.out / name).read_text(encoding="utf-8"))


def _check(ident, run):
    return Check(ident, "content", "stand-in", run, ("video",))


class Command(Base):
    def test_video_meta_and_reports_are_written(self):
        self.stand_ins([_check("test.ok", lambda media: passed()),
                        _check("test.model", lambda media: skipped("no model"))])
        code, printed = self.make("--title", "Three Colors!", "--platform", "tiktok")
        self.assertEqual(code, 0, printed)
        self.assertEqual(sorted(p.name for p in self.out.iterdir()),
                         [f"three-colors-s0.{end}" for end in ("meta.json", "mp4", "report.json", "report.md")])
        meta = self.read("three-colors-s0.meta.json")
        self.assertEqual((meta["format"], meta["title"], meta["platform"], meta["seed"]),
                         (FORMAT, "Three Colors!", "tiktok", 0))
        self.assertEqual(len(meta["timeline"]["clips"]), 3)
        self.assertIs(meta["ai_generated"], True)           # one picture's sidecar says so
        self.assertEqual(meta["credits"], [{"path": str(self.media / "b.png"), "source": "local", "license": "CC0",
                                            "credit": "A. Maker", "ai_generated": True}])
        self.assertNotIn("ai_disclosure", meta)             # never promised for the person who posts
        report = self.read("three-colors-s0.report.json")
        self.assertEqual((report["verdict"], report["platform"]), ("pass", "tiktok"))
        self.assertEqual(Path(report["path"]), self.out / "three-colors-s0.mp4")
        self.assertEqual(report["results"]["test.model"]["status"], "skip")
        self.assertIn("skipped, not passed: test.model", printed)

    def test_ai_flag_is_unknown_false_or_true_as_the_assets_say(self):
        self.stand_ins([_check("test.ok", lambda media: passed())])
        plain = [self.media / "a.png"]
        for extra, expected in (((), None), (("--not-ai",), False), (("--ai",), True)):
            self.make(*extra, assets=plain)
            self.assertIs(self.read(f"{FORMAT.replace('_', '-')}-s0.meta.json")["ai_generated"], expected)
        self.make("--not-ai", assets=[self.media / "b.png"])          # its sidecar says true
        self.assertIs(self.read(f"{FORMAT.replace('_', '-')}-s0.meta.json")["ai_generated"], True)

    def test_what_the_library_knows_about_a_file_is_kept(self):
        self.stand_ins([_check("test.ok", lambda media: passed())])
        library = self.out / "library"
        with locked(library) as held:
            held.ingest([self.media / "c.png"], ai_generated=True, credit="C. Painter")
            held.save()
        self.make("--library", str(library), "--title", "kept", assets=[self.media / "c.png"])
        meta = self.read("kept-s0.meta.json")
        self.assertIs(meta["ai_generated"], True)
        self.assertEqual(meta["credits"][0]["credit"], "C. Painter")
        code, printed = self.make("--library", str(self.library))     # asked for, and not there
        self.assertEqual(code, 2)
        self.assertIn("catalog.json", printed)


    def test_no_credit_record_says_not_ai_when_the_video_is_unknown(self):
        self.stand_ins([_check("test.ok", lambda media: passed())])
        folder = self.out / "mixed"
        folder.mkdir(parents=True)
        for name in ("a.png", "c.png"):
            shutil.copy(self.media / name, folder / name)
        (folder / "a.meta.json").write_text('{"ai_generated": false, "license": "CC0"}', encoding="utf-8")
        code, printed = self.make("--title", "mixed", assets=[folder])
        self.assertEqual(code, 0, printed)
        meta = self.read("mixed-s0.meta.json")
        self.assertIsNone(meta["ai_generated"])
        self.assertEqual([c["license"] for c in meta["credits"]], ["CC0"])
        self.assertNotIn("ai_generated", meta["credits"][0])

    def test_files_with_the_same_bytes_share_what_is_known(self):
        self.out.mkdir()
        for name in ("a.png", "b.png"):
            shutil.copy(self.media / "a.png", self.out / name)
        (self.out / "a.meta.json").write_text('{"ai_generated": true, "credit": "X", "license": "CC-BY"}',
                                              encoding="utf-8")
        assets = load_assets([self.out / "b.png", self.out / "a.png"], ai_generated=False)
        self.assertEqual([(a.ai_generated, a.credit, a.license) for a in assets], [(True, "X", "CC-BY")] * 2)

    def test_the_same_command_twice_leaves_its_own_video_out(self):
        self.stand_ins([_check("test.ok", lambda media: passed())])
        project = self.out / "project"
        project.mkdir(parents=True)
        shutil.copy(self.media / "a.png", project / "a.png")
        for turn in range(2):
            code, printed = self.make("--title", "again", assets=[project], out=project / "shorts-out")
            self.assertEqual(code, 0, printed)
        self.assertIn("again-s0.mp4: a finished video", printed)
        video = project / "shorts-out" / "again-s0.mp4"
        video.with_suffix(".report.json").unlink()                  # the plan in its details is enough
        self.assertEqual([Path(a.path).name for a in load_assets([project])], ["a.png"])
        self.assertIn("again-s0.mp4", [Path(a.path).name for a in load_assets([project, video])])

    def test_ai_disclosure_is_recorded_only_when_asked_for(self):
        self.stand_ins([_check("test.told", lambda media: passed() if media.meta.get("ai_disclosure") is True
                               else failed("not disclosed"))])
        self.assertEqual(self.make("--title", "quiet", "--ai")[0], 1)
        code, printed = self.make("--title", "told", "--ai", "--ai-disclosure")
        self.assertEqual(code, 0, printed)
        self.assertIs(self.read("told-s0.meta.json")["ai_disclosure"], True)


class Links(Base):
    def setUp(self):
        super().setUp()
        self.stand_ins([_check("test.ok", lambda media: passed())])
        self.store, self.given = self.out / "store", self.out / "given"
        self.store.mkdir(parents=True)
        self.given.mkdir()
        self.made = self.out / "made"

    def used(self, *extra):
        code, printed = self.make("--title", "linked", *extra, assets=[self.given], out=self.made)
        self.assertEqual(code, 0, printed)
        return json.loads((self.made / "linked-s0.meta.json").read_text(encoding="utf-8"))

    def test_details_beside_a_link_and_beside_its_target_are_both_read(self):
        shutil.copy(self.media / "a.png", self.store / "0f3a")          # no extension: the link's name has it
        (self.given / "x.png").symlink_to(self.store / "0f3a")
        (self.given / "x.meta.json").write_text(json.dumps({"credit": "A. Maker", "license": "CC-BY"}),
                                                encoding="utf-8")
        (self.store / "0f3a.meta.json").write_text(json.dumps({"ai_generated": True, "url": "https://example.org/x"}),
                                                   encoding="utf-8")
        meta = self.used("--not-ai")
        self.assertIs(meta["ai_generated"], True)
        self.assertEqual(meta["credits"], [{"path": str(self.given / "x.png"), "source": "local", "license": "CC-BY",
                                            "credit": "A. Maker", "url": "https://example.org/x",
                                            "ai_generated": True}])

    def test_a_link_without_an_extension_to_a_picture_is_drawn_as_a_still(self):
        (self.given / "nameless").symlink_to(self.media / "a.png")
        clip = Clip(str(self.given / "nameless"), 0, 0.5)
        video = render(Timeline(clips=[clip], width=270, height=480, fps=10), self.made / "still.mp4")
        self.assertTrue(video.is_file())

    def test_linked_folders_are_searched_once(self):
        shutil.copy(self.media / "a.png", self.store / "z.png")
        (self.given / "sub").symlink_to(self.store, target_is_directory=True)
        (self.given / "again").symlink_to(self.store, target_is_directory=True)
        (self.store / "up").symlink_to(self.given, target_is_directory=True)
        self.assertEqual(len(self.used()["timeline"]["clips"]), 1)

    def test_details_beside_a_link_are_never_written_over(self):
        (self.given / "me-s0.png").symlink_to(self.media / "a.png")
        (self.given / "me-s0.meta.json").write_text('{"credit": "mine"}', encoding="utf-8")
        code, printed = self.make("--title", "me", assets=[self.given], out=self.given)
        self.assertEqual(code, 2, printed)
        self.assertIn("would overwrite", printed)
        self.assertEqual((self.given / "me-s0.meta.json").read_text(encoding="utf-8"), '{"credit": "mine"}')


class CheckAndFix(Base):
    def test_a_fix_that_helps_is_in_the_final_video_and_one_that_does_not_is_listed(self):
        self.stand_ins([_check("test.marked", _marked)],
                       [Fix("test.useless", "x", _useless, ("test.marked",), 10),
                        Fix("test.repair", "x", _repair, ("test.marked",), 20)])
        code, printed = self.make("--title", "fixed")
        self.assertEqual(code, 0, printed)
        probe = json.loads(subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_format", "-of", "json", str(self.out / "fixed-s0.mp4")]))
        self.assertEqual(probe["format"]["tags"]["comment"], "repaired")
        report = self.read("fixed-s0.report.json")
        self.assertEqual((report["before"]["verdict"], report["verdict"]), ("fail", "pass"))
        self.assertEqual(report["fixes_applied"], ["test.repair"])
        self.assertEqual([r["id"] for r in report["fixes_rejected"]], ["test.useless"])
        self.assertEqual(self.read("fixed-s0.meta.json")["fixes_applied"], ["test.repair"])
        self.assertIn("applied `test.repair`", (self.out / "fixed-s0.report.md").read_text(encoding="utf-8"))

    def test_a_video_that_still_fails_is_written_and_says_so(self):
        self.stand_ins([_check("test.bad", lambda media: failed("still wrong"))])
        code, printed = self.make("--title", "bad")
        self.assertEqual(code, 1, printed)
        self.assertTrue((self.out / "bad-s0.mp4").is_file())
        self.assertEqual(self.read("bad-s0.report.json")["verdict"], "fail")
        self.assertIn("fail: test.bad still wrong", printed)

    def test_nothing_checked_is_not_success(self):
        self.stand_ins([])
        code, printed = self.make()
        self.assertEqual(code, 1, printed)
        self.assertIn("nothing was checked", printed)


class Variants(Base):
    def setUp(self):
        super().setUp()
        self.stand_ins([_check("test.ok", lambda media: passed())])

    def test_each_seed_is_its_own_video(self):
        code, printed = self.make("--variants", "3", "--seed", "4", "--title", "v")
        self.assertEqual(code, 0, printed)
        firsts = [Path(self.read(f"v-s{seed}.meta.json")["timeline"]["clips"][0]["src"]).name for seed in (4, 5, 6)]
        self.assertEqual(firsts, ["b.png", "c.png", "a.png"])
        self.assertEqual(len(list(self.out.glob("*.mp4"))), 3)

    def test_a_seed_that_breaks_does_not_lose_the_others(self):
        def build(assets, options):
            if options["seed"] == 1:
                raise TypeError("broken for this seed")
            return _build(assets, options)

        with mock.patch.dict(formats._items, {FORMAT: Format(FORMAT, "stand-in", build, ("image",))}):
            code, printed = self.make("--variants", "3", "--title", "v")
        self.assertEqual(code, 2, printed)
        self.assertIn("error: seed 1: TypeError: broken for this seed", printed)
        self.assertEqual(sorted(p.name for p in self.out.glob("*.mp4")), ["v-s0.mp4", "v-s2.mp4"])

    def test_a_seed_that_changes_nothing_is_not_rendered_again(self):
        code, printed = self.make("--variants", "3", "--option", "same=true")
        self.assertEqual(code, 0, printed)
        self.assertEqual(len(list(self.out.glob("*.mp4"))), 1)
        self.assertIn("seed 2: the same plan as seed 0, not made again", printed)


class Refusals(Base):
    def setUp(self):
        super().setUp()
        self.stand_ins([_check("test.ok", lambda media: passed())])

    def test_wrong_requests_write_nothing(self):
        for arguments, kwargs, expected in (
                ((), {"ident": "nonsense"}, "no format called"),
                ((), {"assets": [self.media / "song.wav"]}, "needs at least one image"),
                ((), {"assets": [self.media / "missing.png"]}, "No such file"),
                (("--variants", "0"), {}, "--variants"),
                (("--option", "seed=3"), {}, "use --seed"),
                (("--option", "fps=0"), {}, "cannot be drawn")):
            code, printed = self.make(*arguments, **kwargs)
            self.assertEqual(code, 2, printed)
            self.assertIn(expected, printed)
            self.assertEqual(list(self.out.glob("*")), [])

    def test_a_plan_that_cannot_be_drawn_leaves_the_earlier_video(self):
        self.make("--title", "keep")
        before = {p.name: p.read_bytes() for p in self.out.iterdir()}
        code, _ = self.make("--title", "keep", "--option", "fps=0")
        self.assertEqual(code, 2)
        self.assertEqual({p.name: p.read_bytes() for p in self.out.iterdir()}, before)

    def test_an_asset_is_never_written_over(self):
        folder = self.out
        folder.mkdir()
        shutil.copy(self.media / "a.png", folder / "me-s0.png")
        (folder / "me-s0.meta.json").write_text('{"credit": "mine"}', encoding="utf-8")
        code, printed = self.make("--title", "me", assets=[folder / "me-s0.png"])
        self.assertEqual(code, 2)
        self.assertIn("would overwrite", printed)
        self.assertEqual((folder / "me-s0.meta.json").read_text(encoding="utf-8"), '{"credit": "mine"}')
        self.assertFalse((folder / "me-s0.mp4").exists())


class RealChecks(Base):
    def test_the_quality_library_as_it_is_reports_on_the_video(self):
        with mock.patch.dict(os.environ, {"SHORTS_OFFLINE": "1"}):      # a check with a model never downloads it
            code, printed = self.make("--title", "real", "--seconds", "3.2", "--option", "size=[720,1280]",
                                      "--option", "fps=24")
        self.assertIn(code, (0, 1), printed)
        report = self.read("real-s0.report.json")
        self.assertEqual(code, 1 if report["verdict"] in ("fail", "unchecked") else 0)
        self.assertEqual(set(report["results"]), set(checks.all()))
        self.assertEqual(report["results"]["delivery.frame"]["measured"], "720x1280")


if __name__ == "__main__":
    unittest.main()

"""`shorts.py factory`: a folder of raw material in, the best post kits and a summary of the rest out. The formats,
checks and fix are stand-ins, so the tests do not move when the real libraries grow; the two compliance checks
about rights and AI are the real ones."""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

READY = all(importlib.util.find_spec(name) for name in ("numpy", "cv2", "PIL")) and shutil.which("ffmpeg") \
    and shutil.which("ffprobe")

if READY:
    from shorts import cli
    from shorts.checks import Check, failed, passed, skipped, warned
    from shorts.checks import registry as checks
    from shorts.commands.factory import _best_first
    from shorts.fixes import Fix
    from shorts.fixes import registry as fixes
    from shorts.formats import Format
    from shorts.formats import registry as formats
    from shorts.timeline import Clip, Timeline, Track
    from shorts_media import ffmpeg


def _stills(ident, motion):
    """A stand-in format: the pictures one after another over the song; the seed picks which comes first."""
    def build(assets, options):
        pictures = [a for a in assets if a.kind == "image"]
        first = options["seed"] % len(pictures)
        ordered = pictures[first:] + pictures[:first]
        each = 1.0 / len(ordered)
        return Timeline(clips=[Clip(a.path, i * each, each, motion=motion) for i, a in enumerate(ordered)],
                        tracks=[Track(a.path) for a in assets if a.kind == "audio"],
                        width=270, height=480, fps=10, meta={"format": ident})
    return Format(ident, "stand-in", build, ("image",))


def _missing_package(assets, options):
    raise ModuleNotFoundError("No module named 'somepackage'", name="somepackage")


def _check(ident, run):
    return Check(ident, "content", "stand-in", run, ("video",))


def _ok():
    return _check("test.ok", lambda media: passed())


def _marked(media):
    if media.probe.get("format", {}).get("tags", {}).get("comment") == "repaired":
        return passed()
    return failed("not repaired yet", fixes=("test.repair",))


def _repair(media, out):
    ffmpeg("-i", str(media.path), "-map", "0", "-c", "copy", "-metadata", "comment=repaired", str(out))
    return True


@unittest.skipUnless(READY, "needs ffmpeg, numpy, opencv and Pillow")
class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name).resolve()
        cls.source = cls.dir / "source"
        cls.source.mkdir()
        for name, color in (("a.png", "red"), ("b.png", "green")):
            ffmpeg("-f", "lavfi", "-i", f"color=c={color}:size=270x480", "-frames:v", "1", str(cls.source / name))
        ffmpeg("-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=4", str(cls.source / "song.wav"))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        self.home = self.dir / self.id().rsplit(".", 1)[-1]
        self.inbox, self.out = self.home / "inbox", self.home / "out"
        shutil.copytree(self.source, self.inbox)
        self.formats([_stills("slides", "zoom_in"), _stills("pulse", "zoom_out")])
        self.stand_ins(checks, [_ok()])
        self.stand_ins(fixes, [])

    def stand_ins(self, registry, items):
        registry.all()
        for attribute, value in (("_items", {item.id: item for item in items}), ("broken", {})):
            patch = mock.patch.object(registry, attribute, value)
            patch.start()
            self.addCleanup(patch.stop)

    def formats(self, items):
        self.stand_ins(formats, items)

    def factory(self, *extra, inbox=None, out=None, library="library"):
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            code = cli.main(["factory", "--inbox", str(inbox or self.inbox), "--out", str(out or self.out),
                             "--library", str(self.home / library), *extra])
        return code, printed.getvalue()

    def summary(self, out=None, number=""):
        path = (out or self.out) / f"factory-{date.today().isoformat()}{number}.json"
        return json.loads(path.read_text(encoding="utf-8"))

    def folders(self, out=None):
        return sorted(p.name for p in (out or self.out).iterdir() if p.is_dir())

    def why(self, summary=None):
        return {item["what"]: item["why"] for item in (summary or self.summary())["rejected"]}


class Factory(Base):
    def test_kits_are_written_and_everything_left_out_is_named(self):
        shutil.copyfile(self.inbox / "a.png", self.inbox / "z-copy.png")
        (self.inbox / "broken.png").write_bytes(b"not a picture")
        (self.inbox / "notes.txt").write_text("ideas", encoding="utf-8")
        (self.inbox / "old.mp4").write_bytes(b"an earlier video")
        (self.inbox / "old.report.json").write_text("{}", encoding="utf-8")
        clips = Format("clips_only", "stand-in", _stills("clips_only", "none").build, ("video",))
        self.formats([_stills("slides", "zoom_in"), _stills("pulse", "zoom_out"), clips,
                      Format("needs_package", "stand-in", _missing_package)])

        code, printed = self.factory("--count", "2")

        self.assertEqual(code, 0, printed)
        data = self.summary()
        self.assertEqual({kit["format"] for kit in data["kits"]}, {"slides", "pulse"})
        self.assertEqual(self.folders(), sorted(kit["folder"] for kit in data["kits"]))
        for kit in data["kits"]:
            for name in ("video.mp4", "thumbnail.jpg", "post.md", "report.md"):
                self.assertTrue((self.out / kit["folder"] / name).is_file(), name)
        self.assertEqual(len(list(self.out.iterdir())), 4)          # two kits and the summary twice: no candidates
        self.assertEqual(data["material"], ["a.png", "b.png", "song.wav"])
        why = self.why(data)
        self.assertEqual(why["z-copy.png"], "the same material as a.png")
        self.assertIn("not a readable picture", why["broken.png"])
        self.assertEqual(why["notes.txt"], "not a video, photo or sound file")
        self.assertIn("finished video", why["old.mp4"])
        self.assertNotIn("old.report.json", why)
        self.assertIn("needs at least one video", why["format clips_only"])
        self.assertEqual(why["format needs_package"], "skipped: somepackage is not installed")
        self.assertEqual(sum("ranked below the 2 kept" in reason for reason in why.values()), 2)
        for name in self.out.glob("factory-*"):
            self.assertNotIn(str(self.dir), name.read_text(encoding="utf-8"), name.name)

    def test_the_best_are_kept_and_a_video_that_fails_gets_no_kit(self):
        def judge(media):
            if media.meta["format"] == "slides":
                return warned("a bit dull")
            return failed("too dark") if media.meta["seed"] == 1 else passed()

        self.stand_ins(checks, [_ok(), _check("test.judge", judge)])

        code, printed = self.factory("--count", "1")

        self.assertEqual(code, 0, printed)
        kit, = self.summary()["kits"]
        self.assertEqual((kit["format"], kit["seed"], kit["score"]), ("pulse", 0, 100.0))
        why = self.why()
        self.assertEqual(why["pulse seed 1"], "checks failed: test.judge (too dark)")
        self.assertIn("ranked below", why["slides seed 0"])

    def test_every_formats_best_comes_before_any_formats_second(self):
        def candidate(name, seed, score):
            return {"format": name, "seed": seed, "score": score, "warnings": 0, "answered": 3}

        ordered = _best_first([candidate("a", 0, 99), candidate("a", 1, 100), candidate("b", 0, 55),
                               candidate("b", 1, 40)])
        self.assertEqual([(c["format"], c["score"]) for c in ordered], [("a", 100), ("b", 55), ("a", 99), ("b", 40)])

    def test_fixes_reach_the_kit_and_a_skipped_check_is_not_called_passed(self):
        self.stand_ins(checks, [_check("test.marked", _marked),
                                _check("test.model", lambda media: skipped("no model"))])
        self.stand_ins(fixes, [Fix("test.repair", "stand-in", _repair, ("test.marked",))])

        code, printed = self.factory("--count", "1", "--variants", "1")

        self.assertEqual(code, 0, printed)
        kit, = self.summary()["kits"]
        self.assertEqual(kit["fixes_applied"], ["test.repair"])
        self.assertEqual(kit["not_checked"], ["test.model: no model"])
        self.assertIn("not checked (skipped): test.model: no model", printed)

    def test_nothing_checked_makes_no_kit(self):
        self.stand_ins(checks, [_check("test.model", lambda media: skipped("no model"))])

        code, printed = self.factory()

        self.assertEqual(code, 1, printed)
        self.assertEqual(self.summary()["kits"], [])
        self.assertEqual(self.folders(), [])
        self.assertEqual(self.why()["slides seed 0"], "nothing could be checked")

    def test_a_kit_whose_own_checks_fail_is_taken_back(self):
        self.stand_ins(checks, [_check("test.kit", lambda media:
                                       failed("not as posted") if media.path.name == "video.mp4" else passed())])

        code, printed = self.factory("--variants", "1")

        self.assertEqual(code, 1, printed)
        self.assertEqual(self.folders(), [])
        self.assertEqual(self.why()["pulse seed 0"], "the post kit's checks did not pass: test.kit (not as posted)")

    def test_an_empty_inbox_is_summed_up(self):
        empty = self.home / "empty"
        empty.mkdir()

        code, printed = self.factory(inbox=empty)

        self.assertEqual(code, 1, printed)
        self.assertEqual(self.why()["the inbox"], "no usable video, photo or sound file")

    def test_an_earlier_post_kit_in_the_inbox_is_not_material(self):
        code, printed = self.factory("--count", "1", "--variants", "1", out=self.home / "earlier")
        self.assertEqual(code, 0, printed)
        folder, = self.folders(self.home / "earlier")
        shutil.copytree(self.home / "earlier" / folder, self.inbox / "posted")

        code, printed = self.factory("--count", "1", "--variants", "1")

        self.assertEqual(code, 0, printed)
        self.assertEqual(self.summary()["material"], ["a.png", "b.png", "song.wav"])
        self.assertEqual(self.why()["posted"], "a post kit, not raw material")

    def test_a_second_run_writes_over_nothing(self):
        for _ in range(2):
            code, printed = self.factory("--count", "1", "--variants", "1")
            self.assertEqual(code, 0, printed)
        first, second = self.summary()["kits"][0], self.summary(number="-2")["kits"][0]
        self.assertNotEqual(first["folder"], second["folder"])
        self.assertEqual(len(self.folders()), 2)

    def test_rights_and_ai_marks_come_from_what_the_caller_says(self):
        from shorts.checks import compliance

        self.stand_ins(checks, [_check("compliance.rights", compliance.rights),
                                _check("compliance.ai_disclosure", compliance.ai_disclosure)])
        one = ("--count", "1", "--variants", "1", "--format", "slides", "--ai")

        code, printed = self.factory(*one, out=self.home / "unlicensed", library="one")
        self.assertEqual(code, 1, printed)
        reason = self.why(self.summary(self.home / "unlicensed"))["slides seed 0"]
        self.assertIn("compliance.rights", reason)
        self.assertIn("compliance.ai_disclosure", reason)

        code, printed = self.factory(*one, "--license", "CC0", "--ai-disclosure", "--title", "Two colors",
                                     "--caption", "Which one", "--hashtags", "red", "green", "color", library="two")
        self.assertEqual(code, 0, printed)
        folder = self.out / self.summary()["kits"][0]["folder"]
        meta = json.loads((folder / "video.meta.json").read_text(encoding="utf-8"))
        self.assertIs(meta["ai_generated"], True)
        self.assertEqual((meta["title"], meta["caption"], meta["hashtags"]),
                         ("Two colors", "Which one", ["red", "green", "color"]))
        self.assertIn("CC0", (folder / "post.md").read_text(encoding="utf-8"))

    def test_a_folder_that_cannot_be_read_is_named(self):
        locked = self.inbox / "day2"
        locked.mkdir()
        scandir = os.scandir

        def refuse(path="."):               # chmod does not stop root
            if path == str(locked):      # rmtree hands it a file descriptor
                raise PermissionError(13, "Permission denied", str(path))
            return scandir(path)

        with mock.patch("os.scandir", refuse):
            code, printed = self.factory("--count", "1", "--variants", "1")

        self.assertEqual(code, 0, printed)
        self.assertEqual(self.why()["day2"], "a folder that cannot be read: Permission denied")
        self.assertIn("`day2`", printed)

    def test_what_a_changed_file_no_longer_carries_is_warned_of(self):
        one = ("--count", "1", "--variants", "1")
        code, printed = self.factory(*one, "--ai", "--credit", "A Maker")
        self.assertEqual(code, 0, printed)
        self.assertEqual(self.summary()["warnings"], [])
        ffmpeg("-f", "lavfi", "-i", "testsrc2=size=270x480", "-frames:v", "1", str(self.inbox / "a.png"))

        code, printed = self.factory(*one)

        self.assertEqual(code, 0, printed)
        warning, = self.summary(number="-2")["warnings"]
        self.assertEqual(warning["what"], "a.png")
        self.assertIn('credit "A Maker"', warning["why"])
        self.assertIn("AI flag", warning["why"])
        self.assertIn("## Warnings", printed)

    def test_a_format_that_did_not_load_says_why(self):
        formats.broken["shorts.formats.countdown"] = "ImportError: boom"

        code, printed = self.factory("--format", "countdown")

        self.assertEqual(code, 2, printed)
        self.assertIn("shorts.formats.countdown did not load: ImportError: boom", printed)
        self.assertFalse(self.out.exists())

    def test_wrong_requests_write_nothing(self):
        for extra, where in ((("--count", "0"), {}), (("--variants", "0"), {}), (("--format", "nope"), {}),
                             ((), {"inbox": self.home / "missing"}), ((), {"out": self.inbox / "kits"}),
                             ((), {"out": self.inbox})):
            code, printed = self.factory(*extra, **where)
            self.assertEqual(code, 2, (extra, where, printed))
        self.formats([])
        code, printed = self.factory()
        self.assertEqual(code, 2, printed)
        self.assertIn("no formats are installed", printed)
        self.assertFalse(self.out.exists())
        self.assertFalse((self.home / "library").exists())
        self.assertEqual(sorted(p.name for p in self.inbox.iterdir()), ["a.png", "b.png", "song.wav"])


if __name__ == "__main__":
    unittest.main()

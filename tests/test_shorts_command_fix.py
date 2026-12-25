"""`shorts.py fix`: the fixed video keeps what was known about the input. The check and fix are stand-ins, so the
tests do not move when the real libraries grow; the AI disclosure check is the real one."""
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
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

READY = all(importlib.util.find_spec(name) for name in ("numpy", "cv2", "PIL")) and shutil.which("ffmpeg") \
    and shutil.which("ffprobe")

if READY:
    from shorts import cli
    from shorts.checks import Check, failed, passed
    from shorts.checks import registry as checks
    from shorts.fixes import Fix
    from shorts.fixes import registry as fixes
    from shorts.media import Media
    from shorts.report import run_checks
    from shorts_media import ffmpeg, make_video

META = {"title": "A robot cooks", "format": "how_to", "ai_generated": True, "ai_disclosure": True,
        "credits": [{"path": "robot.mp4", "source": "local", "license": "CC0"}],
        "timeline": {"clips": [{"src": "robot.mp4", "start": 0, "duration": 1}]}, "fixes_applied": ["test.earlier"]}


def _marked(media):
    if media.probe.get("format", {}).get("tags", {}).get("comment") == "repaired":
        return passed()
    return failed("not repaired yet", fixes=("test.repair",))


def _repair(media, out):
    ffmpeg("-i", str(media.path), "-map", "0", "-c", "copy", "-metadata", "comment=repaired", str(out))
    return True


@unittest.skipUnless(READY, "needs ffmpeg, numpy, opencv and Pillow")
class Fixing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.source = make_video(Path(cls.tmp.name).resolve() / "source.mp4", size="270x480", seconds=1.0, fps=10,
                                sound=None)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        self.dir = Path(self.tmp.name).resolve() / self.id().rsplit(".", 1)[-1]
        self.dir.mkdir()
        self.video = self.dir / "clip.mp4"
        shutil.copyfile(self.source, self.video)
        self.disclosure = checks.all()["compliance.ai_disclosure"]       # before the stand-ins hide it
        self.stand_ins(repair=True)

    def stand_ins(self, *, repair):
        check_list = [Check("test.marked", "content", "stand-in", _marked, ("video",))]
        fix_list = [Fix("test.repair", "x", _repair, ("test.marked",), 10)] if repair else []
        for registry, items in ((checks, check_list), (fixes, fix_list)):
            registry.all()
            for attribute, value in (("_items", {item.id: item for item in items}), ("broken", {})):
                patch = mock.patch.object(registry, attribute, value)
                patch.start()
                self.addCleanup(patch.stop)

    def details(self, video, meta):
        video.with_suffix(".meta.json").write_text(json.dumps(meta), encoding="utf-8")

    def read(self, video):
        return json.loads(video.with_suffix(".meta.json").read_text(encoding="utf-8"))

    def fix(self, *extra, video=None):
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            code = cli.main(["fix", str(video or self.video), *map(str, extra)])
        return code, printed.getvalue()

    def test_the_fixed_video_keeps_the_inputs_details_and_lists_the_repair(self):
        self.details(self.video, META)
        code, printed = self.fix()
        self.assertEqual(code, 0, printed)
        fixed = self.dir / "clip.fixed.mp4"
        self.assertEqual(Media(fixed).probe["format"]["tags"]["comment"], "repaired")
        self.assertEqual(self.read(fixed), {**META, "fixes_applied": ["test.earlier", "test.repair"]})
        self.assertEqual(self.read(self.video), META)
        self.assertEqual(sorted(p.name for p in self.dir.iterdir()),      # nothing staged is left behind
                         ["clip.fixed.meta.json", "clip.fixed.mp4", "clip.meta.json", "clip.mp4"])

    def test_ai_footage_stays_ai_footage_after_the_fix(self):
        self.details(self.video, {"ai_generated": True})
        out = self.dir / "elsewhere" / "better.mp4"
        self.stand_ins(repair=False)
        self.fix("-o", out)
        self.assertEqual(self.read(out), {"ai_generated": True, "fixes_applied": []})
        with mock.patch.object(checks, "_items", {self.disclosure.id: self.disclosure}):
            result = run_checks(Media(out)).results["compliance.ai_disclosure"]
        self.assertEqual(result.status, "fail", result.message)

    def test_details_of_an_earlier_video_do_not_describe_the_new_one(self):
        out = self.dir / "better.mp4"
        self.details(out, {"title": "something else", "ai_generated": False})
        self.fix("-o", out)
        self.assertEqual(self.read(out), {"fixes_applied": ["test.repair"]})

    def test_an_output_sharing_the_inputs_details_leaves_them_alone(self):
        self.details(self.video, META)
        before = self.video.with_suffix(".meta.json").read_bytes()
        code, printed = self.fix("-o", self.dir / "clip.mov")
        self.assertEqual(code, 0, printed)
        self.assertTrue((self.dir / "clip.mov").is_file())
        self.assertEqual(self.video.with_suffix(".meta.json").read_bytes(), before)

    def test_an_input_without_details_gets_none_written_about_it(self):
        code, printed = self.fix("-o", self.dir / "clip.mov")
        self.assertEqual(code, 0, printed)
        self.assertFalse(self.video.with_suffix(".meta.json").exists())

    def test_a_plan_file_is_still_found_from_another_folder(self):
        self.details(self.video, {"timeline": "plan.json"})
        self.fix("-o", self.dir / "elsewhere" / "better.mp4")
        self.assertEqual(self.read(self.dir / "elsewhere" / "better.mp4")["timeline"], str(self.dir / "plan.json"))
        self.fix("-o", self.dir / "better.mp4")
        self.assertEqual(self.read(self.dir / "better.mp4")["timeline"], "plan.json")

    def test_another_name_of_the_input_is_refused(self):
        os.link(self.video, self.dir / "other.mp4")
        with self.assertRaises(SystemExit):
            self.fix("-o", self.dir / "other.mp4")
        self.assertEqual((self.dir / "other.mp4").read_bytes(), self.source.read_bytes())

    def linked(self, link="link.mov"):
        """clip.mov in real/, and a link to it in the test's folder."""
        real = self.dir / "real" / "clip.mov"
        real.parent.mkdir()
        shutil.copyfile(self.source, real)
        (self.dir / link).symlink_to(real)
        return real, self.dir / link

    def disclosed(self, video):
        with mock.patch.object(checks, "_items", {self.disclosure.id: self.disclosure}):
            return run_checks(Media(video)).results["compliance.ai_disclosure"].status

    def test_an_output_named_like_a_link_keeps_the_targets_ai_flag(self):
        real, link = self.linked()
        self.details(real, {"ai_generated": True})
        out = self.dir / "link.mp4"
        self.stand_ins(repair=False)
        self.fix("-o", out, video=link)
        self.assertEqual(self.read(out), {"ai_generated": True, "fixes_applied": []})
        self.assertEqual(self.disclosed(out), "fail")

    def test_details_beside_a_link_are_not_overwritten_by_an_output_of_its_name(self):
        real, link = self.linked()
        self.details(real, {"ai_generated": True})
        self.details(link, {"title": "mine"})
        before = link.with_suffix(".meta.json").read_bytes()
        with self.assertRaises(SystemExit):
            self.fix("-o", self.dir / "link.mp4", video=link)
        self.assertFalse((self.dir / "link.mp4").exists())
        self.assertEqual(link.with_suffix(".meta.json").read_bytes(), before)

    def test_an_ai_flag_beside_a_link_reaches_the_output(self):
        real, link = self.linked()
        self.details(real, {"title": "A robot cooks", "ai_generated": False})
        self.details(link, {"ai_generated": True})
        self.stand_ins(repair=False)
        self.fix("-o", self.dir / "better.mp4", video=link)
        self.assertEqual(self.read(self.dir / "better.mp4"),
                         {"title": "A robot cooks", "ai_generated": True, "fixes_applied": []})
        self.assertEqual(self.disclosed(self.dir / "better.mp4"), "fail")

    def test_an_output_sharing_details_that_miss_the_links_ai_flag_is_refused(self):
        real, link = self.linked()
        self.details(link, {"ai_generated": True})
        with self.assertRaises(SystemExit):
            self.fix("-o", real.with_suffix(".mp4"), video=link)
        self.assertFalse(real.with_suffix(".mp4").exists())

    def test_details_of_another_media_file_of_the_outputs_name_are_not_overwritten(self):
        for other in ("b.mov", "b.jpg"):
            with self.subTest(other):
                (self.dir / other).write_bytes(b"another file")
                self.details(self.dir / other, {"ai_generated": True, "credits": [{"license": "CC0"}]})
                before = (self.dir / "b.meta.json").read_bytes()
                with self.assertRaises(SystemExit) as refused:
                    self.fix("-o", self.dir / "b.mp4")
                self.assertIn(other, str(refused.exception))
                self.assertFalse((self.dir / "b.mp4").exists())
                self.assertEqual((self.dir / "b.meta.json").read_bytes(), before)
                (self.dir / other).unlink()

    def test_details_of_an_earlier_output_are_replaced_when_fix_runs_again(self):
        self.details(self.video, {"title": "first"})
        self.fix()
        self.details(self.video, {"title": "second"})
        self.fix()
        self.assertEqual(self.read(self.dir / "clip.fixed.mp4")["title"], "second")

    def test_details_that_are_not_an_object_write_nothing(self):
        self.details(self.video, ["ai"])
        code, printed = self.fix()
        self.assertEqual(code, 2, printed)
        self.assertFalse((self.dir / "clip.fixed.mp4").exists())


if __name__ == "__main__":
    unittest.main()

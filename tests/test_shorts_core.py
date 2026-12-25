"""The pipeline's core: plugin loading, measuring, reporting, the fix loop, the timeline and the command line."""
from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    import numpy  # noqa: F401
    HAVE = shutil.which("ffmpeg") is not None
except ImportError:
    HAVE = False

from shorts import models, platforms
from shorts.checks import CATEGORIES, registry as checks
from shorts.cli import main
from shorts.fixes import improve, registry as fixes
from shorts.formats import registry as formats
from shorts.media import Media
from shorts.report import run_checks
from shorts.sources import registry as sources
from shorts.timeline import Clip, Text, Timeline, Track

if HAVE:
    from tests.shorts_media import join, make_video


def setUpModule():
    offline = mock.patch.dict(os.environ, {"SHORTS_OFFLINE": "1"})      # checks that use a model skip, not download
    offline.start()
    unittest.addModuleCleanup(offline.stop)


class PluginTest(unittest.TestCase):
    def test_every_plugin_loads(self):
        for registry in (checks, fixes, formats, sources):
            registry.load()
            self.assertEqual(registry.broken, {}, registry.kind)

    def test_checks_are_described_and_fixes_answer_real_checks(self):
        for ident, item in checks.all().items():
            self.assertIn(item.category, CATEGORIES, ident)
            self.assertTrue(item.summary, ident)
        for ident, item in fixes.all().items():
            self.assertTrue(set(item.addresses) <= set(checks.all()), f"{ident} addresses an unknown check")

    def test_platforms_merge_over_the_default(self):
        for name in platforms.names():
            self.assertEqual(platforms.load(name).get("delivery.frame", "width"), 1080)
        with self.assertRaises(KeyError):
            platforms.load("myspace")


class ModelTest(unittest.TestCase):
    def test_catalog_is_pinned_and_free_to_use(self):
        for name, model in models.CATALOG.items():
            self.assertRegex(model.sha256, "^[0-9a-f]{64}$", name)
            self.assertTrue(model.url.startswith("https://"), name)
            self.assertNotRegex(model.license, "(?i)\\bNC\\b|AGPL|GPL", name)

    def test_nothing_is_downloaded_offline_and_a_wrong_file_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"SHORTS_MODELS": tmp,
                                                                                "SHORTS_OFFLINE": "1"}):
            self.assertFalse(models.have("yunet"))
            with self.assertRaises(models.ModelUnavailable):
                models.fetch("yunet")
            models.path_of("yunet").write_bytes(b"not the model")
            with self.assertRaises(models.ModelUnavailable):
                models.fetch("yunet")


class TimelineTest(unittest.TestCase):
    def timeline(self):
        return Timeline(clips=[Clip("a.jpg", start=0, duration=2, motion="zoom_in"), Clip("b.mp4", start=2, duration=3)],
                        texts=[Text("WAIT", start=0, duration=1, role="hook")], tracks=[Track("s.wav")])

    def test_survives_a_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.timeline().save(Path(tmp) / "t.json")
            self.assertEqual(Timeline.load(path), self.timeline())

    def test_validate_names_what_is_wrong(self):
        good = self.timeline()
        self.assertEqual(good.validate(files=False), [])
        self.assertEqual(good.duration, 5)
        good.clips[1].start = 2.5
        good.texts[0].duration = 99
        problems = good.validate(files=False)
        self.assertEqual(len(problems), 2, problems)


@unittest.skipUnless(HAVE, "needs ffmpeg and numpy")
class CheckTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        folder = Path(cls.tmp.name)
        cls.good = make_video(folder / "good.mp4")
        cls.bad = make_video(folder / "bad.mp4", size="640x360", gain_db=-15, seconds=3)
        black = make_video(folder / "black.mp4", picture="color=c=black", seconds=1)
        cls.blank = join(folder / "blank.mp4", [black, cls.good])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_a_good_video_passes(self):
        report = run_checks(Media(self.good))
        self.assertEqual(report.verdict, "pass", report.to_markdown())
        self.assertEqual(report.score, 100)

    def test_a_bad_video_is_told_what_is_wrong(self):
        report = run_checks(Media(self.bad))
        self.assertEqual(report.verdict, "fail")
        self.assertIn("delivery.frame", report.ids("fail"))
        self.assertIn("audio.loudness", report.ids("fail"))
        self.assertIn("delivery.duration", report.ids("warn"))
        self.assertIn("**FAIL** `delivery.frame`", report.to_markdown())

    def test_black_at_the_start_fails(self):
        self.assertIn("picture.blank", run_checks(Media(self.blank)).ids("fail"))

    def test_silent_and_missing_audio(self):
        with tempfile.TemporaryDirectory() as tmp:
            mute = make_video(Path(tmp) / "mute.mp4", sound=None)
            report = run_checks(Media(mute), only=["audio"])
            self.assertTrue(report.ids("skip"))
            self.assertEqual(report.ids("fail", "error"), [])

    def test_fix_keeps_only_what_helps(self):
        with tempfile.TemporaryDirectory() as tmp:
            quiet = make_video(Path(tmp) / "quiet.mp4", gain_db=-15)
            outcome = improve(quiet, Path(tmp) / "work")
            self.assertIn("audio.normalize", outcome.applied)
            self.assertIn("audio.loudness", outcome.after.ids("pass"))
            self.assertGreater(outcome.after.score, outcome.before.score)

    def check(self, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = main(["check", *map(str, args)])
        return code, out.getvalue()

    def test_an_unknown_check_name_is_refused(self):
        for option in ("--only", "--skip"):
            code, out = self.check(self.good, option, "audio", "audoi")
            self.assertEqual(code, 2, out)
            self.assertIn("'audoi'", out)
            self.assertIn("audio.loudness", out)
            self.assertNotIn("Quality report", out)

    def test_nothing_checked_is_not_a_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            mute = make_video(Path(tmp) / "mute.mp4", size="540x960", seconds=1, sound=None)
            for args in ((mute, "--only", "audio"), (self.good, "--only", "audio", "--skip", "audio")):
                code, out = self.check(*args)
                self.assertEqual(code, 1, out)
                self.assertIn("nothing was checked", out)
                self.assertNotIn("PASS", out)
                code, out = self.check(*args, "--json")
                self.assertEqual((code, json.loads(out)[0]["verdict"]), (1, "unchecked"))

    def test_an_unreadable_file_does_not_lose_the_other_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            broken = Path(tmp) / "broken.mp4"
            broken.write_bytes(b"not a video")
            files = (broken, Path(tmp) / "nope.mp4", self.good)
            code, out = self.check(*files)
            self.assertEqual(code, 2, out)
            self.assertEqual(out.count("UNREADABLE"), 2, out)
            self.assertIn("No such file", out)
            self.assertIn("PASS 100/100", out)
            code, out = self.check(*files, "--json")
            self.assertEqual(code, 2, out)
            self.assertEqual([r["verdict"] for r in json.loads(out)], ["unreadable", "unreadable", "pass"])
            self.assertTrue(json.loads(out)[0]["error"])
            code, out = self.check(broken, "--only", "audio", "--skip", "audio")
            self.assertEqual(code, 2, out)

    def test_command_line(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(main(["check", str(self.good), "--platform", "tiktok"]), 0)
            self.assertEqual(main(["check", str(self.bad)]), 1)
            self.assertEqual(main(["list", "checks"]), 0)
            self.assertEqual(main(["models"]), 0)
            self.assertEqual(main(["site", "-o", str(Path(self.tmp.name) / "site")]), 0)
            self.assertEqual(main(["check", "nope.mp4"]), 2)
        self.assertIn("audio.loudness", out.getvalue())


if __name__ == "__main__":
    unittest.main()

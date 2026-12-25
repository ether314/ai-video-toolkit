"""A check that measured nothing is never a pass, and a fix may not make a check stop running.

Offline: generated media only (tests/shorts_media.py), no downloads, no keys.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    import numpy as np
    HAVE = shutil.which("ffmpeg") is not None
except ImportError:
    HAVE = False

from shorts.checks import Result
from shorts.checks import blank, loudness
from shorts.fixes import Fix, improve, registry as fixes
from shorts.report import Report

if HAVE:
    from tests.shorts_media import make_video


def report(**statuses) -> Report:
    """A report whose checks have the given statuses; every check weighs 1."""
    results = {ident: Result(status, status) for ident, status in statuses.items()}
    return Report("v.mp4", "default", results, {i: 1.0 for i in results}, {i: "audio" for i in results})


class Spec:
    def get(self, check, key, default):
        return default


class Video:
    spec = Spec()


class EmptyPicture:
    """Stands in for a video whose frames could not be decoded at all."""
    path = Path("empty.mp4")

    def frames(self, fps: float = 4.0, width: int = 270):
        return np.zeros(0), np.zeros((0, 0, 0, 3), np.uint8)


class Unmeasured(unittest.TestCase):
    def test_a_missing_true_peak_is_not_a_pass(self):
        with mock.patch.object(loudness, "measure", return_value={"lufs": -14.0, "true_peak": None}):
            result = loudness.true_peak(Video())
        self.assertEqual(result.status, "fail")
        self.assertIn("was measured", result.message)

    def test_a_measured_true_peak_still_passes_and_fails_as_before(self):
        with mock.patch.object(loudness, "measure", return_value={"lufs": -14.0, "true_peak": -3.0}):
            self.assertEqual(loudness.true_peak(Video()).status, "pass")
        with mock.patch.object(loudness, "measure", return_value={"lufs": -14.0, "true_peak": 1.5}):
            self.assertEqual(loudness.true_peak(Video()).status, "fail")

    def test_a_silent_track_is_not_called_unmeasured(self):
        with mock.patch.object(loudness, "measure", return_value={"lufs": None, "true_peak": float("-inf")}):
            result = loudness.true_peak(Video())
        self.assertEqual(result.status, "pass")
        self.assertNotIn("not measured", result.message)

    def test_ffmpeg_peak_lines_map_to_silence_or_to_nothing_measured(self):
        class Media:
            path = Path("v.mp4")

            def cached(self, key, make):
                return make()

        def run(stderr):
            done = subprocess.CompletedProcess([], 0, stdout="", stderr=stderr)
            with mock.patch.object(loudness.subprocess, "run", return_value=done):
                return loudness.measure(Media())

        self.assertEqual(run("Summary:\n  I: -70.0 LUFS\n  Peak: -inf dBFS\n")["true_peak"], float("-inf"))
        self.assertEqual(run("Summary:\n  I: -14.0 LUFS\n  Peak: -2.5 dBFS\n")["true_peak"], -2.5)
        self.assertIsNone(run("Summary:\n  I: -14.0 LUFS\n")["true_peak"])

    def test_ffmpeg_loudness_lines_map_to_silence_or_to_nothing_measured(self):
        class Media:
            path = Path("v.mp4")

            def cached(self, key, make):
                return make()

        def run(stderr):
            done = subprocess.CompletedProcess([], 0, stdout="", stderr=stderr)
            with mock.patch.object(loudness.subprocess, "run", return_value=done):
                return loudness.measure(Media())

        silent = run("Summary:\n  I: -70.0 LUFS\n  Peak: -inf dBFS\n")
        self.assertTrue(silent["lufs_measured"])
        self.assertIsNone(silent["lufs"])
        missing = run("Summary:\n  Peak: -2.5 dBFS\n")
        self.assertFalse(missing["lufs_measured"])
        self.assertIsNone(missing["lufs"])

    def test_a_missing_loudness_line_is_not_called_silence(self):
        unmeasured = {"lufs": None, "lufs_measured": False, "true_peak": -3.0}
        with mock.patch.object(loudness, "measure", return_value=unmeasured):
            result = loudness.loudness(Video())
        self.assertEqual(result.status, "fail")
        self.assertIn("no loudness was measured", result.message)
        self.assertNotIn("silent", result.message)

    def test_measured_silence_is_still_called_silent(self):
        silent = {"lufs": None, "lufs_measured": True, "true_peak": float("-inf")}
        with mock.patch.object(loudness, "measure", return_value=silent):
            result = loudness.loudness(Video())
        self.assertEqual(result.status, "fail")
        self.assertIn("silent", result.message)

    def test_a_picture_with_no_decoded_frames_is_not_a_pass(self):
        result = blank.blank(EmptyPicture())
        self.assertEqual(result.status, "fail")
        self.assertIn("could be decoded", result.message)


class FixAcceptance(unittest.TestCase):
    def test_a_check_that_stops_running_counts_against_a_fix(self):
        before = report(**{"audio.loudness": "fail", "picture.blank": "pass"})
        after = report(**{"audio.loudness": "pass", "picture.blank": "skip"})
        self.assertIn("picture.blank", fixes_dropped(after, before))
        self.assertFalse(fixes_better(after, before))

    def test_a_check_that_was_skipped_before_may_stay_skipped(self):
        before = report(**{"audio.loudness": "fail", "picture.blank": "skip"})
        after = report(**{"audio.loudness": "pass", "picture.blank": "skip"})
        self.assertEqual(fixes_dropped(after, before), [])
        self.assertTrue(fixes_better(after, before))

    @unittest.skipUnless(HAVE, "needs ffmpeg and numpy")
    def test_improve_refuses_a_fix_that_makes_a_check_skip(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        source = make_video(Path(tmp.name) / "in.mp4", seconds=1, size="180x320")

        def apply(media, out):
            shutil.copyfile(media.path, out)           # a "repair" that drops the picture check
            return True

        fake_fix = Fix("test.drops", "drops a check", apply, ("audio.loudness",), 10)
        reports = {
            "before": report(**{"audio.loudness": "fail", "picture.blank": "pass"}),
            "after": report(**{"audio.loudness": "pass", "picture.blank": "skip"}),
        }

        def fake_run(media, *args, **kwargs):
            return reports["before"] if Path(media.path) == source.resolve() else reports["after"]

        with mock.patch.object(fixes, "all", return_value={fake_fix.id: fake_fix}), \
                mock.patch("shorts.fixes.run_checks", side_effect=fake_run):
            outcome = improve(source, Path(tmp.name) / "work", rounds=1)
        self.assertEqual(outcome.applied, [])
        self.assertEqual(outcome.path, source.resolve())
        self.assertTrue(any("picture.blank" in why for _, why in outcome.rejected))


def fixes_dropped(new, old):
    from shorts.fixes import _dropped
    return _dropped(new, old)


def fixes_better(new, old):
    from shorts.fixes import _better
    return _better(new, old)


if __name__ == "__main__":
    unittest.main()

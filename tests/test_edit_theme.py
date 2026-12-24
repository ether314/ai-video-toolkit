"""Tests that footage picked for an edit matches its theme. Drawn pictures only.

Most tests use a stand-in for the image model, so they always run. RealModelTest checks the model itself and is
skipped until that has been downloaded (edit.py does so on first use)."""
from __future__ import annotations

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    import cv2
    import numpy as np
    import scenedetect  # noqa: F401
    import librosa  # noqa: F401
    import pedalboard  # noqa: F401
    HAVE = True
except ImportError:          # the editor's packages are optional (requirements-edit.txt)
    HAVE = False

if HAVE:
    import edit
    from editkit import footage, theme

RealJudge = theme.Judge if HAVE else object      # kept: some tests replace theme.Judge with the stand-in
# What the stand-in "sees" in a plain color: (looks like night, mean brightness of the sky, likeness to the theme)
NIGHT, DAY, OFF_THEME = "0x141428", "0xe6e6e6", "0x781414"


class Words:
    def words(self, text: str):
        return np.ones(4, np.float32) / 2


def stand_in(*args, **kw):
    """A Judge that goes by color: bright is daytime, and red does not belong to the theme."""
    class Colors(RealJudge):
        def measure(self, frame):
            blue, _, red = (float(v) for v in frame.reshape(-1, 3).mean(axis=0))
            bright = float(frame.mean()) > 150
            return theme.Moment(night=0.1 if bright else 0.9, sky=200.0 if bright else 20.0,
                                margin=-0.02 if red > blue + 40 else 0.03)

    kw["model"] = Words()
    return Colors(*args, **kw)


def clip(path: Path, *parts: tuple[str, float]) -> Path:
    """A video of plain colors, one after another: (color, seconds), ..."""
    inputs, labels = [], ""
    for i, (color, seconds) in enumerate(parts):
        inputs += ["-f", "lavfi", "-i", f"color=c={color}:size=360x640:rate=30:duration={seconds}"]
        labels += f"[{i}:v]"
    subprocess.run(["ffmpeg", "-v", "error", "-y", *inputs, "-filter_complex", f"{labels}concat=n={len(parts)}:v=1[v]",
                    "-map", "[v]", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(path)],
                   check=True, stdin=subprocess.DEVNULL)
    return path


def one_shot(path: Path, seconds: float):
    """The whole file as a single shot, whatever cut detection would make of its color changes."""
    n = int(seconds * 2)
    return footage.Shot(path=str(path), start=0.0, end=seconds, motion=[0.1] * n, focus=0.5, is_image=False,
                        fps=30.0, hdr=False, bt601=False, blown=[0.0] * n, detail=[0.2] * n)


@unittest.skipUnless(HAVE, "edit kit packages are not installed")
class ThemeTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)
        self.judge = stand_in("night drive")

    def review(self, *shots):
        return self.judge.review(list(shots), cache=self.dir / "judged")

    def test_the_theme_says_what_time_of_day_it_wants(self):
        for words, time in (("night drive", "night"), ("Midnight run", "night"), ("neon city", "night"),
                            ("sunny morning", "day"), ("my week", None), ("knight errant", None)):
            self.assertEqual(stand_in(words).time, time, words)

    def test_daylight_is_left_out_of_a_night_edit(self):
        kept, left_out = self.review(one_shot(clip(self.dir / "dark.mp4", (NIGHT, 4)), 4),
                                     one_shot(clip(self.dir / "noon.mp4", (DAY, 4)), 4))
        self.assertEqual([Path(s.path).name for s in kept], ["dark.mp4"])
        self.assertEqual(left_out, {"noon.mp4": "daylight"})

    def test_a_shot_that_is_often_in_daylight_is_dropped_whole(self):
        kept, left_out = self.review(one_shot(clip(self.dir / "dusk.mp4", (DAY, 3), (NIGHT, 5)), 8))
        self.assertEqual((kept, left_out), ([], {"dusk.mp4": "daylight"}))

    def test_only_the_stretches_that_fit_are_kept(self):
        path = clip(self.dir / "mixed.mp4", (NIGHT, 4), (OFF_THEME, 2), (NIGHT, 4))
        kept, left_out = self.review(one_shot(path, 10))
        self.assertEqual(left_out, {})
        self.assertEqual(len(kept), 2)
        first, second = kept
        self.assertEqual((first.start, second.end), (0.0, 10.0))
        self.assertLessEqual(first.end, 4.0)
        self.assertGreaterEqual(second.start, 6.0)
        self.assertEqual(len(second.motion), len(second.detail))
        self.assertLessEqual(len(second.motion), 8)

    def test_a_finished_plan_is_tested_shot_by_shot(self):
        path = clip(self.dir / "mixed.mp4", (NIGHT, 4), (DAY, 4))
        shot = {"clip": str(path), "speed": [1.0], "frames": 30, "focus": 0.5, "image": False, "hdr": False,
                "bt601": False}
        plan = {"fps": 30, "segments": [{**shot, "in": 1.0}, {**shot, "in": 5.0}, {**shot, "in": 3.5}]}
        self.assertEqual(self.judge.check(plan), [(2, "mixed.mp4", "daylight"), (3, "mixed.mp4", "daylight")])

    def test_judgments_are_remembered(self):
        shot = one_shot(clip(self.dir / "dark.mp4", (NIGHT, 4)), 4)
        self.review(shot)
        with mock.patch.object(type(self.judge), "measure", side_effect=AssertionError("judged twice")):
            self.assertEqual(len(self.review(shot)[0]), 1)

    def test_a_scene_sharing_a_word_with_the_theme_does_not_compete_with_it(self):
        self.assertLess(len(stand_in("gym workout")._others), len(stand_in("night drive")._others))


@unittest.skipUnless(HAVE, "edit kit packages are not installed")
class ThemedEditTest(unittest.TestCase):
    """The command line, start to finish: whatever the theme rules out never reaches the video."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)
        self.addCleanup(setattr, edit, "EDITS", edit.EDITS)
        edit.EDITS = self.dir / "edits"
        self.footage = self.dir / "footage"
        self.footage.mkdir()
        for name, color in (("a.mp4", NIGHT), ("b.mp4", "0x0a1e3c"), ("noon.mp4", DAY), ("red.mp4", OFF_THEME)):
            clip(self.footage / name, (color, 6))
        for target, value in (("editkit.theme.Judge", stand_in), ("editkit.theme.models_dir", lambda: self.dir / "m")):
            patcher = mock.patch(target, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def run_edit(self, *args):
        said = io.StringIO()
        with contextlib.redirect_stdout(said), contextlib.redirect_stderr(said):
            code = edit.main(list(args))
        return code, said.getvalue()

    def make(self, *extra):
        return self.run_edit("make", "--music", "phonk", "--footage", str(self.footage), "--seconds", "4", "--seed",
                             "1", "--draft", "--name", "t", *extra)

    def test_every_shot_of_a_night_edit_is_a_night_shot(self):
        with mock.patch.object(edit, "MUSIC", self.dir / "music"):
            code, said = self.make("--title", "NIGHT DRIVE")          # the title doubles as the theme
        self.assertEqual(code, 0, said)
        self.assertIn("left out noon.mp4: daylight", said)
        self.assertIn("left out red.mp4: does not look like the theme", said)
        path = self.dir / "edits" / "t" / "plan.json"
        plan = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(plan["theme"], "NIGHT DRIVE")
        self.assertLessEqual({Path(s["clip"]).name for s in plan["segments"]}, {"a.mp4", "b.mp4"})

        code, said = self.run_edit("check", str(path))
        self.assertEqual(code, 0, said)
        code, said = self.run_edit("reroll", str(path), "1", "2", "--draft")   # new footage stays on theme
        self.assertEqual(code, 0, said)
        self.assertIn("theme check: all", said)
        plan = json.loads(path.read_text(encoding="utf-8"))
        self.assertLessEqual({Path(s["clip"]).name for s in plan["segments"]}, {"a.mp4", "b.mp4"})
        code, said = self.run_edit("check", str(path))
        self.assertIn("no video is used twice", said)
        plan["segments"][1]["clip"] = plan["segments"][0]["clip"]            # repeat a video by hand
        path.write_text(json.dumps(plan), encoding="utf-8")
        code, said = self.run_edit("check", str(path))
        self.assertEqual(code, 1, said)
        self.assertIn("the same video as shot 1", said)
        plan["segments"][1]["clip"] = str(self.footage / "noon.mp4")         # spoil one shot by hand
        path.write_text(json.dumps(plan), encoding="utf-8")
        code, said = self.run_edit("check", str(path))
        self.assertEqual(code, 1, said)
        self.assertIn("shot 2 (noon.mp4): daylight", said)

    def test_footage_that_matches_nothing_stops_the_edit(self):
        for name in ("a.mp4", "b.mp4", "red.mp4"):
            (self.footage / name).unlink()
        with mock.patch.object(edit, "MUSIC", self.dir / "music"):
            code, said = self.make("--theme", "night drive")
        self.assertEqual(code, 1, said)
        self.assertIn("no footage matches the theme 'night drive'", said)
        self.assertFalse((self.dir / "edits" / "t").exists())

    def test_the_check_can_be_turned_off(self):
        with mock.patch.object(edit, "MUSIC", self.dir / "music"):
            code, said = self.make("--title", "NIGHT DRIVE", "--theme", "none")
        self.assertEqual(code, 0, said)
        self.assertNotIn("left out", said)


@unittest.skipUnless(HAVE and theme.downloaded(), "the theme model has not been downloaded")
class RealModelTest(unittest.TestCase):
    @staticmethod
    def night_road(seed: int = 0):
        h, w = 480, 270
        rng = np.random.default_rng(seed)
        f = np.zeros((h, w, 3), np.uint8)
        f[:] = (24, 12, 8)
        cv2.fillPoly(f, [np.array([(w//2 - 8, h//2), (w//2 + 8, h//2), (w, h), (0, h)])], (28, 26, 26))
        for i in range(12):                                             # street lamps running into the distance
            t = i / 12
            for side in (-1, 1):
                cv2.circle(f, (int(w//2 + side * (10 + t*t * w * 0.45)), int(h//2 + t*t * h//2)), 1 + int(5*t),
                           (60, 190, 255), -1, cv2.LINE_AA)
        for _ in range(70):                                             # lit windows on the skyline
            cv2.circle(f, (int(rng.integers(w)), int(rng.integers(h//4, h//2))), int(rng.integers(1, 3)),
                       (150, 220, 255), -1)
        for x in (w//2 - 16, w//2 + 16):                                # tail lights
            cv2.circle(f, (x, h//2 + 24), 5, (40, 40, 255), -1, cv2.LINE_AA)
        return cv2.GaussianBlur(f, (3, 3), 0)

    @staticmethod
    def day_field():
        h, w = 480, 270
        f = np.zeros((h, w, 3), np.uint8)
        f[:h//2], f[h//2:] = (235, 190, 130), (60, 150, 80)
        cv2.circle(f, (w * 3 // 4, h // 8), 26, (200, 250, 255), -1, cv2.LINE_AA)
        cv2.fillPoly(f, [np.array([(w//2 - 8, h//2), (w//2 + 8, h//2), (w, h), (0, h)])], (120, 120, 120))
        for x, y in ((50, 90), (90, 70), (160, 120)):
            cv2.ellipse(f, (x, y), (40, 16), 0, 0, 360, (255, 255, 255), -1, cv2.LINE_AA)
        return cv2.GaussianBlur(f, (5, 5), 0)

    def test_night_day_and_subject(self):
        night_drive = RealJudge("night drive")
        for seed in (0, 4):
            self.assertIsNone(night_drive.why_not(night_drive.measure(self.night_road(seed))))
        self.assertEqual(night_drive.why_not(night_drive.measure(self.day_field())), "daylight")
        dinner = RealJudge("cooking dinner")
        self.assertEqual(dinner.why_not(dinner.measure(self.night_road())), "does not look like the theme")


if __name__ == "__main__":
    unittest.main()

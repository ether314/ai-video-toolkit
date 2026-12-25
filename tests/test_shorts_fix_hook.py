"""The hook fixes, on pictures and tones ffmpeg draws itself. No model and no download: the speech model is stood in
for by a fixed answer, or is missing."""
from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    import numpy as np
    import PIL  # noqa: F401
    HAVE = shutil.which("ffmpeg") is not None
except ImportError:
    HAVE = False

from shorts import models
from shorts.checks import hook as checks
from shorts.fixes import hook, improve, pacing, registry
from shorts.media import Media
from shorts.speech import vad

if HAVE:
    from tests.shorts_media import ffmpeg

SIZE, FPS = "270x480", 24
STILL = f"color=c=gray:size={SIZE}:rate={FPS}"
MOVING = f"testsrc2=size={SIZE}:rate={FPS}"


def film(path: Path, parts: list) -> Path:
    """`parts` are (lavfi picture, seconds, tone gain), one after another; a gain of None for all leaves no sound."""
    args, heard = [], parts[0][2] is not None
    for source, seconds, gain in parts:
        args += ["-f", "lavfi", "-t", str(seconds), "-i", source]
        if heard:
            args += ["-f", "lavfi", "-t", str(seconds), "-i", f"aevalsrc='{gain}*sin(2*PI*440*t)':s=48000"]
    step = 2 if heard else 1
    graph = "".join(f"[{i * step}:v]" + (f"[{i * step + 1}:a]" if heard else "") for i in range(len(parts)))
    graph += f"concat=n={len(parts)}:v=1:a={int(heard)}[v]" + ("[a]" if heard else "")
    maps = ["-map", "[v]"] + (["-map", "[a]", "-c:a", "aac", "-ac", "2"] if heard else [])
    ffmpeg(*args, "-filter_complex", graph, *maps, "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
           str(path))
    return path


def apply(name: str, video: Path, out: Path, meta: dict | None = None) -> bool:
    return registry.get(name).apply(Media(video, meta=meta or {}), out)


def frame(video: Path, time: float):
    times, frames = Media(video).frames(fps=0, width=270)
    return frames[int(np.searchsorted(times, time))].astype(np.int16)


def loud(video: Path, start: float, end: float) -> float:
    return float(np.abs(Media(video).samples()[int(start * 48000):int(end * 48000)]).max())


def no_model(*_):
    raise models.ModelUnavailable("no speech model")


@unittest.skipUnless(HAVE, "needs ffmpeg, numpy and Pillow")
class ColdOpenTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.folder.name)
        # a still, quiet opening; from 3 s to 4 s it moves and is loud; then another picture, so three shots stay three
        ending = f"color=c=white:size={SIZE}:rate={FPS}"
        cls.weak = film(cls.dir / "weak.mp4", [(STILL, 3, 0.02), (MOVING, 1, 0.6), (ending, 3, 0.02)])

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def setUp(self):
        patched = mock.patch.object(vad, "find", no_model)
        patched.start()
        self.addCleanup(patched.stop)
        self.out = self.dir / f"{self.id().rsplit('.', 1)[-1]}.mp4"

    def test_the_strongest_second_is_moved_to_the_start(self):
        self.assertTrue(apply("hook.cold_open", self.weak, self.out))
        after = Media(self.out, meta={})
        self.assertAlmostEqual(after.duration, 7.0, delta=0.15)
        self.assertEqual(checks.first_frame(after).status, "pass")
        self.assertEqual(checks.early_change(after).status, "pass")
        self.assertGreater(loud(self.out, 0.1, 0.9), 0.3)
        self.assertLess(loud(self.out, 3.1, 3.9), 0.1)          # moved, not copied
        self.assertIn(hook.COLD_OPEN, pacing._comment(after))
        self.assertFalse(apply("hook.cold_open", self.out, self.dir / "twice.mp4"))

    def test_a_video_without_sound(self):
        silent = film(self.dir / "silent.mp4", [(STILL, 4, None), (MOVING, 1, None), (STILL, 2, None)])
        self.assertTrue(apply("hook.cold_open", silent, self.out))
        self.assertEqual(checks.early_change(Media(self.out, meta={})).status, "pass")

    def test_an_opening_that_is_already_strong_stays(self):
        strong = film(self.dir / "strong.mp4", [(MOVING, 2, 0.6), (STILL, 4, 0.02)])
        self.assertFalse(apply("hook.cold_open", strong, self.out))

    def test_a_plan_whose_times_would_move_is_left_alone(self):
        clip = {"src": "a.mp4", "start": 0, "duration": 4}
        for plan in ({"texts": [{"text": "LATER", "start": 6, "duration": 1}]},
                     {"tracks": [{"src": "a.wav", "role": "music"}]},
                     {"tracks": [{"src": "a.wav", "role": "voice", "start": 0}]},
                     {"tracks": [{"src": "a.wav", "role": "sfx", "start": 5}]},
                     {"clips": [clip, {**clip, "start": 4}]}):
            self.assertFalse(apply("hook.cold_open", self.weak, self.out, {"timeline": plan}), plan)
        self.assertFalse(apply("hook.cold_open", self.weak, self.out, {"format": "seamless_loop"}))
        self.assertTrue(apply("hook.cold_open", self.weak, self.out, {"timeline": {"clips": [clip]}}))

    def test_nobody_is_cut_off_mid_speech(self):
        found = vad.Speech(((0.5, 6.5),), 7.0, "silero")
        with mock.patch.object(vad, "find", lambda media: found):
            self.assertFalse(apply("hook.cold_open", self.weak, self.out))

    def test_without_the_speech_model_a_join_needs_a_quiet_spot_or_a_cut(self):
        # loud all the way through and one picture: no place to cut
        drone = film(self.dir / "drone.mp4", [(MOVING, 6, 0.5)])
        media = Media(drone, meta={})
        self.assertFalse(hook._clean(media, 6.0)(2.5))
        self.assertTrue(hook._clean(Media(self.weak, meta={}), 7.0)(2.0))

    def test_a_picture_cut_under_running_sound_is_no_place_to_join(self):
        # one loud sound over three shots, as a voice-over would be; the middle one is the one that moves
        over = film(self.dir / "over.mp4", [(STILL, 3, 0.5), (MOVING, 1, 0.5), (STILL, 3, 0.5)])
        self.assertFalse(apply("hook.cold_open", over, self.out))

    def test_the_last_second_moved_when_the_sound_runs_on_past_the_picture(self):
        base = film(self.dir / "last.mp4", [(STILL, 6, 0.02), (MOVING, 1, 0.6)])
        longer = self.dir / "longer.mp4"
        ffmpeg("-i", str(base), "-f", "lavfi", "-t", "8.5", "-i", "aevalsrc='0.002*sin(2*PI*440*t)':s=48000",
               "-filter_complex", "[0:a][1:a]amix=inputs=2:duration=longest:normalize=0[a]", "-map", "0:v",
               "-map", "[a]", "-c:v", "copy", "-c:a", "aac", str(longer))
        self.assertTrue(apply("hook.cold_open", longer, self.out))
        after = Media(self.out, meta={})
        times, _ = after.frames(fps=0, width=270)
        self.assertEqual(len(times), 7 * FPS)
        self.assertAlmostEqual(after.duration, 7.0, delta=0.15)         # no frozen picture stretching it
        self.assertGreater(loud(self.out, 0.1, 0.9), 0.3)
        self.assertLess(loud(self.out, 0.999, 1.001), 0.1)              # faded out into the join

    def test_improve_keeps_the_cold_open(self):
        outcome = improve(self.weak, self.dir / "work", meta={})
        self.assertIn("hook.cold_open", outcome.applied)
        self.assertEqual(outcome.after.results["hook.first_frame"].status, "pass")


@unittest.skipUnless(HAVE, "needs ffmpeg, numpy and Pillow")
class BurnTextTest(unittest.TestCase):
    META = {"hook": "WAIT FOR IT"}

    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.folder.name)
        cls.plain = film(cls.dir / "plain.mp4", [(STILL, 6, 0.3)])

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def setUp(self):
        self.out = self.dir / f"{self.id().rsplit('.', 1)[-1]}.mp4"

    def test_the_line_is_in_the_safe_zone_for_the_first_seconds(self):
        self.assertTrue(apply("hook.burn_text", self.plain, self.out, self.META))
        for time in (0.0, 2.3):
            drawn = np.abs(frame(self.out, time) - frame(self.plain, time)).max(axis=2) > 60
            rows, columns = np.nonzero(drawn)
            self.assertGreater(len(rows), 200, time)
            # the strict zone, scaled from 1080x1920 to the 270 px wide frame
            self.assertTrue(30 <= columns.min() and columns.max() <= 235 and 67 <= rows.min() and rows.max() <= 312)
            self.assertGreater(columns.max() - columns.min(), 100)           # large
        self.assertLess(np.abs(frame(self.out, 2.8) - frame(self.plain, 2.8)).max(), 30)
        self.assertGreater(loud(self.out, 1, 2), 0.1)
        self.assertIn(f"{pacing.HOOK_TEXT}=2.5", pacing._comment(Media(self.out)))
        self.assertFalse(apply("hook.burn_text", self.out, self.dir / "twice.mp4", self.META))

    def test_what_is_left_alone(self):
        early = {"timeline": {"texts": [{"text": "HI", "start": 1, "duration": 1}]}, **self.META}
        for meta in ({}, {"hook": "  "}, {"hook": 3}, early, {"format": "seamless_loop", **self.META}):
            self.assertFalse(apply("hook.burn_text", self.plain, self.out, meta), meta)
        wide = film(self.dir / "wide.mp4", [("color=c=gray:size=480x270:rate=24", 6, 0.3)])
        self.assertFalse(apply("hook.burn_text", wide, self.out, self.META))
        with self.assertRaisesRegex(ValueError, "at most 50"):
            apply("hook.burn_text", self.plain, self.out, {"hook": "x" * 51})

    def test_pacing_does_not_touch_the_burned_line(self):
        self.assertTrue(apply("hook.burn_text", self.plain, self.out, self.META))
        self.assertEqual(pacing._retime_from(Media(self.out, meta={})), 2.5)
        self.assertEqual(pacing._planned_texts(Media(self.out, meta={})), [(0.0, 2.5)])
        self.assertFalse(apply("hook.cold_open", self.out, self.dir / "moved.mp4"))


if __name__ == "__main__":
    unittest.main()

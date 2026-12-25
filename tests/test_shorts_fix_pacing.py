"""The pacing fixes, on pictures and tones ffmpeg draws itself. No model and no download: the speech model is stood in
for by the loudness gate (SHORTS_VAD=energy), by a fixed answer, or is missing."""
from __future__ import annotations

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
    import numpy as np
    HAVE = shutil.which("ffmpeg") is not None
except ImportError:
    HAVE = False

from shorts import models
from shorts.checks import pacing as checks
from shorts.fixes import improve, pacing, registry
from shorts.media import Media
from shorts.speech import vad
from shorts.vision import shots

if HAVE:
    from tests.shorts_media import ffmpeg

SIZE, FPS = "270x480", 24
MOVING = f"testsrc2=size={SIZE}:rate={FPS}"
FROZEN = f"{MOVING},trim=end_frame=1,loop=loop=-1:size=1,setpts=N/{FPS}/TB"


def color(name: str) -> str:
    return f"color=c={name}:size={SIZE}:rate={FPS}"


def film(path: Path, parts: list, loud: str | None = None) -> Path:
    """`parts` are (lavfi picture, seconds), cut one after another. `loud` is an ffmpeg expression in t: the gain of
    a 440 Hz tone over time; None leaves the file without sound."""
    args, total = [], sum(seconds for _, seconds in parts)
    for source, seconds in parts:
        args += ["-f", "lavfi", "-t", str(seconds), "-i", source]
    graph = "".join(f"[{i}:v]" for i in range(len(parts))) + f"concat=n={len(parts)}:v=1:a=0,format=yuv420p[v]"
    maps = ["-map", "[v]"]
    if loud:
        args += ["-f", "lavfi", "-t", str(total), "-i", f"aevalsrc='0.3*sin(2*PI*440*t)*({loud})':s=48000"]
        maps += ["-map", f"{len(parts)}:a", "-c:a", "aac", "-ac", "2"]
    ffmpeg(*args, "-filter_complex", graph, *maps, "-c:v", "libx264", "-preset", "ultrafast", str(path))
    return path


def apply(name: str, video: Path, out: Path, meta: dict | None = None) -> bool:
    return registry.get(name).apply(Media(video, meta=meta or {}), out)


def longest_quiet(video: Path) -> float:
    sound = Media(video).samples()[:, 0]
    blocks = sound[:len(sound) // 960 * 960].reshape(-1, 960)
    longest = run = 0
    for quiet in np.abs(blocks).max(axis=1) < 0.01:
        run = run + 1 if quiet else 0
        longest = max(longest, run)
    return longest * 0.02


def pitch(video: Path) -> float:
    sound = Media(video).samples()[:, 0]
    return float(np.abs(np.fft.rfft(sound)).argmax() * 48000 / len(sound))


def status(check, video: Path) -> str:
    return check(Media(video, meta={})).status


@unittest.skipUnless(HAVE, "needs ffmpeg and numpy")
class PacingFixTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name)
        # a tone with a breath every half second, as speech has, and nothing at all from second 4 to 8
        cls.pause = film(cls.tmp / "pause.mp4", [(MOVING, 12)], "(lt(t,4)+gte(t,8))*lt(mod(t,0.5),0.3)")
        cls.frozen = film(cls.tmp / "frozen.mp4", [(FROZEN, 9)], "1")
        cls.lull = film(cls.tmp / "lull.mp4", [(color("red"), 1.5), (color("blue"), 1.5), (MOVING, 6),
                                               (color("green"), 1.5), (color("white"), 1.5)])

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def setUp(self):
        env = mock.patch.dict(os.environ, {"SHORTS_VAD": "silero", "SHORTS_OFFLINE": "1"})
        fetch = mock.patch.object(models, "fetch", side_effect=models.ModelUnavailable("not in tests"))
        env.start(), fetch.start()
        self.addCleanup(env.stop)
        self.addCleanup(fetch.stop)
        self.out = self.tmp / f"{self.id().rsplit('.', 1)[-1]}.mp4"

    def test_the_three_fixes_are_found(self):
        self.assertLessEqual({"pacing.jump_cuts", "pacing.punch_in", "pacing.speed_up"}, set(registry.all()))
        self.assertEqual({}, registry.broken)

    # ----------------------------------------------------------------------- jump cuts

    def test_without_the_speech_model_a_quiet_pause_is_cut_out(self):
        before = self.pause.read_bytes()
        self.assertTrue(apply("pacing.jump_cuts", self.pause, self.out))
        self.assertAlmostEqual(8.3, Media(self.out).duration, delta=0.2)      # 12 s less a 4 s pause, 0.15 s each side
        self.assertLess(longest_quiet(self.out), 0.6)
        self.assertEqual(before, self.pause.read_bytes())

    def test_the_loop_keeps_jump_cuts_that_end_a_long_speech_pause(self):
        with mock.patch.dict(os.environ, {"SHORTS_VAD": "energy"}):
            outcome = improve(self.pause, self.tmp / "work", meta={})
        self.assertEqual("warn", outcome.before.results["pacing.speech_pauses"].status)
        self.assertIn("pacing.jump_cuts", outcome.applied, outcome.rejected)
        self.assertEqual("pass", outcome.after.results["pacing.speech_pauses"].status)

    def test_sound_between_two_sentences_is_not_a_pause(self):
        music = film(self.tmp / "music.mp4", [(MOVING, 12)], "if(between(t,4,8),0.3,1)")
        said = vad.Speech(((0.0, 4.0), (8.0, 12.0)), 12.0, "silero")
        with mock.patch.object(vad, "find", return_value=said):
            self.assertFalse(apply("pacing.jump_cuts", music, self.out))

    def test_quiet_speech_is_not_cut(self):
        said = vad.Speech(((0.0, 12.0),), 12.0, "silero")
        with mock.patch.object(vad, "find", return_value=said):
            self.assertFalse(apply("pacing.jump_cuts", self.pause, self.out))

    def test_no_sound_means_no_pauses(self):
        silent = film(self.tmp / "silent.mp4", [(MOVING, 8)], "0")
        self.assertFalse(apply("pacing.jump_cuts", silent, self.out))
        self.assertFalse(apply("pacing.jump_cuts", self.lull, self.out))
        self.assertFalse(self.out.exists())

    def test_the_plan_is_respected(self):
        def plan(text_end, role="voice"):
            return {"timeline": {"texts": [{"text": "hi", "start": 0, "duration": text_end}],
                                 "tracks": [{"role": role}]}}
        self.assertFalse(apply("pacing.jump_cuts", self.pause, self.out, plan(11)))     # a text is up past the pause
        self.assertFalse(apply("pacing.jump_cuts", self.pause, self.out, plan(1, "music")))
        self.assertFalse(apply("pacing.jump_cuts", self.pause, self.out, {"format": "seamless_loop"}))
        self.assertTrue(apply("pacing.jump_cuts", self.pause, self.out, plan(3)))
        self.assertAlmostEqual(8.3, Media(self.out).duration, delta=0.2)

    # ----------------------------------------------------------------------- punch-ins

    def test_a_punch_in_breaks_up_a_still_picture_and_keeps_length_and_sound(self):
        self.assertEqual("warn", status(checks.static_stretch, self.frozen))
        self.assertTrue(apply("pacing.punch_in", self.frozen, self.out))
        self.assertEqual("pass", status(checks.static_stretch, self.out))
        old, new = Media(self.frozen), Media(self.out)
        self.assertAlmostEqual(old.duration, new.duration, delta=0.1)
        self.assertEqual((old.video.width, old.video.height), (new.video.width, new.video.height))
        np.testing.assert_array_equal(old.samples(), new.samples())
        was, now = old.frames(fps=4, width=135)[1].astype(int), new.frames(fps=4, width=135)[1].astype(int)
        change = np.abs(was - now).mean(axis=(1, 2, 3))
        self.assertLess(max(change[0], change[-1]), 4)          # starts and ends wide
        self.assertGreater(change.max(), 15)

    def test_the_loop_keeps_the_punch_in(self):
        outcome = improve(self.frozen, self.tmp / "punch-work", meta={})
        self.assertIn("pacing.punch_in", outcome.applied, outcome.rejected)
        self.assertEqual("pass", outcome.after.results["pacing.static_stretch"].status)

    def test_a_planned_text_is_never_reframed(self):
        meta = {"timeline": {"texts": [{"text": "hi", "start": 0, "duration": 9}]}}
        self.assertFalse(apply("pacing.punch_in", self.frozen, self.out, meta))

    def test_a_long_video_may_have_hundreds_of_punch_ins(self):
        spans = [(i, i + 0.5) for i in range(300)]
        ffmpeg("-f", "lavfi", "-i", f"{color('red')},drawbox=enable='{pacing._either(spans)}':w=8:h=8",
               "-frames:v", "2", "-f", "null", "-")

    def test_a_lively_video_is_left_alone(self):
        even = film(self.tmp / "even.mp4", [(color(name), 2) for name in ("red", "blue", "green", "white")])
        for name in ("pacing.punch_in", "pacing.speed_up"):
            self.assertFalse(apply(name, even, self.out), name)

    # ----------------------------------------------------------------------- speed

    def test_a_silent_lull_is_sped_up(self):
        self.assertEqual("warn", status(checks.mid_lull, self.lull))
        self.assertTrue(apply("pacing.speed_up", self.lull, self.out))
        self.assertEqual("pass", status(checks.mid_lull, self.out))
        self.assertAlmostEqual(9.6, Media(self.out).duration, delta=0.3)        # the 6 s shot in 3.6 s
        self.assertEqual(4, len(shots.cuts(Media(self.out, meta={}))))
        self.assertIsNone(Media(self.out).audio)

    def test_a_dragging_ending_with_sound_is_sped_up_a_little_at_the_same_pitch(self):
        ending = film(self.tmp / "ending.mp4", [(MOVING, 5), (color("blue"), 3)], "1")
        self.assertEqual("warn", status(checks.dead_ending, ending))
        self.assertTrue(apply("pacing.speed_up", ending, self.out))
        self.assertEqual("pass", status(checks.dead_ending, self.out))
        self.assertAlmostEqual(5 + 3 / 1.25, Media(self.out).duration, delta=0.2)
        self.assertAlmostEqual(440, pitch(self.out), delta=3)

    def test_a_video_is_sped_up_only_once(self):
        slow = film(self.tmp / "slow.mp4", [(MOVING, 3), (color("blue"), 7), (MOVING, 3), (color("red"), 3)], "1")
        outcome = improve(slow, self.tmp / "once-work", meta={})
        self.assertEqual(1, outcome.applied.count("pacing.speed_up"), outcome.rejected)
        # both still stretches at 1.25x and no faster: 3 + 7/1.25 + 3 + 3/1.25
        self.assertGreaterEqual(Media(outcome.path).duration, 14 - 0.2)
        self.assertFalse(apply("pacing.speed_up", outcome.path, self.out))
        reframed = self.tmp / "once-punched.mp4"
        self.assertTrue(apply("pacing.punch_in", outcome.path, reframed))        # the mark survives a re-encode
        self.assertFalse(apply("pacing.speed_up", reframed, self.out))

    def test_quiet_sound_is_still_something_to_hear(self):
        soft = film(self.tmp / "soft.mp4", [(MOVING, 5), (color("blue"), 3)], "if(lt(t,5),1,0.03)")  # 30 dB under
        self.assertTrue(apply("pacing.speed_up", soft, self.out))
        self.assertAlmostEqual(5 + 3 / 1.25, Media(self.out).duration, delta=0.2)

    def test_speed_never_goes_below_the_shortest_length(self):
        short = film(self.tmp / "short.mp4", [(color("red"), 1), (color("blue"), 5.5), (color("green"), 1)])
        self.assertEqual("warn", status(checks.mid_lull, short))
        self.assertFalse(apply("pacing.speed_up", short, self.out))           # 7.5 s would become 5.6 s
        self.assertFalse(self.out.exists())

    def test_speed_leaves_planned_music_alone(self):
        meta = {"timeline": {"tracks": [{"role": "music"}]}}
        self.assertFalse(apply("pacing.speed_up", self.lull, self.out, meta))


if __name__ == "__main__":
    unittest.main()

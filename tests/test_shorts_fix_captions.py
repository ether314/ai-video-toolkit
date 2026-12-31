"""The captions fix. The videos are a plain dark picture with a tone; faster-whisper, the text detector and the reader
are stand-ins. The stand-in detector finds the light pixels that really are in the frames, and the reader "reads"
the words it was told are written there. No model is downloaded and no voice is used."""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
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
from shorts.checks import registry as checks
from shorts.fixes import captions, improve, registry
from shorts.media import Media
from shorts.vision import text

if HAVE:
    from tests.shorts_media import ffmpeg, make_video

W, H = 540, 960
ZONE = (60, 135, 470, 624)          # the strict safe zone on a 540x960 frame
COVERAGE = "text.caption_coverage"
SPOKEN = (("Big", 0.5, 0.9), ("cats", 0.9, 1.3), ("sleep", 1.3, 1.8), ("all", 1.8, 2.2), ("day.", 2.2, 2.7),
          ("Small", 4.0, 4.5), ("dogs", 4.5, 5.0), ("never", 5.0, 5.6), ("stop", 5.6, 6.1), ("running.", 6.1, 6.8))


class Whisper:
    """Stands in for faster_whisper.WhisperModel: "hears" `words` in any sound."""

    def __init__(self, words, sure=0.95):
        self.words, self.sure = words, sure

    def __call__(self, *args, **kwargs):
        return self

    def transcribe(self, sound, **kwargs):
        words = [SimpleNamespace(word=f" {w}", start=a, end=b, probability=self.sure) for w, a, b in self.words]
        return iter([SimpleNamespace(words=words)]), None


class Frames:
    """Stands in for shorts.vision.text: boxes the light pixels of each sample, and reads there what `lines` says."""

    def __init__(self):
        self.lines = [("Big cats sleep all", 0.0, 2.2), ("day.", 2.2, 3.9), ("Small dogs never stop", 3.9, 6.1),
                      ("running.", 6.1, 8.0)]
        self.words: dict = {}

    def find(self, media):
        def make():
            times, frames = media.frames(fps=text.FPS, width=W)
            samples = []
            for time, image in zip(times, frames):
                rows, columns = np.nonzero(image.max(axis=2) > 180)
                boxes = ()
                if len(rows):
                    box = (columns.min() / W, rows.min() / H, (columns.max() + 1) / W, (rows.max() + 1) / H)
                    self.words[id(image), box] = next((w for w, a, b in self.lines if a <= time < b), "word")
                    boxes = (text.Box(box, (), 0.9),)
                samples.append(text.Sample(float(time), image, boxes))
            return samples
        return media.cached("stand.text", make)

    def read(self, image, box):
        return text.Line(self.words[id(image), box.box], 0.95)


def light(video: Path, at: float):
    """(left, top, right, bottom) of the light pixels in the frame at `at`, or None."""
    frame = Media(video).frames(fps=10, width=W)[1][round(at * 10)]
    rows, columns = np.nonzero(frame.max(axis=2) > 180)
    return (columns.min(), rows.min(), columns.max(), rows.max()) if len(rows) else None


@unittest.skipUnless(HAVE, "needs ffmpeg, numpy and Pillow")
class CaptionsFixTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name).resolve()
        cls.talk = make_video(cls.tmp / "talk.mp4", picture="color=c=0x202020", size=f"{W}x{H}", fps=10)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def setUp(self):
        self.frames = Frames()
        self.hear(SPOKEN)
        for patch in (mock.patch.dict(os.environ, {"SHORTS_OFFLINE": "1"}),
                      mock.patch.object(models, "fetch", side_effect=models.ModelUnavailable("not in tests")),
                      mock.patch.object(models, "fetch_folder", lambda name: self.tmp / name),
                      mock.patch.object(text, "find", self.frames.find),
                      mock.patch.object(text, "Reader", lambda: self.frames)):
            patch.start()
            self.addCleanup(patch.stop)
        self.out = self.tmp / f"{self.id().rsplit('.', 1)[-1]}.mp4"

    def hear(self, words, sure=0.95):
        patch = mock.patch.dict(sys.modules, {"faster_whisper": SimpleNamespace(WhisperModel=Whisper(words, sure))})
        patch.start()
        self.addCleanup(patch.stop)

    def apply(self, video: Path | None = None, meta: dict | None = None, **settings) -> bool:
        media = Media(video or self.talk, meta=meta or {})
        if settings:
            media.spec.values["text.captions"] = settings
        return registry.get("text.captions").apply(media, self.out)

    def coverage(self, video: Path, meta: dict | None = None):
        return checks.get(COVERAGE).run(Media(video, meta=meta or {}))

    def refused(self, error, message: str, **given) -> None:
        with self.assertRaisesRegex(error, message):
            self.apply(**given)
        self.assertFalse(self.out.exists())

    # ----------------------------------------------------------------------- the lines

    def test_words_are_cut_into_short_lines(self):
        lines = captions.group([*SPOKEN[:5], ("a", 2.8, 2.9), ("well", 4.0, 4.3), ("-known", 4.3, 4.6),
                                ("extraordinarily", 4.6, 5.2), ("complicated", 5.2, 5.9)])
        self.assertEqual([["Big", "cats", "sleep", "all"], ["day."], ["a"], ["well-known"], ["extraordinarily"],
                          ["complicated"]], [[word for word, _, _ in line] for line in lines])

    def test_a_line_stays_long_enough_and_never_runs_into_the_next(self):
        found = captions.timed([[("Go", 1.0, 1.1)], [("now", 1.4, 1.5)], [("please", 3.0, 3.2)]], total=3.4,
                               min_s=0.7, max_cps=20)
        self.assertEqual([(1.0, 1.4), (1.4, 2.1), (3.0, 3.4)], [(a, round(b, 3)) for a, b, _ in found])

    # ----------------------------------------------------------------------- burning in

    def test_the_fix_loop_captions_an_uncaptioned_video(self):
        self.assertEqual("warn", self.coverage(self.talk).status)
        before = self.talk.read_bytes()
        outcome = improve(self.talk, self.tmp / "work", meta={})
        self.assertIn("text.captions", outcome.applied, outcome.rejected)
        self.assertEqual("pass", outcome.after.results[COVERAGE].status, outcome.after.results[COVERAGE])
        self.assertEqual(before, self.talk.read_bytes())

    def test_each_style_is_drawn_inside_the_safe_zone_and_the_sound_is_untouched(self):
        for style in captions.STYLES:
            with self.subTest(style):
                self.assertTrue(self.apply(style=style))
                left, top, right, bottom = light(self.out, 1.5)
                self.assertTrue(ZONE[0] <= left and right <= ZONE[2] and ZONE[1] <= top and bottom <= ZONE[3],
                                (left, top, right, bottom))
                self.assertGreater(top, H * 0.4)                     # the lower part of the zone
                self.assertIsNone(light(self.out, 0.2))              # nothing before anybody speaks
                self.assertIsNone(light(self.out, 7.8))
                np.testing.assert_array_equal(Media(self.talk).samples(), Media(self.out).samples())
                self.assertAlmostEqual(8.0, Media(self.out).duration, delta=0.15)

    def test_the_words_light_up_as_they_are_said(self):
        self.assertTrue(self.apply())
        frames = Media(self.out).frames(fps=10, width=W)[1].astype(int)

        def yellow(at):
            frame = frames[round(at * 10)]                            # BGR
            return int(((frame[..., 2] > 180) & (frame[..., 1] > 150) & (frame[..., 0] < 110)).sum())

        self.assertLess(yellow(0.7), yellow(2.0))

    def test_a_captioned_video_is_not_captioned_again(self):
        self.assertTrue(self.apply())
        first = self.out.with_name("first.mp4")
        self.out.rename(first)
        self.assertFalse(self.apply(first))                          # by its own mark
        copy = self.out.with_name("copy.mp4")
        ffmpeg("-i", str(first), "-map_metadata", "-1", "-c", "copy", str(copy))
        self.assertFalse(self.apply(copy))                           # by what the frames show
        self.assertFalse(self.out.exists())

    def test_captions_keep_clear_of_other_writing(self):
        sign = self.tmp / "sign.mp4"
        ffmpeg("-i", str(self.talk), "-vf", "drawbox=x=150:y=500:w=240:h=80:color=white:t=fill", "-c:a", "copy",
               str(sign))
        self.frames.lines = [("OPEN", 0.0, 8.0)]
        self.assertTrue(self.apply(sign))
        frame = Media(self.out).frames(fps=10, width=W)[1][15]
        rows, _ = np.nonzero(frame.max(axis=2) > 180)
        above = rows[rows < 495]
        self.assertTrue(len(above), "the caption has moved off the sign")
        self.assertFalse(((rows > 585) & (rows < 640)).any())

    def test_no_free_place_is_refused(self):
        wall = self.tmp / "wall.mp4"
        ffmpeg("-i", str(self.talk), "-vf", "drawbox=x=60:y=100:w=420:h=600:color=white:t=fill", "-c:a", "copy",
               str(wall))
        self.frames.lines = [("SALE", 0.0, 8.0)]
        self.refused(ValueError, "no free place", video=wall)

    # ----------------------------------------------------------------------- the plan

    def plan(self, role: str, track: str = "voice") -> dict:
        return {"timeline": {"texts": [{"text": "WAIT FOR IT", "start": 0, "duration": 1.0, "role": role}],
                             "tracks": [{"role": track}]}}

    def test_a_plan_with_captions_or_only_music_is_left_alone(self):
        self.assertFalse(self.apply(meta=self.plan("caption")))
        self.assertFalse(self.apply(meta=self.plan("hook", "music")))
        self.assertFalse(self.out.exists())

    def test_captions_added_under_a_planned_hook_count(self):
        meta = self.plan("hook")
        self.assertEqual("fail", self.coverage(self.talk, meta).status)
        outcome = improve(self.talk, self.tmp / "hook-work", meta=meta)
        self.assertIn("text.captions", outcome.applied, outcome.rejected)
        self.assertEqual("pass", outcome.after.results[COVERAGE].status, outcome.after.results[COVERAGE])

    def test_other_writing_does_not_stand_in_for_captions_under_a_plan(self):
        sign = self.tmp / "exit.mp4"
        ffmpeg("-i", str(self.talk), "-vf", "drawbox=x=150:y=300:w=240:h=80:color=white:t=fill", "-c:a", "copy",
               str(sign))
        self.frames.lines = [("big cats", 0.0, 8.0)]
        self.assertEqual("fail", self.coverage(sign, self.plan("hook")).status)

    # ----------------------------------------------------------------------- never a pass on what was not read

    def test_a_missing_speech_or_text_model_is_skipped_with_the_reason(self):
        with mock.patch.dict(sys.modules, {"faster_whisper": None}):
            self.refused(models.ModelUnavailable, "faster-whisper")
        with mock.patch.object(text, "find", side_effect=models.ModelUnavailable("no detector")):
            self.refused(models.ModelUnavailable, "no detector")
            outcome = improve(self.talk, self.tmp / "no-model", meta={})
        self.assertNotIn("text.captions", outcome.applied)

    def test_words_that_cannot_be_trusted_are_not_burned_in(self):
        self.hear(SPOKEN, sure=0.2)
        self.refused(ValueError, "unsure")

    def test_another_language_is_not_transcribed(self):
        self.refused(ValueError, "language", meta={"language": "de"})

    def test_an_unknown_style_is_refused(self):
        self.refused(ValueError, "no caption style", style="timer")

    def test_a_damaged_picture_leaves_no_file(self):
        data = bytearray(self.talk.read_bytes())
        start = data.index(b"mdat") + 4
        for at in range(start + 200, start + 200 + (data.index(b"moov") - start) // 2):
            data[at] = (at * 7919) % 251
        broken = self.tmp / "broken.mp4"
        broken.write_bytes(bytes(data))
        with self.assertRaises((RuntimeError, ValueError)):
            self.apply(broken)
        self.assertFalse(self.out.exists())

    def test_nothing_to_caption(self):
        self.hear(SPOKEN[:2])
        self.assertFalse(self.apply())
        silent = make_video(self.tmp / "silent.mp4", size="270x480", seconds=2, fps=10, sound=None)
        self.assertFalse(self.apply(silent))
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()

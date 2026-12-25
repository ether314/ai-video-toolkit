"""The first-three-seconds checks, on drawn frames and generated tones. The two OCR models have stand-ins: "text" is a
white block in the bottom strip of the picture, and the reader says whatever the test tells it to. Nothing is
downloaded."""
from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    import cv2                  # noqa: F401
    import numpy as np
    HAVE = shutil.which("ffmpeg") is not None
except ImportError:
    HAVE = False

from shorts import models
from shorts.checks import registry
from shorts.media import Media
from shorts.report import run_checks
from shorts.vision import text

if HAVE:
    from tests.shorts_media import ffmpeg

FRAME, CHANGE, SOUND, TEXT = "hook.first_frame", "hook.early_change", "hook.early_sound", "hook.text"
W, H, FPS, RATE = 270, 480, 10, 48000


def detail() -> "np.ndarray":
    """A sharp black and white checkerboard: all the contrast and detail a frame can have."""
    rows, columns = np.mgrid[0:H, 0:W]
    return np.repeat((((rows // 30 + columns // 30) % 2) * 255).astype(np.uint8)[..., None], 3, axis=2)


def flat(level: int = 128) -> "np.ndarray":
    return np.full((H, W, 3), level, np.uint8)


def block(frame: "np.ndarray", left: int, top: int, width: int, height: int, color=(255, 255, 255)) -> "np.ndarray":
    out = frame.copy()
    out[top:top + height, left:left + width] = color
    return out


def sound(path: Path, *, start: float = 0.0, seconds: float = 4.0, level: float = 0.3) -> Path:
    """A tone from `start` on; silence before it."""
    times = np.arange(round(seconds * RATE)) / RATE
    tone = np.where(times >= start, level * np.sin(2 * np.pi * 440 * times), 0.0)
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(RATE)
        out.writeframes((tone * 32767).astype("<i2").tobytes())
    return path


@unittest.skipUnless(HAVE, "needs ffmpeg, numpy and opencv")
class Base(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = Path(folder.name)

    def draw(self, picture=lambda time: detail(), *, seconds: float = 4.0, audio: Path | None = None,
             audio_delay: float = 0.0, name: str = "v.mp4") -> Path:
        """A video whose frame at `time` is picture(time)."""
        raw = self.tmp / "frames.raw"
        with raw.open("wb") as out:
            for number in range(round(seconds * FPS)):
                out.write(picture(number / FPS).tobytes())
        args = ["-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", str(raw)]
        if audio:
            args += ["-itsoffset", str(audio_delay), "-i", str(audio), "-c:a", "aac", "-b:a", "128k"]
        ffmpeg(*args, "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(self.tmp / name))
        return self.tmp / name

    def result(self, ident: str, video: Path, meta: dict | None = None):
        return run_checks(Media(video, meta=meta or {}), only=[ident]).results[ident]


class Listed(unittest.TestCase):
    def test_the_four_checks_are_in_the_hook_category(self):
        found = registry.all()
        self.assertEqual(registry.broken, {})
        for ident in (FRAME, CHANGE, SOUND, TEXT):
            self.assertEqual(found[ident].category, "hook", ident)


class FirstFrame(Base):
    def test_a_frame_with_contrast_and_detail_passes(self):
        result = self.result(FRAME, self.draw(seconds=1))
        self.assertEqual(result.status, "pass", result.message)

    def test_a_flat_frame_lacks_both(self):
        result = self.result(FRAME, self.draw(lambda time: flat(), seconds=1))
        self.assertEqual(result.status, "warn")
        self.assertIn("little contrast", result.message)
        self.assertIn("little detail", result.message)

    def test_a_soft_gradient_lacks_only_detail(self):
        ramp = np.repeat(np.tile(np.linspace(0, 255, W).astype(np.uint8), (H, 1))[..., None], 3, axis=2)
        result = self.result(FRAME, self.draw(lambda time: ramp, seconds=1))
        self.assertEqual(result.status, "warn")
        self.assertNotIn("little contrast", result.message)
        self.assertIn("little detail", result.message)

    def test_a_washed_out_frame_lacks_contrast(self):
        washed = (detail() // 8 + 100).astype(np.uint8)
        result = self.result(FRAME, self.draw(lambda time: washed, seconds=1))
        self.assertIn("little contrast", result.message)

    def test_only_the_very_first_frame_counts(self):
        weak_first = self.draw(lambda time: flat() if time == 0 else detail(), seconds=1, name="weak.mp4")
        strong_first = self.draw(lambda time: detail() if time == 0 else flat(), seconds=1, name="strong.mp4")
        self.assertEqual(self.result(FRAME, weak_first).status, "warn")
        self.assertEqual(self.result(FRAME, strong_first).status, "pass")

    def test_the_platform_may_set_the_floor(self):
        media = Media(self.draw(seconds=1), meta={})
        media.spec.values["hook.first_frame"] = {"min_detail": 1e9}
        self.assertEqual(run_checks(media, only=[FRAME]).results[FRAME].status, "warn")


class EarlyChange(Base):
    def test_a_cut_within_the_limit_passes(self):
        result = self.result(CHANGE, self.draw(lambda time: detail() if time < 1.0 else flat()))
        self.assertEqual(result.status, "pass", result.message)
        self.assertAlmostEqual(result.measured, 1.0, delta=0.11)

    def test_a_cut_that_comes_late_warns(self):
        result = self.result(CHANGE, self.draw(lambda time: detail() if time < 2.0 else flat()))
        self.assertEqual(result.status, "warn")
        self.assertIn("1.5 s", result.message)

    def test_something_moving_on_a_still_background_passes(self):
        moving = lambda time: block(flat(), 20 + int(time * 100), 100, 60, 60)
        self.assertEqual(self.result(CHANGE, self.draw(moving)).status, "pass")

    def test_a_change_of_color_at_the_same_brightness_counts(self):
        colors = lambda time: block(flat(), 0, 0, W, H, (0, 0, 200) if time < 0.5 else (0, 102, 0))
        self.assertEqual(self.result(CHANGE, self.draw(colors)).status, "pass")

    def test_a_still_picture_and_a_speck_warn(self):
        for name, picture in (("still", lambda time: detail()),
                              ("speck", lambda time: block(flat(), 10, 10, 8 if time > 0.5 else 0, 8))):
            with self.subTest(name):
                self.assertEqual(self.result(CHANGE, self.draw(picture, name=f"{name}.mp4")).status, "warn")


class EarlySound(Base):
    def test_sound_from_the_start_passes(self):
        result = self.result(SOUND, self.draw(audio=sound(self.tmp / "a.wav")))
        self.assertEqual(result.status, "pass", result.message)
        self.assertLess(result.measured, 0.1)

    def test_a_silent_opening_warns(self):
        result = self.result(SOUND, self.draw(audio=sound(self.tmp / "a.wav", start=1.0)))
        self.assertEqual(result.status, "warn")
        self.assertAlmostEqual(result.measured, 1.0, delta=0.08)

    def test_a_sound_track_that_starts_late_is_counted_from_the_picture(self):
        video = self.draw(audio=sound(self.tmp / "a.wav", seconds=3), audio_delay=1.0)
        result = self.result(SOUND, video)
        self.assertEqual(result.status, "warn", result.measured)
        self.assertAlmostEqual(result.measured, 1.0, delta=0.08)

    def test_no_sound_at_all_warns(self):
        silent = self.draw(audio=sound(self.tmp / "a.wav", level=0.0), name="silent.mp4")
        mute = self.draw(name="mute.mp4")
        for video in (silent, mute):
            with self.subTest(video.name):
                self.assertEqual(self.result(SOUND, video).status, "warn")


def plan(*texts) -> dict:
    """Meta with a timeline of (words, start, duration, role) texts."""
    return {"timeline": {"texts": [{"text": w, "start": s, "duration": d, "role": r} for w, s, d, r in texts]}}


class Unavailable:
    """The OCR models are not there."""

    def __enter__(self):
        def missing(name, **_):
            raise models.ModelUnavailable(f"the {name} model is not downloaded")
        self.patch = mock.patch.object(models, "fetch", missing)
        self.patch.start()

    def __exit__(self, *error):
        self.patch.stop()


class PlannedText(Base):
    def judge(self, meta):
        if not hasattr(self, "video"):
            self.video = self.draw(seconds=1)
        with Unavailable():                  # a plan is judged without any model
            return self.result(TEXT, self.video, meta)

    def test_a_short_line_from_the_start_passes(self):
        result = self.judge(plan(("WAIT FOR IT", 0.0, 1.5, "hook"), ("a caption later on", 1.5, 2.0, "caption")))
        self.assertEqual(result.status, "pass", result.message)
        self.assertEqual(result.measured, {"start": 0.0, "chars": 11})

    def test_text_that_comes_late_warns(self):
        result = self.judge(plan(("WAIT FOR IT", 1.0, 2.0, "hook")))
        self.assertEqual(result.status, "warn")
        self.assertIn("comes at 1.0s", result.message)

    def test_a_line_too_long_to_read_warns(self):
        result = self.judge(plan(("word " * 16, 0.0, 6.0, "hook")))
        self.assertEqual(result.status, "warn")
        self.assertIn("not read by 3s", result.message)

    def test_a_line_that_is_gone_too_soon_warns(self):
        result = self.judge(plan(("these are forty characters of hook text!", 0.0, 0.8, "hook")))
        self.assertEqual(result.status, "warn")
        self.assertIn("gone after 0.8s", result.message)

    def test_the_hook_line_is_judged_and_not_the_labels_beside_it(self):
        result = self.judge(plan(("x" * 80, 0.0, 3.0, "label"), ("GUESS", 0.0, 1.0, "hook")))
        self.assertEqual((result.status, result.measured["chars"]), ("pass", 5), result.message)

    def test_without_a_hook_role_all_the_opening_text_counts(self):
        result = self.judge(plan(("x" * 40, 0.0, 3.0, "title"), ("y" * 40, 0.2, 3.0, "caption")))
        self.assertEqual(result.status, "warn")
        self.assertEqual(result.measured["chars"], 81)

    def test_a_plan_without_text_warns_even_when_the_picture_cannot_be_read(self):
        result = self.judge(plan())
        self.assertEqual(result.status, "warn")
        self.assertIn("no text on screen", result.message)

    def test_without_a_plan_or_models_it_is_skipped(self):
        result = self.judge({})
        self.assertEqual(result.status, "skip")
        self.assertIn("not downloaded", result.message)

    def test_a_missing_model_is_asked_for_once_per_video(self):
        asked = []

        def missing(name, **_):
            asked.append(name)
            raise models.ModelUnavailable(f"the {name} model is not downloaded")

        with mock.patch.object(models, "fetch", missing):
            results = run_checks(Media(self.draw(seconds=1), meta={}), only=[TEXT, "text.safe_zone"]).results
        self.assertEqual({result.status for result in results.values()}, {"skip"})
        self.assertEqual(asked, ["ppocr-det"])

    def test_a_broken_plan_is_an_error_not_a_pass(self):
        self.assertEqual(self.judge({"timeline": {"texts": [{"text": "no times"}]}}).status, "error")
        self.assertEqual(self.judge({"timeline": "nonsense"}).status, "error")


def white_boxes(model, image) -> tuple:
    """Stands in for the detector: a white block in the bottom eighth of the frame is a line of text."""
    height, width = image.shape[:2]
    rows, columns = np.nonzero(image[height * 7 // 8:].min(axis=2) > 200)
    if not rows.size:
        return ()
    top = height * 7 // 8
    box = (columns.min() / width, (top + rows.min()) / height, (columns.max() + 1) / width,
           (top + rows.max() + 1) / height)
    return (text.Box(box, (), 0.9),)


class ReadText(Base):
    """Text read from the picture, when there is no plan."""

    def judge(self, appears: float, words: str = "WAIT FOR IT", score: float = 0.9, meta: dict | None = None):
        class Reader:
            def read(self, image, box):
                return text.Line(words, score)

        def picture(time):
            frame = flat(40)
            return block(frame, 60, 440, 150, 24) if time >= appears else frame

        video = self.draw(picture, name=f"text-{appears}.mp4")
        with mock.patch.object(text, "_Model", lambda name: None), mock.patch.object(text, "_boxes", white_boxes), \
                mock.patch.object(text, "Reader", Reader):
            return self.result(TEXT, video, meta)

    def test_text_up_by_half_a_second_passes(self):
        for appears in (0.0, 0.5):
            with self.subTest(appears):
                result = self.judge(appears)
                self.assertEqual(result.status, "pass", result.message)
                self.assertEqual(result.measured, {"start": appears, "chars": 11})

    def test_text_that_comes_later_warns(self):
        result = self.judge(0.8)
        self.assertEqual(result.status, "warn")
        self.assertIn("comes at 1.0s", result.message)

    def test_long_text_warns(self):
        result = self.judge(0.0, words="word " * 16)
        self.assertEqual(result.status, "warn")
        self.assertIn("not read by 3s", result.message)

    def test_no_text_in_the_first_three_seconds_warns(self):
        result = self.judge(3.5)
        self.assertEqual(result.status, "warn")
        self.assertIn("no legible text", result.message)

    def test_text_that_cannot_be_read_is_not_judged(self):
        self.assertEqual(self.judge(0.0, score=0.1).status, "skip")

    def test_something_unreadable_that_shows_only_later_is_not_said_to_be_at_the_start(self):
        result = self.judge(2.5, score=0.1)
        self.assertEqual(result.status, "skip", result.message)
        self.assertIn("shows later", result.message)
        self.assertNotIn("at the start", result.message)

    def test_a_plan_without_text_still_has_the_picture_read(self):
        result = self.judge(0.0, meta=plan())
        self.assertEqual(result.status, "pass", result.message)


if __name__ == "__main__":
    unittest.main()

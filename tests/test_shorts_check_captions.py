"""The caption checks. The videos are generated with real letters on them; the text detector, the reader and the
speech model are stand-ins that are told where the writing is, what it says and what is heard. No model is
downloaded."""
from __future__ import annotations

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
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    HAVE = shutil.which("ffmpeg") is not None
except ImportError:
    HAVE = False

from shorts import models
from shorts.checks import registry
from shorts.media import Media
from shorts.report import run_checks
from shorts.vision import text

if HAVE:
    from editkit.effects import find_font
    from shorts.render import render
    from shorts.timeline import Clip, Text, Timeline
    from tests.shorts_media import ffmpeg

SIZE, CONTRAST = "text.size", "text.contrast"
SPEED, TIME = "text.reading_speed", "text.on_screen_time"
COVERAGE, GARBLED = "text.caption_coverage", "text.garbled"
IDS = (SIZE, CONTRAST, SPEED, TIME, COVERAGE, GARBLED)
W, H = 540, 960
BACKGROUND = (64, 64, 64)
WHITE, BLACK = (255, 255, 255), (0, 0, 0)


def font(points: int):
    path = find_font()
    return ImageFont.truetype(path, points) if path else ImageFont.load_default(points)


class Writing:
    """Words drawn on the video from `start` to `end`, and what the stand-in reader says they are."""

    def __init__(self, words: str, start=0.0, end=3.0, *, points=40, fill=WHITE, stroke=BLACK, y=480,
                 read=None, score=0.95):
        self.words, self.start, self.end, self.y = words, start, end, y
        self.read, self.score = words if read is None else read, score
        width = 0 if stroke is None else max(1, round(points / 14))
        face = font(points)
        left, top, right, bottom = face.getbbox(words, stroke_width=width)
        self.art = Image.new("RGBA", (right - left, bottom - top), (0, 0, 0, 0))
        ImageDraw.Draw(self.art).text((-left, -top), words, font=face, fill=(*fill, 255), stroke_width=width,
                                      stroke_fill=None if stroke is None else (*stroke, 255))
        self.x = (W - self.art.width) // 2
        margin = max(4, self.art.height // 4)
        self.box = ((self.x - margin) / W, (y - margin) / H, (self.x + self.art.width + margin) / W,
                    (y + self.art.height + margin) / H)


class Stand:
    """Stands in for shorts.vision.text.find and Reader."""

    def __init__(self):
        self.writings: list = []
        self.asked = 0

    def find(self, media):
        def make():
            self.asked += 1
            times, frames = media.frames(fps=text.FPS, width=W)
            return [text.Sample(float(time), image,
                                tuple(text.Box(w.box, (), 0.9) for w in self.writings if w.start <= time < w.end))
                    for time, image in zip(times, frames)]
        return media.cached("stand.text", make)

    def read(self, image, box):
        writing = next(w for w in self.writings if w.box == box.box)
        return text.Line(writing.read, writing.score)


@unittest.skipUnless(HAVE, "needs ffmpeg, numpy, OpenCV and Pillow")
class Base(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.stand = Stand()
        self.patch(text, "find", self.stand.find)
        self.patch(text, "Reader", lambda: self.stand)
        self.heard = None
        self.patch_modules(None)

    def patch(self, target, name, value):
        patcher = mock.patch.object(target, name, value)
        patcher.start()
        self.addCleanup(patcher.stop)
        return value

    def patch_modules(self, module):
        """None: faster-whisper is not installed."""
        patcher = mock.patch.dict(sys.modules, {"faster_whisper": module})
        patcher.start()
        self.addCleanup(patcher.stop)

    def hear(self, *words, fails=None, probability=0.9):
        """A stand-in faster-whisper that hears `words`, (word, start, end) each."""
        asked = self.heard = []

        class WhisperModel:
            def __init__(self, name, **options):
                asked.append((name, options))
                if fails:
                    raise fails

            def transcribe(self, sound, **options):
                found = [SimpleNamespace(word=f" {word}", start=start, end=end, probability=probability)
                         for word, start, end in words]
                return iter([SimpleNamespace(words=found, no_speech_prob=0.0)]), None

        self.patch_modules(SimpleNamespace(WhisperModel=WhisperModel))

    def video(self, *writings, seconds=3.0, background=BACKGROUND, sound=False) -> Path:
        self.stand.writings = list(writings)
        color = "0x%02x%02x%02x" % background
        args = ["-f", "lavfi", "-i", f"color=c={color}:size={W}x{H}:rate=16"]
        chain, last = [], "0:v"
        for number, writing in enumerate(writings):
            art = self.tmp / f"{number}.png"
            writing.art.save(art)
            args += ["-i", str(art)]
            chain.append(f"[{last}][{number + 1}:v]overlay=x={writing.x}:y={writing.y}:"
                         f"enable='gte(t,{writing.start})*lt(t,{writing.end})'[v{number}]")
            last = f"v{number}"
        if sound:
            args += ["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000"]
        if chain:
            args += ["-filter_complex", ";".join(chain)]
        args += ["-map", f"[{last}]" if chain else "0:v"]
        if sound:
            args += ["-map", f"{len(writings) + 1}:a", "-c:a", "aac"]
        out = self.tmp / "v.mp4"
        ffmpeg(*args, "-t", str(seconds), "-c:v", "libx264", "-preset", "ultrafast", "-crf", "15", "-pix_fmt",
               "yuv420p", str(out))
        return out

    def result(self, ident, video, meta=None):
        report = run_checks(Media(video, meta=meta or {}), only=[ident])
        self.assertEqual(report.ids("error"), [], report.to_markdown())
        return report.results[ident]


def plan(*texts, tracks=(), **meta):
    """meta with a timeline; a text is (words, start, duration)."""
    return {"timeline": {"texts": [{"text": words, "start": start, "duration": duration}
                                   for words, start, duration in texts], "tracks": list(tracks)}, **meta}


class SizeAndContrastTest(Base):
    def test_large_white_letters_with_an_outline_pass_both(self):
        video = self.video(Writing("HELLO WORLD"))
        size, contrast = self.result(SIZE, video), self.result(CONTRAST, video)
        self.assertEqual((size.status, contrast.status), ("pass", "pass"), (size, contrast))
        cap = font(40).getbbox("H")
        self.assertAlmostEqual(size.measured, 2 * (cap[3] - cap[1]), delta=9)       # 540 wide, told as 1080
        self.assertGreater(contrast.measured, 10)

    def test_small_letters_warn_and_tiny_letters_fail(self):
        small = self.result(SIZE, self.video(Writing("HELLO WORLD", points=23)))
        self.assertEqual(small.status, "warn", small)
        tiny = self.result(SIZE, self.video(Writing("HELLO WORLD", points=14)), plan(("HELLO WORLD", 0, 3)))
        self.assertEqual(tiny.status, "fail", tiny)
        self.assertLess(tiny.measured, 28)
        self.assertIn("'HELLO WORLD'", tiny.message)

    def test_small_letters_only_are_judged_by_the_capitals_they_imply(self):
        # capitals about 58 px on 1080 wide, the x-height about 42 at 40 points and 33 at 32
        result = self.result(SIZE, self.video(Writing("no one can see us", points=32)))
        self.assertEqual(result.status, "pass", result)

    def test_the_smallest_of_several_texts_is_reported(self):
        result = self.result(SIZE, self.video(Writing("HELLO WORLD"), Writing("SMALL PRINT", points=14, y=700)),
                             plan(("HELLO WORLD", 0, 3), ("SMALL PRINT", 0, 3)))
        self.assertEqual(result.status, "fail", result)
        self.assertIn("SMALL PRINT", result.message)

    def test_faint_letters_fail_and_dim_ones_warn(self):
        meta = plan(("HELLO WORLD", 0, 3))
        faint = self.result(CONTRAST, self.video(Writing("HELLO WORLD", fill=(112, 112, 112), stroke=None)), meta)
        self.assertEqual(faint.status, "fail", faint)
        self.assertLess(faint.measured, 3)
        dim = self.result(CONTRAST, self.video(Writing("HELLO WORLD", fill=(147, 147, 147), stroke=None)), meta)
        self.assertEqual(dim.status, "warn", dim)

    def test_white_letters_need_an_outline_on_a_light_picture(self):
        bare = self.result(CONTRAST, self.video(Writing("HELLO WORLD", stroke=None), background=(208, 208, 208)),
                           plan(("HELLO WORLD", 0, 3)))
        self.assertEqual(bare.status, "fail", bare)
        outlined = self.result(CONTRAST, self.video(Writing("HELLO WORLD"), background=(208, 208, 208)))
        self.assertEqual(outlined.status, "pass", outlined)

    def test_with_a_plan_other_writing_in_the_picture_is_not_judged(self):
        video = self.video(Writing("HELLO WORLD"), Writing("SHOP SIGN", points=14, y=700))
        self.assertEqual(self.result(SIZE, video, plan(("HELLO WORLD", 0, 3))).status, "pass")
        self.assertEqual(self.result(SIZE, video).status, "warn")      # no plan: a sign looks like a caption

    def test_a_plan_whose_texts_are_not_found_is_skipped(self):
        result = self.result(SIZE, self.video(Writing("SHOP SIGN")), plan(("HELLO WORLD", 0, 3)))
        self.assertEqual(result.status, "skip", result)

    def test_a_short_label_in_the_footage_is_not_taken_for_a_planned_caption(self):
        for label, words in (("ON", "BEANS TONIGHT"), ("AT", "WHAT A DAY")):
            video = self.video(Writing(words), Writing(label, points=14, y=700))
            result = self.result(SIZE, video, plan((words, 0, 3)))
            self.assertEqual(result.status, "pass", (label, result))

    def test_a_short_line_of_whole_words_is_still_a_planned_caption(self):
        video = self.video(Writing("SO"), Writing("GOOD", points=14, y=700))
        result = self.result(SIZE, video, plan(("SO GOOD", 0, 3)))
        self.assertEqual(result.status, "fail", result)

    def test_a_planned_text_that_was_never_measured_is_not_passed_over(self):
        video = self.video(Writing("HELLO WORLD"))
        for ident in (SIZE, CONTRAST):
            result = self.result(ident, video, plan(("HELLO WORLD", 0, 3), ("FAINT WORDS", 1, 2)))
            self.assertEqual(result.status, "warn", result)
            self.assertIn("'FAINT WORDS'", result.message)
        # too short for a sample to be sure to show it, or a single character, which is never judged
        result = self.result(CONTRAST, video, plan(("HELLO WORLD", 0, 3), ("BLINK", 1.1, 0.3), ("3", 0, 3)))
        self.assertEqual(result.status, "pass", result)

    def test_text_seen_once_is_not_judged_without_a_plan(self):
        for ident in (SIZE, CONTRAST):
            result = self.result(ident, self.video(Writing("HELLO", 1.0, 1.4, points=14)))
            self.assertEqual(result.status, "skip", result)

    def test_without_a_plan_numbers_and_specks_are_not_captions(self):
        speck = Writing("HELLO", points=12, stroke=None)
        speck.box = (speck.x / W, speck.y / H, (speck.x + speck.art.width) / W, (speck.y + speck.art.height) / H)
        self.assertTrue(0.008 < speck.box[3] - speck.box[1] < 0.015, speck.box)
        for writing in (Writing("00:07.733", points=23), speck):
            video = self.video(writing)
            for ident in (SIZE, CONTRAST):
                result = self.result(ident, video)
                self.assertEqual(result.status, "skip", (writing.words, result))

    def test_no_text_is_skipped(self):
        video = self.video()
        for ident in (SIZE, CONTRAST, SPEED, TIME, GARBLED):
            self.assertEqual(self.result(ident, video).status, "skip", ident)

    def test_a_missing_model_is_skipped(self):
        def missing(media):
            raise models.ModelUnavailable("could not download the ppocr-det model")
        self.patch(text, "find", missing)
        video = self.video(Writing("HELLO"))
        for ident in (SIZE, CONTRAST, SPEED, TIME, GARBLED):
            result = self.result(ident, video, {})
            self.assertEqual(result.status, "skip", ident)
            self.assertIn("ppocr-det", result.message)

    def test_a_busy_picture_behind_does_not_shrink_the_letters(self):
        picture = self.tmp / "busy.png"
        noise = np.random.RandomState(1).randint(0, 200, (24, 14, 3), np.uint8)
        cv2.imwrite(str(picture), cv2.resize(noise, (W, H)))
        writing = Writing("HELLO WORLD")
        self.stand.writings = [writing]
        art = self.tmp / "0.png"
        writing.art.save(art)
        video = self.tmp / "v.mp4"
        ffmpeg("-loop", "1", "-i", str(picture), "-i", str(art), "-filter_complex",
               f"[0:v][1:v]overlay=x={writing.x}:y={writing.y}", "-t", "3", "-r", "16", "-c:v", "libx264", "-preset",
               "ultrafast", "-crf", "15", "-pix_fmt", "yuv420p", str(video))
        size, contrast = self.result(SIZE, video), self.result(CONTRAST, video)
        self.assertEqual((size.status, contrast.status), ("pass", "pass"), (size, contrast))
        cap = font(40).getbbox("H")
        self.assertAlmostEqual(size.measured, 2 * (cap[3] - cap[1]), delta=12)

    def test_the_renderers_own_captions_pass(self):
        picture = self.tmp / "gray.png"
        cv2.imwrite(str(picture), np.full((H, W, 3), 64, np.uint8))
        timeline = Timeline(clips=[Clip(str(picture), 0, 2)],
                            texts=[Text("BIG NEWS TODAY", 0, 2, role="caption", position="center")])
        video = render(timeline, self.tmp / "r.mp4")

        def find(media):
            times, frames = media.frames(fps=text.FPS, width=W)
            samples = []
            for time, image in zip(times, frames):
                rows, columns = np.nonzero(np.abs(image.astype(int) - 64).max(axis=2) > 24)
                box = ((columns.min() - 8) / W, (rows.min() - 8) / H, (columns.max() + 8) / W,
                       (rows.max() + 8) / H)
                samples.append(text.Sample(float(time), image, (text.Box(box, (), 0.9),)))
            return samples

        self.patch(text, "find", find)
        self.stand.read = lambda image, box: text.Line("BIG NEWS TODAY", 0.9)
        report = run_checks(Media(video), only=list(IDS))
        for ident in (SIZE, CONTRAST, SPEED, TIME, GARBLED):
            self.assertEqual(report.results[ident].status, "pass", report.to_markdown())


class TimeTest(Base):
    def test_reading_speed_from_the_plan_needs_no_model(self):
        video = self.video()
        for words, status in (("x" * 18, "pass"), ("x" * 25, "warn"), ("x" * 40, "fail")):
            result = self.result(SPEED, video, plan((words, 0, 1)))
            self.assertEqual((result.status, result.measured), (status, len(words)), result)
        self.assertEqual(self.stand.asked, 0)

    def test_lines_that_come_and_go_together_are_read_together(self):
        result = self.result(SPEED, self.video(), plan(("a" * 15, 0, 1), ("b" * 15, 0, 1)))
        self.assertEqual((result.status, result.measured), ("fail", 31), result)

    def test_time_on_screen_from_the_plan(self):
        video = self.video()
        cases = ((("WOW", 0, 0.3), "pass"), (("SO VERY GOOD", 0, 0.8), "pass"), (("SO GOOD", 0, 0.5), "warn"),
                 (("WOW", 0, 0.1), "fail"))
        for item, status in cases:
            result = self.result(TIME, video, plan(item, ("THE END", 1, 2)))
            self.assertEqual(result.status, status, (item, result))

    def test_word_lists_are_the_words_shown_and_emoji_do_not_count(self):
        meta = {"timeline": {"texts": [{"text": "ignored", "start": 0, "duration": 1,
                                        "words": [["ab", 0, 0.5], ["cd\U0001f600", 0.5, 1]]}]}}
        self.assertEqual(self.result(SPEED, self.video(), meta).measured, 5)

    def test_without_a_plan_the_time_is_measured_in_the_frames(self):
        video = self.video(Writing("HELLO WORLD", 1.0, 2.0))
        time = self.result(TIME, video)
        self.assertEqual(time.status, "pass", time)
        self.assertAlmostEqual(time.measured, 1.0, delta=0.13)
        speed = self.result(SPEED, video)
        self.assertEqual(speed.status, "pass", speed)
        self.assertAlmostEqual(speed.measured, 11, delta=1.5)

    def test_without_a_plan_a_short_or_rushed_text_warns(self):
        short = self.result(TIME, self.video(Writing("SO GOOD", 0.9, 1.3)))
        self.assertEqual(short.status, "warn", short)
        self.assertLess(short.measured, 0.7)
        words = "THE QUICK BROWN FOX JUMPS"
        fast = self.result(SPEED, self.video(Writing(words, 1.0, 1.6, points=28)))
        self.assertEqual(fast.status, "warn", fast)
        self.assertGreater(fast.measured, 30)

    def test_one_misread_sample_does_not_count_a_caption_twice(self):
        words = "THE QUICK BROWN FOX"
        video = self.video(Writing(words, 0.0, 2.0, points=28))
        writing, = self.stand.writings
        reads = iter([words, words, "7HF QU1GK", words])
        self.stand.read = lambda image, box: text.Line(next(reads, writing.words), 0.9)
        result = self.result(SPEED, video)
        self.assertEqual(result.status, "pass", result)
        self.assertLess(result.measured, 11)


class CoverageTest(Base):
    SAID = (("we", 0.1, 0.3), ("cook", 0.3, 0.6), ("rice", 0.6, 0.9), ("and", 1.2, 1.4), ("beans", 1.4, 1.9),
            ("tonight", 1.9, 2.4))

    def test_every_spoken_word_captioned_passes(self):
        self.hear(*self.SAID)
        result = self.result(COVERAGE, self.video(sound=True),
                             plan(("We cook rice", 0, 1), ("and beans, tonight!", 1.2, 1.5)))
        self.assertEqual((result.status, result.measured), ("pass", 1), result)
        name, options = self.heard[0]
        self.assertEqual((name, options["local_files_only"]), ("tiny.en", True))

    def test_missing_words_are_named(self):
        self.hear(*self.SAID)
        result = self.result(COVERAGE, self.video(sound=True), plan(("We cook rice", 0, 1)))
        self.assertEqual((result.status, result.measured), ("fail", 0.5), result)
        self.assertIn("missing from 1.2s: 'and beans tonight'", result.message)

    def test_a_word_shown_at_another_time_does_not_count(self):
        self.hear(*self.SAID)
        result = self.result(COVERAGE, self.video(sound=True, seconds=8),
                             plan(("We cook rice", 0, 1), ("and beans tonight", 6, 1)))
        self.assertEqual((result.status, result.measured), ("fail", 0.5), result)

    def test_without_a_plan_the_captions_are_read_from_the_frames(self):
        self.hear(*self.SAID)
        video = self.video(Writing("WE COOK RICE", 0.0, 1.0), Writing("AND BEANS", 1.0, 3.0), sound=True)
        result = self.result(COVERAGE, video)
        self.assertEqual((result.status, result.measured), ("warn", 0.833), result)

    def test_without_a_plan_speech_without_captions_only_warns(self):
        self.hear(*self.SAID)
        result = self.result(COVERAGE, self.video(sound=True))
        self.assertEqual((result.status, result.measured), ("warn", 0), result)

    def test_without_a_plan_short_word_by_word_captions_never_fail(self):
        words = ("alpha", "bravo", "delta", "echo", "golf", "hotel", "kilo", "lima", "oscar", "tango")
        said = [(word, round(n * 0.3, 1), round(n * 0.3 + 0.3, 1)) for n, word in enumerate(words)]
        self.hear(*said)
        video = self.video(*(Writing(word.upper(), start, end) for word, start, end in said), sound=True)
        result = self.result(COVERAGE, video)
        self.assertEqual(result.status, "warn", result)
        self.assertLess(result.measured, 0.7)
        self.assertIn("short ones may be missed", result.message)

    def test_words_the_reader_ran_together_count(self):
        self.hear(*self.SAID)
        video = self.video(Writing("WE COOK RICE AND BEANS TONIGHT", points=24, read="WECOOKRICEANDBEANSTONIGHT"),
                           sound=True)
        result = self.result(COVERAGE, video)
        self.assertEqual((result.status, result.measured), ("pass", 1), result)

    def test_words_heard_with_little_confidence_only_warn(self):
        self.hear(*self.SAID, probability=0.2)
        result = self.result(COVERAGE, self.video(sound=True), plan(("We cook rice", 0, 1)))
        self.assertEqual((result.status, result.measured), ("warn", 0.5), result)
        self.assertIn("little confidence", result.message)

    def test_other_languages_are_not_judged_as_english(self):
        self.hear(*self.SAID)
        video = self.video(sound=True)
        for meta in (plan(("Cocinamos arroz", 0, 1), language="es"), plan(("\u4eca\u5929\u5403\u4ec0\u4e48", 0, 1))):
            result = self.result(COVERAGE, video, meta)
            self.assertEqual(result.status, "skip", result)
        self.assertEqual(self.heard, [])
        result = self.result(COVERAGE, video, plan(("We cook rice", 0, 1), language="en-US"))
        self.assertEqual(result.status, "fail", result)

    def test_noise_and_music_are_not_judged(self):
        self.hear(("you", 0, 1))
        self.assertIn("too few", self.result(COVERAGE, self.video(sound=True)).message)
        self.hear(*self.SAID)
        result = self.result(COVERAGE, self.video(sound=True), plan(tracks=[{"role": "music", "src": "a.mp3"}]))
        self.assertEqual(result.status, "skip", result)
        self.assertEqual(self.heard, [])

    def test_no_speech_model_is_skipped_never_passed(self):
        video = self.video(sound=True)
        result = self.result(COVERAGE, video, plan(("hello", 0, 1)))
        self.assertEqual(result.status, "skip", result)
        self.assertIn("faster-whisper", result.message)
        self.hear(fails=OSError("not in the cache"))
        result = self.result(COVERAGE, video, plan(("hello", 0, 1)))
        self.assertEqual(result.status, "skip", result)
        self.assertIn("tiny.en model is not on this computer", result.message)
        self.assertIn("WhisperModel('tiny.en')", result.message)

    def test_without_the_speech_model_a_voice_is_held_against_its_script(self):
        video = self.video(sound=True)
        voice = [{"role": "voice", "src": "v.wav"}]
        short = self.result(COVERAGE, video, plan(("We cook rice", 0, 1), tracks=voice,
                                                  script="We cook rice and beans tonight."))
        self.assertEqual((short.status, short.measured), ("fail", 0.5), short)
        self.assertIn("not transcribed", short.message)
        whole = self.result(COVERAGE, video, plan(("We cook rice and beans tonight", 0, 2), tracks=voice,
                                                  say="We cook rice and beans tonight."))
        self.assertEqual(whole.status, "skip", whole)
        self.assertIn("100%", whole.message)

    def test_a_video_without_sound_is_skipped(self):
        self.assertEqual(self.result(COVERAGE, self.video()).status, "skip")


class GarbledTest(Base):
    def test_broken_encoding_in_the_plan_fails_without_a_model(self):
        video = self.video()
        for words in ("Caf\u00c3\u00a9 time", "it\u00e2\u20ac\u2122s good", "what\ufffd"):
            result = self.result(GARBLED, video, plan((words, 0, 1)))
            self.assertEqual(result.status, "fail", (words, result))
        self.assertEqual(self.stand.asked, 0)

    def test_portuguese_capitals_before_punctuation_are_not_broken(self):
        video = self.video()
        for words in ("AMANH\u00c3\u2026", "\u201cMA\u00c7\u00c3\u201d", "IRM\u00c3\u2014 SIM", "MA\u00c7\u00c3\u00bb"):
            result = self.result(GARBLED, video, plan((words, 0, 1)))
            self.assertNotEqual(result.status, "fail", (words, result))
        for words in ("P\u00c3\u201cS", "SCH\u00c3\u2013N", "CAF\u00c3\u2030"):
            result = self.result(GARBLED, video, plan((words, 0, 1)))
            self.assertEqual(result.status, "fail", (words, result))

    def test_readable_words_pass(self):
        for words in ("THE BEST LUNCHES", "S\u00c3O PAULO", "Brrrr, strengths"):
            result = self.result(GARBLED, self.video(Writing("HELLO", read=words)))
            self.assertEqual(result.status, "pass", (words, result))

    def test_gibberish_and_unreadable_writing_warn(self):
        for read, score, said in (("XKRTPL SALE", 0.9, "gibberish"), ("OFEN 5ALF", 0.3, "cannot be read")):
            result = self.result(GARBLED, self.video(Writing("HELLO WORLD", read=read, score=score)))
            self.assertEqual(result.status, "warn", result)
            self.assertIn(said, result.message)

    def test_writing_seen_once_is_not_judged(self):
        result = self.result(GARBLED, self.video(Writing("HELLO", 1.0, 1.4, read="XKRTPL")))
        self.assertEqual(result.status, "skip", result)


class RegisteredTest(unittest.TestCase):
    def test_the_checks_are_listed_as_text_checks(self):
        found = registry.all()
        self.assertEqual({found[ident].category for ident in IDS}, {"text"})


if __name__ == "__main__":
    unittest.main()

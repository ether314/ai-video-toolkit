"""The still-photo formats: photo_slideshow and year_recap. Photos and songs are generated here."""
from __future__ import annotations

import importlib.util
import shutil
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

READY = all(importlib.util.find_spec(name) for name in ("numpy", "cv2", "PIL")) and shutil.which("ffmpeg") \
    and shutil.which("ffprobe")
BEATS = all(importlib.util.find_spec(name) for name in ("librosa", "pedalboard", "scipy", "soundfile", "soxr"))

if READY:
    import numpy as np
    from PIL import Image, ImageDraw

    from shorts import formats
    from shorts.assets import Asset, kind_of
    from shorts.formats import _stills
    from shorts.media import Media
    from shorts.render import render

RED, GREEN, BLUE = (220, 30, 30), (30, 190, 30), (30, 30, 220)      # RGB
RATE = 22050


@unittest.skipUnless(READY, "needs ffmpeg, numpy, opencv and Pillow")
class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name).resolve()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def photo(self, name: str, color=RED, size=(270, 480), taken: str | None = None, turned: bool = False) -> Asset:
        """A flat color with white bars, so that a move shows. `taken` goes into EXIF; `turned` marks it as
        stored on its side."""
        picture = Image.new("RGB", size, color)
        pen = ImageDraw.Draw(picture)
        for x in range(20, size[0], 60):
            pen.rectangle((x, 0, x + 6, size[1]), fill="white")
        for y in range(30, size[1], 90):
            pen.rectangle((0, y, size[0], y + 6), fill="white")
        path = self.dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        exif = Image.Exif()
        if taken:
            exif[0x8769] = {36867: taken}
        if turned:
            exif[274] = 6
        picture.save(path, exif=exif)
        return Asset(str(path), kind_of(path))

    def sound(self, name: str, samples) -> Asset:
        path = self.dir / name
        with wave.open(str(path), "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(RATE)
            out.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
        return Asset(str(path), "audio")

    def drums(self, name: str, seconds: float, loud_from: float = 0.0) -> Asset:
        """A hit every half second (120 BPM): quiet ticks up to `loud_from`, then kicks with a bass note."""
        samples = np.zeros(int(seconds * RATE))
        t = np.arange(int(0.2 * RATE)) / RATE
        kick = 0.8 * np.sin(2 * np.pi * 60 * t) * np.exp(-t * 25)
        tick = 0.15 * np.sin(2 * np.pi * 3000 * t) * np.exp(-t * 90)
        for hit in np.arange(0.0, seconds, 0.5):
            start = int(hit * RATE)
            part = kick if hit >= loud_from else tick
            samples[start:start + len(part)] += part[:len(samples) - start]
        clock = np.arange(len(samples)) / RATE
        samples += 0.25 * np.sin(2 * np.pi * 80 * clock) * (clock >= loud_from) * bool(loud_from)
        return self.sound(name, samples)

    def draw(self, timeline, name: str):
        """The timeline rendered small; its frames at 10 a second."""
        self.assertEqual(timeline.validate(), [])
        timeline.width, timeline.height, timeline.fps = 270, 480, 10
        media = Media(render(timeline, self.dir / name))
        return media.frames(fps=0, width=270)[1]

    def assertMoves(self, frames, clip):
        first, last = round(clip.start * 10) + 3, round((clip.start + clip.duration) * 10) - 1
        middle = slice(120, 330)                       # below the hook, above the caption
        change = np.abs(frames[first][middle].astype(int) - frames[last][middle]).mean()
        self.assertGreater(change, 2.0, f"the still at {clip.start}s does not move")

    def assertMostly(self, frame, color):
        pixel = np.median(frame[120:330].reshape(-1, 3), axis=0)[::-1]        # frames are BGR
        self.assertTrue(np.all(np.abs(pixel - color) < 60), f"{pixel} is not {color}")


class Slideshow(Base):
    LINES = "The door was open | Nobody had a key to it | Who was inside?"

    def assets(self):
        return [self.photo("s1.png", RED), self.photo("s2.png", GREEN), self.photo("s3.png", BLUE)]

    def make(self, assets=None, **options):
        options.setdefault("text", self.LINES)
        return formats.make("photo_slideshow", assets or self.assets(), options)

    def test_every_photo_gets_its_line_and_moves_and_the_hook_is_there_at_once(self):
        timeline = self.make()
        self.assertEqual(timeline.meta["format"], "photo_slideshow")
        self.assertEqual([Path(c.src).name for c in timeline.clips], ["s1.png", "s2.png", "s3.png"])
        self.assertNotIn("none", [c.motion for c in timeline.clips])
        self.assertEqual([t.text for t in timeline.texts], [line.strip() for line in self.LINES.split("|")])
        self.assertEqual((timeline.texts[0].role, timeline.texts[0].start), ("hook", 0.0))
        for text, clip in zip(timeline.texts, timeline.clips):
            self.assertEqual((text.start, text.duration), (clip.start, clip.duration))
            self.assertTrue(2.0 <= clip.duration <= 4.0, clip.duration)
        self.assertNotIn("beat_sync", timeline.meta)
        frames = self.draw(timeline, "slides.mp4")
        for clip, color in zip(timeline.clips, (RED, GREEN, BLUE)):
            self.assertMoves(frames, clip)
            self.assertMostly(frames[round(clip.start * 10) + 10], color)

    def test_a_title_is_the_hook_over_the_first_line(self):
        timeline = self.make(title="The locked room")
        self.assertEqual([(t.text, t.role, t.position) for t in timeline.texts[:2]],
                         [("The locked room", "hook", "upper"), ("The door was open", "caption", "lower")])

    def test_it_is_never_a_bare_slideshow(self):
        with self.assertRaisesRegex(ValueError, "one story line per photo, 3 of them, not 0"):
            formats.make("photo_slideshow", self.assets(), {})
        with self.assertRaisesRegex(ValueError, "not 2"):
            self.make(text="one | two")
        with self.assertRaisesRegex(ValueError, "empty"):
            self.make(text="one || three")
        with self.assertRaisesRegex(ValueError, "at least two photos"):
            self.make(assets=self.assets()[:1], text="one")
        listed = formats.make("photo_slideshow", self.assets(), {"lines": ["a", "b", "c"]})
        self.assertEqual([t.text for t in listed.texts], ["a", "b", "c"])

    def test_the_same_seed_gives_the_same_plan_and_seconds_are_honored(self):
        assets = self.assets()
        self.assertEqual(self.make(assets, seed=3).to_dict(), self.make(assets, seed=3).to_dict())
        plans = {str([(c.motion, c.transition) for c in self.make(assets, seed=s).clips]) for s in range(6)}
        self.assertGreater(len(plans), 1)
        self.assertAlmostEqual(self.make(assets, seconds=12).duration, 12.0, places=3)
        with self.assertRaisesRegex(ValueError, "too short"):
            self.make(assets, seconds=3)

    def test_a_wide_photo_is_shown_whole_and_exif_rotation_counts(self):
        wide = self.photo("wide.jpg", RED, size=(480, 270))
        turned = self.photo("turned.jpg", GREEN, size=(480, 270), turned=True)     # upright when shown
        timeline = self.make([wide, turned, self.photo("up.png", BLUE)])
        self.assertEqual([c.fit for c in timeline.clips], ["blur", "cover", "cover"])
        self.assertIn(timeline.clips[0].motion, _stills.ZOOMS)
        self.assertEqual({c.fit for c in self.make(fit="contain").clips}, {"contain"})
        with self.assertRaisesRegex(ValueError, "fit must be"):
            self.make(fit="stretch")

    def test_without_the_beat_packages_it_says_skipped(self):
        assets = self.assets() + [self.drums("plain.wav", 12)]
        with mock.patch.dict(sys.modules, {"editkit.beats": None}), \
                self.assertWarnsRegex(UserWarning, "not cut to the beat"):
            timeline = self.make(assets)
        self.assertTrue(timeline.meta["beat_sync"].startswith("skipped:"), timeline.meta["beat_sync"])
        self.assertEqual([c.start for c in timeline.clips], [c.start for c in self.make().clips])
        self.assertEqual([t.role for t in timeline.tracks], ["music"])

    @unittest.skipUnless(BEATS, "needs the packages of requirements-edit.txt")
    def test_the_changes_land_on_the_beat_and_a_short_song_starts_over(self):
        timeline = self.make(self.assets() + [self.drums("beat.wav", 4)], seconds=10.3)
        source_in = timeline.tracks[0].source_in
        for clip in timeline.clips[1:]:
            into_song = (clip.start + source_in) % 4
            self.assertLess(abs(into_song - round(into_song * 2) / 2), 0.05, f"{clip.start}s is off the beat")
        self.assertEqual(timeline.meta["beat_sync"], "2 of 2 changes on a beat")
        self.assertEqual(len(timeline.tracks), 3)
        self.assertAlmostEqual(timeline.tracks[1].start, 4 - source_in, places=2)
        self.assertEqual(timeline.validate(), [])


class YearRecap(Base):
    def assets(self):
        return [self.photo("r/c.png", BLUE, taken="2026:07:04 12:00:00"),
                self.photo("r/IMG_20260102_090000.png", RED),                      # dated by its name
                self.photo("r/b.png", GREEN, taken="2026:03:09 08:30:00"),
                self.photo("r/d.png", RED, taken="2026:07:20 18:00:00")]

    def make(self, assets=None, **options):
        return formats.make("year_recap", assets or self.assets(), options)

    def test_photos_go_by_the_date_they_were_taken_and_months_tell_the_story(self):
        timeline = self.make()
        self.assertEqual([Path(c.src).name for c in timeline.clips],
                         ["IMG_20260102_090000.png", "b.png", "c.png", "d.png"])
        self.assertEqual((timeline.meta["format"], timeline.meta["title"]), ("year_recap", "2026 in review"))
        self.assertNotIn("left_out", timeline.meta)
        hook, *captions = timeline.texts
        self.assertEqual((hook.text, hook.role, hook.start), ("2026 in review", "hook", 0.0))
        self.assertEqual([t.text for t in captions], ["January", "March", "July"])
        july = captions[-1]                                        # one caption over both July photos
        self.assertEqual(july.start, timeline.clips[2].start)
        self.assertAlmostEqual(july.start + july.duration, timeline.duration, places=3)
        self.assertNotIn("none", [c.motion for c in timeline.clips])
        frames = self.draw(timeline, "recap.mp4")
        for clip, color in zip(timeline.clips, (RED, GREEN, BLUE, RED)):
            self.assertMoves(frames, clip)
            self.assertMostly(frames[round(clip.start * 10) + 7], color)

    def test_another_years_photos_are_left_out_and_named(self):
        assets = self.assets() + [self.photo("r/old.png", taken="2019:05:05 05:05:05")]
        with self.assertRaisesRegex(ValueError, "from 2019, 2026: say which year"):
            self.make(assets)
        with self.assertWarnsRegex(UserWarning, "old.png"):
            timeline = self.make(assets, year=2026)
        self.assertEqual(timeline.meta["left_out"], ["old.png"])
        self.assertEqual(len(timeline.clips), 4)
        with self.assertRaisesRegex(ValueError, "at least three photos from 2019"), self.assertWarns(UserWarning):
            self.make(assets, year=2019)
            self.fail("unreachable")

    def test_a_date_is_never_made_up(self):
        plain = [self.photo(f"u/{name}.png") for name in ("one", "two", "three", "20260230")]     # no such day
        with self.assertRaisesRegex(ValueError, "say which year"):
            self.make(plain)
        with self.assertRaisesRegex(ValueError, "no date in one.png"):
            self.make(plain, year=2026)
        timeline = self.make(plain, year=2026, text="We moved | We painted | We stayed | We rested")
        self.assertEqual([Path(c.src).stem for c in timeline.clips], ["one", "two", "three", "20260230"])
        self.assertEqual([t.text for t in timeline.texts][1:], ["We moved", "We painted", "We stayed", "We rested"])
        with self.assertRaisesRegex(ValueError, "one story line per photo"):
            self.make(plain, year=2026, text="only one")

    def test_too_many_photos_are_thinned_from_first_to_last(self):
        many = [self.photo(f"m/2026-{month:02d}-{day:02d}.png", size=(90, 160))
                for month in range(1, 11) for day in (3, 17)]
        with self.assertWarns(UserWarning):
            timeline = self.make(many)
        self.assertEqual(len(timeline.clips), 15)
        self.assertEqual(len(timeline.meta["left_out"]), 5)
        self.assertEqual([Path(timeline.clips[i].src).name for i in (0, -1)], ["2026-01-03.png", "2026-10-17.png"])
        self.assertTrue(10 <= timeline.duration <= 20, timeline.duration)
        with self.assertWarns(UserWarning):
            self.assertEqual(len(self.make(many, max_photos=8).clips), 8)
        with self.assertRaisesRegex(ValueError, "max_photos"):
            self.make(many, max_photos="many")

    @unittest.skipUnless(BEATS, "needs the packages of requirements-edit.txt")
    def test_every_photo_comes_in_on_a_beat(self):
        timeline = self.make(self.assets() + [self.drums("recap.wav", 12)])
        source_in = timeline.tracks[0].source_in
        for clip in timeline.clips[1:]:
            into_song = clip.start + source_in
            self.assertLess(abs(into_song - round(into_song * 2) / 2), 0.05, f"{clip.start}s is off the beat")
        self.assertEqual(timeline.meta["beat_sync"], "3 of 3 changes on a beat")


if __name__ == "__main__":
    unittest.main()

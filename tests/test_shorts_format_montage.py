"""beat_montage, seamless_loop and pov_caption. All media is generated here."""
from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
import tempfile
import unittest
import warnings
import wave
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

NEEDED = ("numpy", "cv2", "PIL")
READY = (all(importlib.util.find_spec(name) for name in NEEDED)
         and shutil.which("ffmpeg") and shutil.which("ffprobe"))
BEATS = READY and all(importlib.util.find_spec(name) for name in
                      ("librosa", "scipy", "soxr", "soundfile", "pedalboard"))

if READY:
    import cv2
    import numpy as np

    from shorts.assets import Asset, kind_of
    from shorts.formats import _montage, make, registry
    from shorts.media import Media
    from shorts.render import render, sound
    from shorts_media import make_video

BEAT = 0.5           # 120 BPM
DROP_S = 8.0         # the bass comes in here
RATE = 44100


def song_file(path: Path, seconds: float = 30.0) -> Path:
    """Quiet ticks on every beat, then from DROP_S kicks with a bass note under them."""
    t = np.arange(int(seconds * RATE)) / RATE
    since = t % BEAT
    tick = 0.15 * np.sin(2 * np.pi * 2000 * t) * np.exp(-since * 80)
    kick = 0.6 * np.sin(2 * np.pi * 60 * t) * np.exp(-since * 14) + 0.2 * np.sin(2 * np.pi * 90 * t)
    sound = np.where(t < DROP_S, tick, tick + kick)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(RATE)
        handle.writeframes((sound * 32000).astype("<i2").tobytes())
    return path


def asset(path: Path) -> "Asset":
    return Asset(str(path), kind_of(path))


@unittest.skipUnless(READY, "needs ffmpeg, numpy, opencv and Pillow")
class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.song = asset(song_file(cls.dir / "song.wav"))
        cls.photos = []
        for i, color in enumerate(((40, 40, 200), (40, 200, 40), (200, 40, 40), (40, 200, 200))):
            picture = np.full((480, 270, 3), color, np.uint8)
            cv2.circle(picture, (60 + 40 * i, 120 + 60 * i), 50, (255, 255, 255), -1)
            path = cls.dir / f"photo{i}.png"
            cv2.imwrite(str(path), picture)
            cls.photos.append(asset(path))
        cls.clip = asset(make_video(cls.dir / "clip.mp4", size="270x480", seconds=6, gain_db=0))
        cls.short = asset(make_video(cls.dir / "short.mp4", size="270x480", seconds=3, sound=None))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def drawn(self, timeline, name: str):
        """Every frame of the rendered timeline, drawn small."""
        self.assertEqual(timeline.validate(), [])
        timeline.width, timeline.height = 270, 480
        media = Media(render(timeline, self.dir / name))
        return media.frames(fps=0, width=270)[1].astype(int)


class Plugins(Base):
    def test_the_three_formats_are_found(self):
        self.assertLessEqual({"beat_montage", "seamless_loop", "pov_caption"}, set(registry.all()))
        self.assertEqual(registry.broken, {})


@unittest.skipUnless(BEATS, "needs requirements-edit.txt")
class BeatMontage(Base):
    def build(self, assets=None, **options):
        return make("beat_montage", assets or [self.song, *self.photos], options)

    def test_cuts_land_on_the_beats_and_the_payoff_on_the_drop(self):
        timeline = self.build(title="Four places", payoff_text="This one")
        self.assertEqual(timeline.validate(), [])
        source_in = timeline.tracks[0].source_in
        cuts = [clip.start for clip in timeline.clips[1:]]
        for cut in cuts:       # the song has a beat every half second
            off = (cut + source_in) % BEAT
            self.assertLess(min(off, BEAT - off), 0.06, f"cut at {cut} s is off the beat")
        drop = timeline.meta["drop_s"]
        self.assertAlmostEqual(drop + source_in, DROP_S, delta=0.1)
        self.assertAlmostEqual(drop / timeline.duration, 0.4, delta=0.1)
        payoff = next(clip for clip in timeline.clips if clip.start == drop)
        self.assertEqual((payoff.src, payoff.transition), (self.photos[-1].path, "flash"))
        self.assertEqual(timeline.meta["beat_sync"], f"{len(cuts)} of {len(cuts)} cuts on a beat")
        self.assertTrue(all(0.45 <= clip.duration <= 2.05 for clip in timeline.clips))
        self.assertEqual([t.text for t in timeline.texts], ["Four places", "This one"])
        self.assertTrue(all(a.src != b.src for a, b in zip(timeline.clips, timeline.clips[1:])))
        self.assertEqual(timeline.to_dict(), self.build(title="Four places", payoff_text="This one").to_dict())

    def test_three_files_never_show_one_twice_in_a_row(self):
        for options in ({}, {"seed": 3}, {"payoff": "photo1.png"}):
            clips = self.build([self.song, *self.photos[:3]], **options).clips
            self.assertTrue(all(a.src != b.src for a, b in zip(clips, clips[1:])), options)
            self.assertEqual({clip.src for clip in clips}, {photo.path for photo in self.photos[:3]})

    def test_two_files_with_the_first_as_payoff_still_take_turns(self):
        timeline = self.build([self.song, *self.photos[:2]], payoff="photo0.png")
        shown = [clip.src for clip in timeline.clips]
        self.assertFalse(any(a == b == c for a, b, c in zip(shown, shown[1:], shown[2:])))

    def test_it_ends_on_the_picture_it_opened_with(self):
        timeline = self.build(seconds=6)
        self.assertAlmostEqual(timeline.duration, 6, delta=0.05)
        frames = self.drawn(timeline, "montage.mp4")
        self.assertLess(np.abs(frames[-1] - frames[0]).mean(), 3)

    def test_one_video_is_cut_with_jumps_and_runs_round(self):
        timeline = self.build([self.song, self.clip], seconds=8)
        clips = timeline.clips
        self.assertAlmostEqual(clips[0].source_in, clips[-1].duration, delta=0.001)
        self.assertEqual(clips[-1].source_in, 0.0)
        for before, after in zip(clips, clips[1:]):
            self.assertGreater(abs(after.source_in - (before.source_in + before.duration)), 0.1)

    def test_a_named_payoff_and_what_cannot_be_made(self):
        timeline = self.build(payoff="photo1.png")
        payoff = next(clip for clip in timeline.clips if clip.start == timeline.meta["drop_s"])
        self.assertEqual(payoff.src, self.photos[1].path)
        for assets, options in (([self.song, *self.photos], {"payoff": "nothing.png"}),
                                ([self.song, *self.photos], {"seconds": 90}),
                                ([self.song], {}), (self.photos, {})):
            with self.assertRaises(ValueError):
                make("beat_montage", assets, options)

    def test_without_the_beat_tracker_it_says_skipped(self):
        with mock.patch.dict(sys.modules, {"editkit.beats": None}), warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            timeline = self.build(seconds=8)
        self.assertEqual(timeline.validate(), [])
        self.assertTrue(timeline.meta["beat_sync"].startswith("skipped:"), timeline.meta["beat_sync"])
        self.assertIsNone(timeline.meta["drop_s"])
        self.assertTrue(any("not timed to the beat" in str(w.message) for w in said))


class SeamlessLoop(Base):
    def test_a_video_ends_on_its_first_frame_and_keeps_moving(self):
        timeline = make("seamless_loop", [self.clip])
        self.assertGreaterEqual(timeline.duration, 7)     # 5.7 usable seconds go round twice
        self.assertEqual([t.role for t in timeline.tracks], ["source"] * len(timeline.clips))
        self.assertAlmostEqual(timeline.tracks[-1].source_in + timeline.tracks[-1].duration,
                               timeline.tracks[0].source_in + 1 / 30, delta=0.001)  # across the end and its frame
        mixed = sound.mix(timeline, timeline.duration, [])
        self.assertGreater(np.sqrt(np.mean(mixed[-sound.RATE * 3 // 100:] ** 2)), 0.02)     # no gap at the seam
        frames = self.drawn(timeline, "loop.mp4")
        seam = np.abs(frames[-1] - frames[0]).mean()
        self.assertLess(seam, 3)
        self.assertGreater(np.abs(frames[len(frames) // 3] - frames[0]).mean(), 3 * max(seam, 1))

    def test_a_picture_moves_out_and_back(self):
        timeline = make("seamless_loop", [self.photos[0]], {"seconds": 2, "text": "round again"})
        self.assertEqual([(t.start, t.duration) for t in timeline.texts], [(0.0, 2.0)])
        frames = self.drawn(timeline, "still.mp4")
        seam = np.abs(frames[-1] - frames[0]).mean()
        self.assertLess(seam, 2)
        self.assertGreater(np.abs(frames[len(frames) // 2] - frames[0]).mean(), 2 * max(seam, 1))

    def test_the_closing_words_come_last_and_bad_requests_are_refused(self):
        timeline = make("seamless_loop", [self.clip], {"seconds": 5, "text": "starts it | and this"})
        opening, closing = timeline.texts
        self.assertEqual((opening.text, opening.start, closing.text), ("starts it", 0.0, "and this"))
        self.assertAlmostEqual(closing.start + closing.duration, timeline.duration, delta=0.001)
        for assets, options in (([self.song], {}), ([self.clip], {"seconds": 0.5}),
                                ([self.clip], {"text": "a | b | c"})):
            with self.assertRaises(ValueError):
                make("seamless_loop", assets, options)

    def test_short_clips_without_a_song_say_nothing_about_bars_or_are_refused(self):
        timeline = make("seamless_loop", [self.short], {"seconds": 3})    # two laps of 1.5 s
        self.assertEqual(timeline.validate(), [])
        self.assertNotIn("audio_loop", timeline.meta)
        tiny = asset(make_video(self.dir / "tiny.mp4", size="270x480", seconds=2.3, sound=None))
        with self.assertRaisesRegex(ValueError, "cannot be met by this short clip"):
            make("seamless_loop", [tiny], {"seconds": 2.02})

    def test_a_webm_is_as_long_as_its_picture_not_its_sound(self):
        path = self.dir / "long_sound.webm"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=270x480:rate=30:duration=4",
                        "-f", "lavfi", "-i", "sine=duration=7", "-c:v", "libvpx", "-c:a", "libopus", str(path)],
                       check=True)
        self.assertAlmostEqual(_montage.footage(asset(path)).length, 4, delta=0.1)

    @unittest.skipUnless(BEATS, "needs requirements-edit.txt")
    def test_seconds_with_a_song_does_not_claim_the_bars_do_not_fit(self):
        timeline = make("seamless_loop", [self.photos[0], self.song], {"seconds": 8})     # exactly 4 bars
        self.assertEqual(timeline.meta["audio_loop"], "length set by --seconds, not fitted to bars")

    @unittest.skipUnless(BEATS, "needs requirements-edit.txt")
    def test_with_a_song_the_length_is_whole_bars(self):
        timeline = make("seamless_loop", [self.photos[0], self.song])
        self.assertEqual(timeline.meta["audio_loop"], "4 bars")
        self.assertAlmostEqual(timeline.duration, 16 * BEAT, delta=0.1)
        self.assertEqual([(t.role, t.duration) for t in timeline.tracks], [("music", timeline.duration)])

    @unittest.skipUnless(BEATS, "needs requirements-edit.txt")
    def test_a_song_under_a_video_lasts_to_the_last_frame(self):
        timeline = make("seamless_loop", [self.clip, self.song])
        music, = timeline.tracks
        self.assertAlmostEqual(music.duration, timeline.duration, delta=0.001)


class PovCaption(Base):
    def test_one_take_with_the_line_from_the_first_frame_and_a_payoff_at_60_percent(self):
        timeline = make("pov_caption", [self.clip], {"text": "you open the door | it is not your house"})
        self.assertEqual(timeline.validate(), [])
        first, second = timeline.clips
        self.assertEqual((first.start, first.source_in, first.duration), (0.0, 0.0, 3.6))
        self.assertEqual((second.start, second.source_in, second.transition), (3.6, 3.6, "flash"))
        self.assertAlmostEqual(timeline.duration, 6, delta=0.05)
        self.assertEqual([(t.text, t.start) for t in timeline.texts],
                         [("POV: you open the door", 0.0), ("it is not your house", 3.6)])
        self.assertEqual([t.role for t in timeline.tracks], ["source"])
        self.assertEqual(len(self.drawn(timeline, "pov.mp4")), round(timeline.duration * 30))

    def test_a_silent_clip_one_line_and_what_cannot_be_made(self):
        timeline = make("pov_caption", [self.short], {"title": "POV you are early", "payoff_at": 2})
        self.assertEqual([(t.text, t.duration) for t in timeline.texts], [("POV you are early", 3.0)])
        self.assertEqual((timeline.clips[1].start, timeline.tracks), (2.0, []))
        for assets, options in (([self.photos[0]], {"text": "x"}), ([self.clip], {}),
                                ([self.clip], {"text": "x", "seconds": 20}),
                                ([self.clip], {"text": "x", "payoff_at": 5.9})):
            with self.assertRaises(ValueError):
                make("pov_caption", assets, options)

    @unittest.skipUnless(BEATS, "needs requirements-edit.txt")
    def test_a_song_puts_its_drop_on_the_payoff(self):
        timeline = make("pov_caption", [self.clip, self.song], {"text": "you wait"})
        music = timeline.tracks[-1]
        self.assertEqual(timeline.meta["payoff_beat"], "on the drop")
        self.assertAlmostEqual(music.source_in + timeline.meta["payoff_s"], DROP_S, delta=0.1)
        self.assertLess(music.gain_db, 0)


if __name__ == "__main__":
    unittest.main()

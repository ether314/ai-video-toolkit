"""Tests for editkit.audio and editkit.beats: generated tracks with a known tempo and drop. No network.
python -m unittest discover -s tests -v"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    import librosa  # noqa: F401
    import numpy as np
    import pedalboard  # noqa: F401
    import soundfile  # noqa: F401
    HAVE = True
except ImportError:          # the editor's packages are optional (requirements-edit.txt)
    HAVE = False

if HAVE:
    from editkit import audio, beats
    SR = audio.SR


def hit(kind: str, rng) -> np.ndarray:
    t = np.arange(int(0.2 * SR)) / SR
    attack = np.minimum(t / 0.001, 1.0)
    if kind == "kick":
        pitch = 45 + 110 * np.exp(-t / 0.03)
        return np.sin(2 * np.pi * np.cumsum(pitch) / SR) * np.exp(-t / 0.07) * attack
    noise = rng.standard_normal(t.size)
    if kind == "hat":
        return np.diff(noise, prepend=0.0) * np.exp(-t / 0.02) * attack * 0.6
    return noise * np.exp(-t / 0.04) * attack * 0.5      # snare


def make_track(bpm: float = 120.0, start: float = 0.237, bars: tuple[int, int, int] = (4, 4, 8),
               offbeat: float = 0.1, drift: float = 0.0):
    """Quiet hats, then a snare build-up, then kick and bass. Returns (mono, true beat times, drop beat)."""
    rng = np.random.default_rng(1)
    intro, build, drop = (4 * b for b in bars)
    total = intro + build + drop
    steps = 60.0 / bpm * (1 + drift * np.sin(2 * np.pi * np.arange(total + 1) / 48))
    times = start + np.concatenate([[0.0], np.cumsum(steps)])
    y = np.zeros(int((times[total] + 0.5) * SR))

    def add(at, sound, amp):
        i = int(round(at * SR))
        y[i:i + sound.size] += amp * sound[: y.size - i]

    for beat in range(total):
        t, length = times[beat], times[beat + 1] - times[beat]
        if beat < intro:
            add(t, hit("hat", rng), 0.1)
        elif beat < intro + build:
            add(t, hit("snare", rng), 0.15 + 0.2 * (beat - intro) / build)
            add(t + length / 2, hit("hat", rng), offbeat)
        else:
            add(t, hit("kick", rng), 0.8)
            add(t + length / 2, hit("hat", rng), offbeat * 2)
            if beat % 2:
                add(t, hit("snare", rng), 0.3)
            n = np.arange(int(0.6 * length * SR)) / SR
            add(t + 0.3 * length, np.sin(2 * np.pi * 55 * n) * np.minimum(n / 0.01, 1) * np.minimum((n[-1] - n) / 0.02, 1),
                0.3)
    return np.clip(y, -1, 1).astype(np.float32), times[:total], intro + build


def rms(y: np.ndarray, start: float, end: float) -> float:
    return float(np.sqrt(np.mean(np.square(y[..., int(start * SR):int(end * SR)], dtype=np.float64))))


@unittest.skipUnless(HAVE, "librosa/pedalboard not installed")
class BeatsTest(unittest.TestCase):
    def check(self, *, tolerance_ms: float = 10.0, **kwargs):
        mono, true, drop = make_track(**kwargs)
        found = beats.analyze(mono)
        times = np.array(found.times)
        errors = np.array([np.abs(times - t).min() for t in true]) * 1000
        self.assertLess(errors.max(), tolerance_ms, f"beat errors in ms: {errors.round(1)}")
        self.assertTrue(np.all(np.diff(times) > 0))
        inside = times[(times > true[0] - 0.05) & (times < true[-1] + 0.05)]
        self.assertEqual(len(inside), len(true), "no extra or missing beats")   # the grid also runs on past the drums
        self.assertAlmostEqual(found.times[found.drop], true[drop], delta=tolerance_ms / 1000)
        self.assertEqual(len(found.energy), len(times))
        self.assertTrue(all(0.0 <= e <= 1.0 for e in found.energy))
        return found

    def test_steady_tracks_are_within_a_third_of_a_frame(self):
        for bpm, start in ((90.0, 1.3), (123.0, 0.05), (127.5, 0.611), (150.0, 0.237), (174.0, 0.4)):
            with self.subTest(bpm=bpm):
                found = self.check(bpm=bpm, start=start)
                self.assertAlmostEqual(found.bpm, bpm, delta=0.05)

    def test_loud_off_beat_hats_do_not_move_the_grid(self):
        self.check(bpm=124.0, offbeat=0.5)

    def test_beats_carry_on_through_silence(self):
        mono, true, drop = make_track(bpm=128.0)
        silent = mono.copy()
        silent[int(true[20] * SR):int(true[28] * SR)] = 0.0
        times = np.array(beats.analyze(silent).times)
        self.assertLess(max(np.abs(times - t).min() for t in true[20:28]), 0.010)

    def test_a_wandering_tempo_is_followed(self):
        mono, true, drop = make_track(bpm=123.0, drift=0.015)
        found = beats.analyze(mono)
        errors = np.array([np.abs(np.array(found.times) - t).min() for t in true]) * 1000
        # the quiet ends can only be estimated; where there are drums the tracker must stay on them
        self.assertLess(errors[16:].max(), 20.0, errors.round(1))
        self.assertAlmostEqual(found.times[found.drop], true[drop], delta=0.02)

    def test_stereo_silence_and_round_trip(self):
        mono, _, _ = make_track()
        found = beats.analyze(np.stack([mono, mono]))
        self.assertEqual(beats.Beats.from_dict(json.loads(json.dumps(found.to_dict()))), found)
        quiet = beats.analyze(np.zeros((2, 3 * SR), np.float32))
        self.assertEqual((quiet.drop, len(quiet.times), max(quiet.energy)), (0, 6, 0.0))


@unittest.skipUnless(HAVE and shutil.which("ffmpeg"), "librosa/pedalboard/ffmpeg not installed")
class AudioTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        t = np.arange(4 * SR) / SR
        self.tone = np.tile((0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32), (2, 1))

    def pitch(self, y):
        spectrum = np.abs(np.fft.rfft(y[0]))
        return np.argmax(spectrum) * SR / y.shape[1]

    def test_save_load_and_video_files(self):
        back = audio.load(audio.save_wav(self.tone, self.dir / "sub" / "tone.wav"))
        self.assertEqual((back.shape, back.dtype), (self.tone.shape, np.float32))
        np.testing.assert_allclose(back, self.tone, atol=1e-6)
        video = self.dir / "clip.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=size=64x64:duration=1", "-f", "lavfi",
                        "-i", "sine=sample_rate=48000:duration=1", "-shortest", str(video)], check=True)
        sound = audio.load(video)
        self.assertEqual(sound.shape[0], 2)
        self.assertAlmostEqual(sound.shape[1] / SR, 1.0, delta=0.1)
        self.assertAlmostEqual(rms(sound, 0.2, 0.8), 0.125 / 2 ** 0.5, delta=0.005)   # mono is not turned down 3 dB

    def test_files_without_sound_are_refused_clearly(self):
        silent = self.dir / "silent.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=size=64x64:duration=1", str(silent)],
                       check=True)
        with self.assertRaisesRegex(ValueError, "no audio stream"):
            audio.load(silent)
        (self.dir / "junk.mp3").write_text("not audio")
        with self.assertRaises(ValueError):
            audio.load(self.dir / "junk.mp3")
        with self.assertRaises(FileNotFoundError):
            audio.load(self.dir / "missing.mp3")

    def test_speed_changes_length_and_pitch_together(self):
        fast, slow = audio.change_speed(self.tone, 1.25), audio.change_speed(self.tone, 0.8)
        self.assertAlmostEqual(fast.shape[1] / SR, 3.2, delta=0.001)
        self.assertAlmostEqual(slow.shape[1] / SR, 5.0, delta=0.001)
        self.assertAlmostEqual(self.pitch(fast), 550, delta=1)
        self.assertAlmostEqual(self.pitch(slow), 352, delta=1)

    def test_effects(self):
        for name in ("slowed-reverb", "sped-up", "bass-boost"):
            self.assertIn(name, audio.FX)
            out = audio.apply_fx(self.tone, [name])
            self.assertEqual((out.shape[0], out.dtype), (2, np.float32))
            self.assertLessEqual(float(np.abs(out).max()), 1.0)
        self.assertGreater(audio.apply_fx(self.tone, ["sped-up", "slowed-reverb"]).shape[1], 3.7 * SR)
        low = np.tile(0.2 * np.sin(2 * np.pi * 50 * np.arange(SR) / SR), (2, 1)).astype(np.float32)
        self.assertGreater(rms(audio.apply_fx(low, ["bass-boost"]), 0.2, 0.8) / rms(low, 0.2, 0.8), 2.0)
        with self.assertRaisesRegex(ValueError, "slowed-reverb"):
            audio.apply_fx(self.tone, ["sped-up", "nope"])

    def test_section_is_exact_and_padded(self):
        self.assertEqual(audio.section(self.tone, 1.0, 1.2345).shape, (2, round(1.2345 * SR)))
        tail = audio.section(self.tone, 3.5, 1.0)
        np.testing.assert_array_equal(tail[:, :SR // 2], self.tone[:, -SR // 2:])
        self.assertFalse(tail[:, SR // 2:].any())
        head = audio.section(self.tone, -0.5, 1.0)
        self.assertFalse(head[:, :SR // 2].any())
        np.testing.assert_array_equal(head[:, SR // 2:], self.tone[:, :SR // 2])
        self.assertFalse(audio.section(self.tone, 10.0, 0.5).any())

    def test_shape_muffles_the_build_up_and_lands_the_drop(self):
        t = np.arange(8 * SR) / SR
        bright = np.tile((0.6 * np.sin(2 * np.pi * 4000 * t)).astype(np.float32), (2, 1))
        out = audio.shape(bright, drop=4.0, muffle=True, sfx=False)
        self.assertEqual(out.shape, bright.shape)
        self.assertLess(rms(out, 0.5, 3.9), 0.01 * rms(bright, 0.5, 3.9))
        np.testing.assert_allclose(out[:, 4 * SR:7 * SR], bright[:, 4 * SR:7 * SR], atol=1e-6)
        self.assertEqual(float(np.abs(out[:, 0]).max() + np.abs(out[:, -1]).max()), 0.0)   # faded for the loop

        hits = audio.shape(np.zeros_like(bright), drop=4.0, muffle=False, sfx=True)
        self.assertEqual(rms(hits, 0.0, 1.9), 0.0)                      # the riser is the last two seconds
        self.assertGreater(rms(hits, 3.5, 4.0), 3 * rms(hits, 2.2, 2.7))   # and swells
        self.assertGreater(rms(hits, 4.0, 4.3), 0.05)                   # the impact
        loud = audio.shape(bright * 1.6, drop=4.0, muffle=True, sfx=True)
        self.assertLessEqual(float(np.abs(loud).max()), 0.981)
        for drop in (None, 0.0, 0.01, 8.0, 20.0):
            self.assertEqual(audio.shape(bright, drop=drop, muffle=True, sfx=True).shape, bright.shape)

    def test_master_hits_the_target_and_keeps_the_build_up_quieter(self):
        mono, true, drop = make_track()
        y = np.stack([mono, mono])
        out = audio.master(y, -14.0)
        self.assertEqual((out.shape, out.dtype), (y.shape, np.float32))
        self.assertAlmostEqual(audio._loudness(out), -14.0, delta=0.5)
        self.assertLessEqual(float(audio._true_peak(out).max()), 10 ** (-1.4 / 20))
        build, after = (true[16], true[drop]), (true[drop], true[drop + 16])
        before_ratio = rms(y, *build) / rms(y, *after)
        self.assertAlmostEqual(rms(out, *build) / rms(out, *after), before_ratio, delta=0.15 * before_ratio)
        silence = np.zeros((2, SR), np.float32)
        np.testing.assert_array_equal(audio.master(silence), silence)


if __name__ == "__main__":
    unittest.main()

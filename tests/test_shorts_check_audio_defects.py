"""Audible faults in a soundtrack. Offline: sounds are computed here or come from ffmpeg lavfi, no downloads."""
from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    import numpy as np
    HAVE = shutil.which("ffmpeg") is not None
except ImportError:
    HAVE = False

from shorts.media import Media
from shorts.report import run_checks

if HAVE:
    from tests.shorts_media import ffmpeg

RATE = 48000


def times(seconds: float):
    return np.arange(int(round(seconds * RATE))) / RATE


def fade(y, seconds: float = 0.02):
    n = int(seconds * RATE)
    ramp = np.linspace(0.0, 1.0, n)
    ramp = ramp.reshape((n,) + (1,) * (y.ndim - 1))
    y = y.copy()
    y[:n] *= ramp
    y[-n:] *= ramp[::-1]
    return y


def tone(seconds: float = 4.0, frequency: float = 440.0, level: float = 0.25):
    return fade(level * np.sin(2 * np.pi * frequency * times(seconds)))


def noise(seconds: float, rms: float, seed: int = 1):
    return np.random.default_rng(seed).standard_normal(int(round(seconds * RATE))) * rms


def bursts(seconds: float = 4.0):
    """Changing notes with a quiet gap after each, like speech: something to hear a floor between."""
    notes = [330, 440, 550, 392, 494, 587, 349, 466]
    parts = []
    for i in range(int(seconds / 0.5)):
        parts += [tone(0.35, notes[i % len(notes)]), np.zeros(int(0.15 * RATE))]
    return np.concatenate(parts)


def stereo(left, right):
    return np.stack([left, right], axis=1)


@unittest.skipUnless(HAVE, "needs ffmpeg and numpy")
class AudioDefects(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.made = 0

    def wav(self, y) -> Path:
        self.made += 1
        path = self.folder / f"{self.made}.wav"
        y = y[:, None] if y.ndim == 1 else y
        with wave.open(str(path), "wb") as handle:
            handle.setnchannels(y.shape[1])
            handle.setsampwidth(2)
            handle.setframerate(RATE)
            handle.writeframes(np.clip(np.round(y * 32768), -32768, 32767).astype("<i2").tobytes())
        return path

    def aac(self, y) -> Path:
        source = self.wav(y)
        out = source.with_suffix(".m4a")
        ffmpeg("-i", str(source), "-c:a", "aac", "-b:a", "192k", str(out))
        return out

    def video(self, sound: Path | None, seconds: float = 4.0, delay: float = 0.0) -> Path:
        self.made += 1
        path = self.folder / f"{self.made}.mp4"
        args = ["-f", "lavfi", "-i", f"testsrc2=size=180x320:rate=30:duration={seconds}"]
        if sound:
            args += ["-itsoffset", str(delay), "-i", str(sound), "-c:a", "aac"]
        ffmpeg(*args, "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(path))
        return path

    def run_check(self, ident: str, path: Path):
        report = run_checks(Media(path), only=[ident])
        return report.results[ident]

    def assert_status(self, ident: str, y, status: str):
        result = self.run_check(ident, self.wav(y) if not isinstance(y, Path) else y)
        self.assertEqual(result.status, status, f"{ident}: {result}")
        return result

    # -------------------------------------------------------------- the whole family
    def test_clean_sound_is_not_complained_about(self):
        for path in (self.wav(bursts()), self.aac(stereo(bursts(), bursts()))):
            report = run_checks(Media(path), only=["audio"], skip=["audio.loudness", "audio.true_peak"])
            self.assertEqual(report.ids("fail", "warn", "error"), [], report.to_markdown())
            for ident in ("audio.clipping", "audio.dc_offset", "audio.dead_air", "audio.late_start", "audio.clicks",
                          "audio.channel_balance", "audio.mono_compatible", "audio.hum", "audio.noise_floor"):
                self.assertEqual(report.results[ident].status, "pass", report.to_markdown())

    def test_a_silent_track_is_dead_air_and_nothing_else_is_passed(self):
        report = run_checks(Media(self.wav(np.zeros(4 * RATE))), only=["audio"])
        for ident in ("audio.dead_air", "audio.late_start"):
            self.assertEqual(report.results[ident].status, "fail", report.to_markdown())
        for ident in ("audio.clipping", "audio.dc_offset", "audio.clicks", "audio.channel_balance",
                      "audio.mono_compatible", "audio.hum", "audio.noise_floor"):
            self.assertEqual(report.results[ident].status, "skip", report.to_markdown())

    def test_a_video_without_an_audio_stream_is_reported(self):
        report = run_checks(Media(self.video(None, seconds=1)), only=["audio", "delivery.audio_track"])
        self.assertEqual(report.ids("fail", "error"), ["delivery.audio_track"], report.to_markdown())
        self.assertEqual(report.results["audio.dead_air"].status, "skip")
        with_sound = self.video(self.wav(tone(1.0)), seconds=1)
        self.assertEqual(self.run_check("delivery.audio_track", with_sound).status, "pass")

    # -------------------------------------------------------------- clipping and offset
    def test_clipping(self):
        driven = fade(np.clip(2.0 * np.sin(2 * np.pi * 440 * times(3)), -1, 1))
        self.assert_status("audio.clipping", driven, "fail")
        dense = fade(np.clip(noise(3, 0.6), -1, 1))     # a lossy codec keeps overs in dense sound, not in a tone
        self.assert_status("audio.clipping", self.aac(dense), "fail")
        result = self.assert_status("audio.clipping", driven * 0.5, "warn")        # clipped, then turned down
        self.assertIn("flat tops", result.message)
        self.assert_status("audio.clipping", tone(3, 40, 0.9), "pass")           # slow waves are not flat
        self.assert_status("audio.clipping", tone(3, 440, 0.95), "pass")

    def test_dc_offset(self):
        self.assert_status("audio.dc_offset", tone() + fade(np.full(4 * RATE, 0.1)), "fail")
        self.assert_status("audio.dc_offset", tone() + fade(np.full(4 * RATE, 0.02)), "warn")
        self.assert_status("audio.dc_offset", tone(), "pass")

    # -------------------------------------------------------------- dead air
    def test_dead_air_in_the_middle(self):
        gap = lambda seconds: np.concatenate([tone(1.5), np.zeros(int(seconds * RATE)), tone(1.5)])
        result = self.assert_status("audio.dead_air", gap(1.5), "fail")
        self.assertIn("1.5-3.0s", result.message)
        self.assert_status("audio.dead_air", gap(0.8), "pass")
        self.assert_status("audio.late_start", gap(1.5), "pass")

    def test_late_start(self):
        late = np.concatenate([np.zeros(int(0.8 * RATE)), tone(2)])
        result = self.assert_status("audio.late_start", late, "fail")
        self.assertAlmostEqual(result.measured, 0.8, delta=0.05)
        self.assert_status("audio.dead_air", late, "pass")
        self.assert_status("audio.late_start", np.concatenate([np.zeros(int(0.3 * RATE)), tone(2)]), "pass")

    def test_sound_that_ends_before_the_picture_is_dead_air(self):
        short = self.video(self.wav(tone(2)), seconds=4)
        self.assert_status("audio.dead_air", short, "fail")
        self.assert_status("audio.dead_air", self.video(self.wav(tone(4)), seconds=4), "pass")

    def test_an_audio_stream_that_starts_after_the_picture_is_a_late_start(self):
        delayed = self.video(self.wav(tone(3)), seconds=4, delay=1.0)
        result = self.assert_status("audio.late_start", delayed, "fail")
        self.assertAlmostEqual(result.measured, 1.0, delta=0.1)

    def test_a_hole_in_the_sound_of_a_joined_file_stays_where_it_is(self):
        part = self.video(self.wav(tone(2)), seconds=4)
        listing = self.folder / "parts.txt"
        listing.write_text(f"file '{part.name}'\nfile '{part.name}'\n", encoding="utf-8")
        joined = self.folder / "joined.mp4"
        ffmpeg("-f", "concat", "-i", str(listing), "-c", "copy", str(joined))
        message = self.run_check("audio.dead_air", joined).message
        self.assertRegex(message, r"at (1\.9|2\.0)-(3\.9|4\.0)s, (5\.9|6\.0)-8\.0s")

    def test_a_platform_may_override_the_guesses(self):
        media = Media(self.wav(bursts() + 0.02 * np.sin(2 * np.pi * 50 * times(4))))
        media.spec.values["audio.hum"] = {"min_level_db": -20.0}
        self.assertEqual(run_checks(media, only=["audio.hum"]).results["audio.hum"].status, "pass")

    # -------------------------------------------------------------- clicks
    def test_clicks_at_the_ends(self):
        wave_ = 0.4 * np.cos(2 * np.pi * 440 * times(2) + 0.3)                    # cut mid-swing at both ends
        for path in (self.wav(wave_[:-13]), self.aac(wave_[:-13])):
            result = self.assert_status("audio.clicks", path, "warn")
            self.assertIn("start and the end", result.message)
        self.assert_status("audio.clicks", fade(wave_), "pass")
        self.assert_status("audio.clicks", self.aac(fade(wave_)), "pass")
        only_end = wave_.copy()
        only_end[:960] *= np.linspace(0, 1, 960)
        self.assertEqual(self.run_check("audio.clicks", self.wav(only_end[:-13])).message, "a click at the end")

    def test_a_wave_cut_where_it_crosses_zero_does_not_click(self):
        self.assert_status("audio.clicks", 0.3 * np.sin(2 * np.pi * 440 * times(2)), "pass")

    # -------------------------------------------------------------- channels and phase
    def test_channel_balance(self):
        sound = bursts()
        result = self.assert_status("audio.channel_balance", stereo(sound, sound * 0.01), "fail")
        self.assertIn("right channel", result.message)
        self.assert_status("audio.channel_balance", stereo(sound * 0.3, sound), "warn")
        self.assert_status("audio.channel_balance", stereo(sound, sound * 0.8), "pass")
        dropped = sound.copy()
        dropped[RATE:3 * RATE] = 0
        result = self.assert_status("audio.channel_balance", stereo(sound, dropped), "warn")
        self.assertIn("one side only", result.message)
        self.assertIn("one channel", self.assert_status("audio.channel_balance", sound, "pass").message)

    def test_mono_compatibility(self):
        sound = bursts()
        self.assert_status("audio.mono_compatible", stereo(sound, -sound), "fail")
        self.assert_status("audio.mono_compatible", stereo(noise(3, 0.1, 1), noise(3, 0.1, 2)), "pass")
        partly = noise(3, 0.1, 1) * -0.5 + noise(3, 0.03, 2)                      # about 9 dB lost
        self.assert_status("audio.mono_compatible", stereo(noise(3, 0.1, 1), partly), "warn")
        flipped = sound.copy()
        flipped[RATE:int(2.5 * RATE)] *= -1
        result = self.assert_status("audio.mono_compatible", stereo(sound, flipped), "warn")
        self.assertIn("disappears", result.message)

    # -------------------------------------------------------------- hum and noise
    def test_mains_hum(self):
        for frequency in (50, 60, 100, 120):
            hummed = bursts() + 0.02 * np.sin(2 * np.pi * frequency * times(4))
            result = self.assert_status("audio.hum", hummed, "warn")
            self.assertIn(f"{frequency} Hz", result.message)
        self.assert_status("audio.hum", bursts(), "pass")
        self.assert_status("audio.hum", self.aac(bursts() + 0.02 * np.sin(2 * np.pi * 50 * times(4))), "warn")
        self.assert_status("audio.hum", tone(2), "skip")

    def test_a_bass_line_is_not_hum(self):
        line = np.concatenate([tone(0.5, f, 0.3) for f in (50, 65, 73, 60, 49, 98, 55, 82)])
        self.assert_status("audio.hum", line, "pass")
        self.assert_status("audio.hum", tone(4, 98, 0.2), "pass")                  # a held G, not 100 Hz

    def test_noise_floor(self):
        clean = bursts()
        result = self.assert_status("audio.noise_floor", clean + noise(4, 0.015), "warn")
        self.assertAlmostEqual(result.measured, -36.5, delta=2)
        self.assert_status("audio.noise_floor", self.aac(clean + noise(4, 0.015)), "warn")
        self.assert_status("audio.noise_floor", clean + noise(4, 0.001), "pass")
        self.assert_status("audio.noise_floor", tone(), "skip")                    # never quiet: not a pass


if __name__ == "__main__":
    unittest.main()

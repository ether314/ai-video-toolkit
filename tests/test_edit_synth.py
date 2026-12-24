"""Tests for editkit.synth: the composed tracks, the beats they claim, and the sound, measured. No network.
python -m unittest discover -s tests -v"""
from __future__ import annotations

import shutil
import sys
import time
import unittest
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    import librosa  # noqa: F401
    import numpy as np
    import pedalboard  # noqa: F401
    import soundfile  # noqa: F401
    from scipy.signal import butter, sosfilt, sosfiltfilt
    HAVE = True
except ImportError:          # the editor's packages are optional (requirements-edit.txt)
    HAVE = False

if HAVE:
    from editkit import audio, beats, synth
    SR = audio.SR

NAMES = ("phonk", "trap", "synthwave", "cinematic", "christmas")
NOT_PITCHED = {"kick", "clap", "snare", "hat", "openhat", "crash", "riser", "impact", "swell", "boom", "tick", "sleigh"}


@lru_cache(maxsize=None)
def track(kind: str, seed: int = 0):
    return synth.compose(kind, seed=seed)


def db(y: np.ndarray) -> float:
    return float(10 * np.log10(np.mean(np.square(y, dtype=np.float64)) + 1e-20))


def low(y: np.ndarray) -> np.ndarray:
    return sosfiltfilt(butter(4, 150, "lowpass", fs=SR, output="sos"), y.mean(axis=0))


def band(y: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return sosfiltfilt(butter(4, [lo, hi], "bandpass", fs=SR, output="sos"), y.mean(axis=0))


def strongest_hz(y: np.ndarray) -> float:
    y = np.atleast_2d(y).mean(axis=0)
    size = 1 << 18
    spectrum = np.abs(np.fft.rfft(y * np.hanning(y.size), size))
    k = int(spectrum[10:].argmax()) + 10
    a, b, c = np.log(spectrum[k - 1:k + 2] + 1e-20)
    return (k + 0.5 * (a - c) / (a - 2 * b + c)) * SR / size


def worst_spur_db(y: np.ndarray, f0: float) -> float:
    """The loudest component that is not a harmonic of f0, relative to the loudest one."""
    power = np.abs(np.fft.rfft(y * np.blackman(y.size))) ** 2
    hz = np.fft.rfftfreq(y.size, 1 / SR)
    harmonic = np.abs(hz - f0 * np.maximum(np.round(hz / f0), 1)) < 6
    return float(10 * np.log10(power[~harmonic].max() / power.max()))


@unittest.skipUnless(HAVE, "librosa/pedalboard not installed")
class ComposeTest(unittest.TestCase):
    def check_beats(self, y: np.ndarray, found, seconds: float):
        self.assertEqual((y.dtype, y.shape), (np.float32, (2, round(seconds * SR))))
        self.assertAlmostEqual(found.duration, seconds, delta=1 / SR)
        np.testing.assert_allclose(found.times, np.arange(len(found.times)) * 60 / found.bpm, atol=1e-9)
        self.assertLess(found.times[-1], found.duration)
        self.assertGreater(found.times[-1] + 60 / found.bpm, found.duration - 0.03, "every beat is listed")
        self.assertEqual(len(found.energy), len(found.times))
        self.assertTrue(all(0.0 <= e <= 1.0 for e in found.energy))
        self.assertEqual(found.drop % 4, 0, "the drop starts a bar")
        self.assertTrue(0 < found.drop < len(found.times) - 3)

    def check_analysis(self, y: np.ndarray, found, tolerance: float = 0.010):
        heard = beats.analyze(y)
        self.assertAlmostEqual(heard.bpm, found.bpm, delta=0.1)
        self.assertAlmostEqual(heard.times[heard.drop], found.times[found.drop], delta=tolerance)
        errors = [np.abs(np.array(heard.times) - t).min() for t in found.times]
        self.assertLess(max(errors), tolerance)

    def test_the_styles_are_listed(self):
        self.assertLessEqual(set(NAMES), set(synth.STYLES))
        self.assertTrue(all(synth.STYLES.values()))

    def test_audio_and_beats_are_well_formed(self):
        for kind in synth.STYLES:
            with self.subTest(kind=kind):
                y, found = track(kind)
                self.check_beats(y, found, 30.0)
                self.assertTrue(np.isfinite(y).all())
                self.assertLessEqual(float(np.abs(y).max()), 0.75, "headroom for mastering")
                self.assertGreater(float(np.abs(y).max()), 0.5)
                self.assertLess(float(np.abs(y.mean(axis=1)).max()), 1e-3, "no DC offset")
                self.assertEqual(float(np.abs(y[:, [0, -1]]).max()), 0.0, "faded at both ends")
                self.assertTrue(0.24 <= found.times[found.drop] / found.duration <= 0.34)
                self.assertEqual(beats.Beats.from_dict(found.to_dict()), found)

    def test_the_build_is_quieter_and_the_drop_brings_the_bass(self):
        for kind in synth.STYLES:
            with self.subTest(kind=kind):
                y, found = track(kind)
                at, span = round(found.times[found.drop] * SR), round(8 * 60 / found.bpm * SR)
                self.assertGreater(db(y[:, at:at + span]) - db(y[:, at - span:at]), 5.0)
                bass = low(y)
                self.assertGreater(db(bass[at:at + span]) - db(bass[at - span:at]), 8.0)
                self.assertGreater(db(y[:, :at]), db(y[:, at:]) - 14.0, "but the build can still be heard")

    def test_the_analyzer_hears_the_stated_beats_and_drop(self):
        # the later ones are seeds that once read as another tempo, half a beat late, or with the drop a beat late
        for kind, seed in [(kind, 0) for kind in NAMES] + [("phonk", 4), ("trap", 1), ("synthwave", 10),
                                                           ("cinematic", 37), ("phonk", 8), ("phonk", 17),
                                                           ("christmas", 1)]:
            with self.subTest(kind=kind, seed=seed):
                self.check_analysis(*track(kind, seed))

    def test_tempo_and_length_can_be_chosen(self):
        y, found = synth.compose("phonk", bpm=128, seconds=20.5, seed=-7)
        self.assertEqual(found.bpm, 128.0)
        self.check_beats(y, found, 20.5)
        self.check_analysis(y, found)
        for kind, bpm, seconds in (("trap", 60, 8.0), ("synthwave", 200, 2.5), ("cinematic", None, 4.8),
                                   ("phonk", None, 61.3)):
            with self.subTest(kind=kind, seconds=seconds):
                y, found = synth.compose(kind, bpm=bpm, seconds=seconds)
                self.check_beats(y, found, seconds)

    def test_bad_arguments_are_refused_clearly(self):
        with self.assertRaisesRegex(ValueError, "cinematic"):
            synth.compose("polka")
        for kwargs in ({"bpm": 20}, {"bpm": 500}, {"bpm": float("nan")}, {"seconds": 1.0}, {"seconds": 1000.0},
                       {"seconds": float("nan")}):
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                synth.compose("phonk", **kwargs)

    def test_same_arguments_same_audio_and_another_seed_another_tune(self):
        for kind in synth.STYLES:
            with self.subTest(kind=kind):
                first, again = (synth.compose(kind, seconds=10, seed=3)[0] for _ in range(2))
                np.testing.assert_array_equal(first, again)
                other = synth.compose(kind, seconds=10, seed=4)[0]
                self.assertGreater(float(np.abs(first - other).max()), 0.2)
                scores = [synth._arrange(kind, None, 30.0, seed) for seed in range(12)]
                # christmas plays a tune everyone knows; what the seed writes there is the figure round it
                riff = {"phonk": "cowbell", "trap": "bell", "synthwave": "lead", "cinematic": "horn",
                        "christmas": "arp"}[kind]
                # the tune with the key taken out of it, so that transposing alone does not count
                tunes = {tuple((n.beat, n.midi - s.parts[riff][0].midi) for n in s.parts[riff]) for s in scores}
                self.assertEqual(len(tunes), 12)
                drums = "taiko" if kind == "cinematic" else "kick"
                self.assertGreaterEqual(len({tuple(n.beat for n in s.parts[drums]) for s in scores}), 3)
                self.assertGreaterEqual(len({s.root for s in scores}), 5)

    def test_a_track_takes_seconds_not_minutes(self):
        start = time.perf_counter()
        synth.compose("cinematic", seed=1)                             # the style with the most notes to play
        self.assertLess(time.perf_counter() - start, 20.0)             # about 4 s on four cores; CI can be slow

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not installed")
    def test_mastering_reaches_the_target_loudness(self):
        for kind in synth.STYLES:
            with self.subTest(kind=kind):
                out = audio.master(track(kind)[0])
                self.assertAlmostEqual(audio._loudness(out), -14.0, delta=0.5)
                self.assertLessEqual(float(np.abs(out).max()), 10 ** (audio.TRUE_PEAK_DB / 20))
                flat = np.abs(out) >= 0.999 * np.abs(out).max()
                self.assertLess(int(flat.sum()), 20, "no flat tops from hard clipping")


@unittest.skipUnless(HAVE, "librosa/pedalboard not installed")
class SoundTest(unittest.TestCase):
    def test_every_pitched_note_is_in_the_key(self):
        for kind in synth.STYLES:
            for seed in range(100):
                score = synth._arrange(kind, None, 30.0, seed)
                key = {(score.root + step) % 12 for step in synth._SCALES[score.scale]}
                wrong = [(part, n.beat, n.midi) for part, notes in score.parts.items() if part not in NOT_PITCHED
                         for n in notes if n.midi % 12 not in key]
                self.assertEqual(wrong, [], f"{kind} seed {seed}: {score.scale} on {score.root}")

    def test_instruments_play_the_note_they_are_given(self):
        rng = np.random.default_rng(0)
        voices = {
            "cowbell": (lambda f: synth._cowbell(f, 0.3), (62, 71, 80, 89)),
            "bell": (lambda f: synth._bell(f, 0.3), (66, 76, 85, 91)),
            "glockenspiel": (lambda f: synth._glock(f, 0.3), (72, 84, 91, 96)),
            "warm bass": (lambda f: synth._warm_bass(f, 0.5), (28, 33, 39)),
            "pluck": (lambda f: synth._pluck(f, 0.3, bright=5000, dark=900, decay=0.12), (38, 50, 69, 86)),
            "lead": (lambda f: synth._lead(f, 0.6), (57, 69, 81)),
            "saws": (lambda f: synth._saws(rng, f, 1.0, cutoff=2600, attack=0.1, release=0.2), (50, 62, 74)),
            "braam": (lambda f: synth._braam(rng, f, 2.0), (36, 41, 47)),
            "808": (lambda f: synth._bass808([synth._Note(0, round(69 + 12 * np.log2(f / 440)), 4)], 0.5, 2 * SR,
                                             drive=3.0, decay=0.9)[SR // 5:], (28, 33, 39)),
        }
        for name, (voice, notes) in voices.items():
            for midi in notes:
                with self.subTest(voice=name, midi=midi):
                    want = synth._hz(midi)
                    cents = 1200 * np.log2(strongest_hz(voice(want)) / want)
                    if name == "braam":                     # it doubles the note an octave up, which can be louder
                        cents = (cents + 600) % 1200 - 600
                    self.assertLess(abs(cents), 25.0)       # the detuned voices wander by some of this on purpose

    def test_oscillators_and_distortion_do_not_alias(self):
        for wave in ("saw", "square"):
            for f0 in (3520.0, 7040.0):
                with self.subTest(wave=wave, f0=f0):
                    self.assertLess(worst_spur_db(synth._osc(wave, f0, SR), f0), -60.0)
        tone = np.sin(2 * np.pi * 5000 * np.arange(SR) / SR)
        self.assertLess(worst_spur_db(synth._saturate(tone, 3.0)[200:-200], 5000.0), -45.0)   # -22 without care

    def test_every_hit_starts_and_ends_at_zero(self):
        rng = np.random.default_rng(0)
        hits = (synth._kick(rng), synth._clap(rng), synth._snare(rng), synth._hat(rng), synth._tom(rng, 45),
                synth._taiko(rng, 40), synth._boom(rng, 50.0), synth._crash(rng, 1.0), synth._riser(rng, 1.0),
                synth._swell(rng, 1.0), synth._cowbell(600.0, 0.2), synth._bell(600.0, 0.2), synth._lead(300.0, 0.2),
                synth._braam(rng, 80.0, 1.0), synth._phonk_kick(rng), synth._phonk_clap(rng), synth._sleigh(rng),
                synth._glock(900.0, 0.2), synth._warm_bass(60.0, 0.3))
        for number, sound in enumerate(hits):
            with self.subTest(number=number):
                self.assertEqual(float(np.abs(np.atleast_2d(sound)[:, [0, -1]]).max()), 0.0)

    def test_the_808_has_no_clicks_through_notes_glides_ducking_and_the_gap(self):
        # The 808 is filtered at 3 kHz, so anything sharp up at 9 kHz would be a step in the waveform.
        high = butter(8, 9000, "highpass", fs=SR, output="sos")
        for kind in ("phonk", "trap"):
            with self.subTest(kind=kind):
                bass = synth._stems(synth._arrange(kind, None, 30.0, 0))["bass"]
                floor = 10 ** (-45 / 20) * np.abs(bass).max()
                self.assertLess(float(np.abs(sosfilt(high, bass)).max()), floor)
                stepped = bass.copy()
                stepped[:, int(15.2 * SR):] *= 0.5          # the measure does catch an abrupt change of level
                self.assertGreater(float(np.abs(sosfilt(high, stepped)).max()), floor)

    def test_kick_and_808_take_turns(self):
        for kind in ("phonk", "trap"):
            with self.subTest(kind=kind):
                score = synth._arrange(kind, None, 30.0, 0)
                stems = synth._stems(score)
                kick, bass = low(stems["kick"]), low(stems["bass"])
                hits = [round(n.beat * score.spb * SR) for n in score.parts["kick"]]

                def energy(y, start, end):
                    return sum(float(np.sum(y[a + int(start * SR):a + int(end * SR)] ** 2)) for a in hits)

                self.assertGreater(energy(kick, 0.0, 0.05), 30 * energy(bass, 0.0, 0.05), "the kick has the attack")
                self.assertGreater(energy(bass, 0.16, 0.25), energy(kick, 0.16, 0.25), "then the 808 has the floor")
                for start, end in ((0.0, 0.08), (0.08, 0.16), (0.16, 0.25)):     # and they never cancel
                    together = energy(kick + bass, start, end)
                    self.assertGreater(together, 0.8 * (energy(kick, start, end) + energy(bass, start, end)))

    def test_christmas_plays_jingle_bells_and_lands_on_it_at_the_drop(self):
        # "jingle bells, jingle bells, jingle all the way", in semitones from its first note
        chorus = [0, 0, 0, 0, 0, 0, 0, 3, -4, -2, 0]
        for seed, seconds, bpm in ((1, 30.0, None), (5, 30.0, None), (1, 60.0, 128), (2, 15.0, None)):
            with self.subTest(seed=seed, seconds=seconds):
                score = synth._arrange("christmas", bpm, seconds, seed)
                tune = [n for n in score.parts["melody"] if n.beat >= 4 * score.drop_bar]
                self.assertEqual(tune[0].beat, 4 * score.drop_bar)
                self.assertEqual([n.midi - tune[0].midi for n in tune[:11]], chorus)
                self.assertEqual((tune[0].midi - 4) % 12, score.root, "it starts on the third of a major key")

    def test_phonk_drums_hit_out_of_the_mix(self):
        for seed in (0, 4, 11):
            with self.subTest(seed=seed):
                score = synth._arrange("phonk", None, 30.0, seed)
                drop = 4 * score.drop_bar
                for part in ("kick", "clap"):
                    self.assertIn(drop, [n.beat for n in score.parts[part]], f"the drop opens with a {part}")

                def hits(part):
                    return [round(n.beat * score.spb * SR) for n in score.parts[part] if drop < n.beat < score.total_beats - 1]

                def rise(y, a, after, before):
                    return db(y[a + int(after[0] * SR):a + int(after[1] * SR)]) \
                        - db(y[a + int(before[0] * SR):a + int(before[1] * SR)])

                # The 808 gets out of the way first, so each kick jumps up out of the low end.
                low_end = band(track("phonk", seed)[0], 35, 150)
                jumps = [rise(low_end, a, (0.01, 0.06), (-0.025, -0.005)) for a in hits("kick")]
                self.assertGreater(float(np.median(jumps)), 18.0)          # about 5 dB when the drums were weak

                # And the backbeat stands well over everything else in its own range, the riff included.
                stems = synth._stems(score)
                clap = band(stems["clap"], 1500, 6000)
                rest = band(sum(bus for name, bus in stems.items() if name != "clap"), 1500, 6000)
                over = [db(clap[a:a + int(0.08 * SR)]) - db(rest[a:a + int(0.08 * SR)]) for a in hits("clap")]
                self.assertGreater(float(np.median(over)), 12.0)           # about 5 dB when the drums were weak


if __name__ == "__main__":
    unittest.main()

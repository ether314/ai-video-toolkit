"""The speech checks, with stand-ins for the two models and generated tones for the voice: no model is downloaded and
no real voice is used. The "voice" is a 1000 Hz tone in bursts like syllables (0.18 s on, 0.07 s off), which the
stand-in for Silero takes for speech; the bed under it is a 200 Hz tone, which it does not."""
from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    import numpy as np
    HAVE = shutil.which("ffmpeg") is not None
except ImportError:
    HAVE = False

from shorts import models
from shorts.checks import registry
from shorts.cli import main
from shorts.media import Media
from shorts.report import run_checks
from shorts.speech import levels

if HAVE:
    from tests.shorts_media import ffmpeg

START, PAUSES = "hook.speech_start", "pacing.speech_pauses"
OVER, QUALITY, CUT = "audio.voice_over_music", "audio.speech_quality", "audio.speech_cut"
IDS = [START, PAUSES, OVER, QUALITY, CUT]
RATE = 48000


def tone(times, hertz: float, level: float):
    return level * np.sin(2 * np.pi * hertz * times)


def draw(path: Path, *, voice=(), effects=(), bed: float = 0.0, duck: float | None = None, seconds: float = 4.0) -> Path:
    """`voice` is (from, to) stretches; `bed` the level of the music, `duck` its level while the voice speaks.
    `effects` is stretches of a loud 3000 Hz tone, which is not speech."""
    times = np.arange(round(seconds * RATE)) / RATE
    under = np.full(len(times), bed)
    sound = np.zeros(len(times))
    for begin, end in voice:
        if duck is not None:
            under[(times >= begin - 0.1) & (times < end + 0.25)] = duck
        on = (times >= begin) & (times < end) & (np.mod(times - begin, 0.25) < 0.18)
        sound[on] = tone(times[on], 1000, 0.3)
    for begin, end in effects:
        on = (times >= begin) & (times < end)
        sound[on] = tone(times[on], 3000, 0.3)
    sound += under * np.sin(2 * np.pi * 200 * times)
    with wave.open(str(path.with_suffix(".wav")), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(RATE)
        out.writeframes((sound * 32767).astype("<i2").tobytes())
    ffmpeg("-f", "lavfi", "-i", "color=c=gray:size=270x480:rate=10", "-i", str(path.with_suffix(".wav")),
           "-t", str(seconds), "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac",
           "-b:a", "192k", str(path))
    return path


class Models:
    """Stands in for onnxruntime. The "Silero" session hears speech where there is a 1000 Hz tone; the "DNSMOS" one
    answers `raw` for every window. Both keep what they were fed."""

    def __init__(self):
        self.raw = (4.0, 4.0, 4.0)
        self.heard, self.scored = [], []

    def InferenceSession(self, path, providers=None):
        return Silero(self) if "silero" in path else Dnsmos(self)


class Silero:
    def __init__(self, models_):
        self.models = models_

    def run(self, names, feed):
        data, state = feed["input"], feed["state"]
        self.models.heard.append((data.copy(), state.copy(), feed["sr"]))
        window = data[0, 64:]
        level = 2 * abs(np.dot(window, np.exp(-2j * np.pi * 1000 * np.arange(512) / 16000))) / 512
        return np.array([[1.0 if level > 0.05 else 0.0]], np.float32), state + 1


class Dnsmos:
    def __init__(self, models_):
        self.models = models_

    def get_inputs(self):
        return [SimpleNamespace(name="input_1")]

    def run(self, names, feed):
        self.models.scored.append(feed["input_1"])
        return [np.array([self.models.raw], np.float32)]


@unittest.skipUnless(HAVE, "needs numpy and ffmpeg")
class SpeechTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = Path(folder.name)
        self.models = Models()
        self.patch(mock.patch.dict(sys.modules, {"onnxruntime": self.models}))
        self.patch(mock.patch.dict(os.environ, {"SHORTS_VAD": ""}))
        self.fetch = self.patch(mock.patch.object(models, "fetch", side_effect=lambda name: Path(f"/none/{name}.onnx")))

    def patch(self, patcher):
        value = patcher.start()
        self.addCleanup(patcher.stop)
        return value

    def check(self, *, meta: dict | None = None, **options):
        video = draw(self.tmp / "v.mp4", **options)
        return run_checks(Media(video, meta=meta or {}), only=IDS).results

    def statuses(self, results) -> dict:
        return {ident: result.status for ident, result in results.items()}

    def assert_all_skipped(self, results, why: str):
        self.assertEqual(self.statuses(results), dict.fromkeys(IDS, "skip"))
        for result in results.values():
            self.assertIn(why, result.message)

    def test_the_checks_are_listed(self):
        for ident in IDS:
            self.assertEqual(registry.all()[ident].category, ident.split(".")[0])

    def test_clear_speech_that_starts_at_once_passes(self):
        results = self.check(voice=[(0.3, 3.5)], bed=0.02)
        self.assertEqual(self.statuses(results), dict.fromkeys(IDS, "pass"), results)
        self.assertLess(results[START].measured, 0.5)
        self.assertGreater(results[OVER].measured, 18)

    def test_the_model_is_fed_windows_with_context_and_state(self):
        self.check(voice=[(0.3, 3.5)])
        (first, state0, rate), (second, state1, _) = self.models.heard[:2]
        self.assertEqual(first.shape, (1, 576))
        self.assertEqual((state0.shape, float(state0.max()), float(state1.min())), ((2, 1, 128), 0.0, 1.0))
        self.assertEqual((int(rate), rate.dtype), (16000, np.int64))
        later = self.models.heard[40][0], self.models.heard[41][0]
        np.testing.assert_array_equal(later[1][0, :64], later[0][0, -64:])

    def test_late_speech_warns(self):
        result = self.check(voice=[(2.0, 3.5)])[START]
        self.assertEqual(result.status, "warn")
        self.assertAlmostEqual(result.measured, 2.0, delta=0.1)

    def test_a_long_pause_warns_and_a_short_one_does_not(self):
        long = self.check(voice=[(0.3, 1.3), (4.3, 5.3)], seconds=6.0)[PAUSES]
        self.assertEqual(long.status, "warn", long)
        self.assertAlmostEqual(long.measured, 3.0, delta=0.2)
        short = self.check(voice=[(0.3, 1.3), (2.0, 3.0)])[PAUSES]
        self.assertEqual(short.status, "pass", short)
        self.assertAlmostEqual(short.measured, 0.7, delta=0.2)

    def test_music_close_under_the_voice_warns_and_as_loud_as_it_fails(self):
        close = self.check(voice=[(0.3, 3.5)], bed=0.12)[OVER]
        self.assertEqual(close.status, "warn", close)
        self.assertAlmostEqual(close.measured, 8, delta=1.5)
        loud = self.check(voice=[(0.3, 3.5)], bed=0.25)[OVER]
        self.assertEqual(loud.status, "fail", loud)

    def test_music_turned_down_under_the_voice_is_read_under_the_voice(self):
        result = self.check(voice=[(1.5, 3.0)], bed=0.25, duck=0.02, seconds=5.0)[OVER]
        self.assertEqual(result.status, "pass", result)

    def test_the_loudness_weighting_has_no_seam_between_chunks(self):
        media = Media(draw(self.tmp / "v.mp4", bed=0.2, seconds=12.0))
        power = levels.power(media)[RATE:-RATE]
        means = power[:len(power) // 2400 * 2400].reshape(-1, 2400).mean(axis=1)      # ten periods of the tone
        self.assertLess(means.max() / means.min(), 1.02)

    def test_words_cut_at_the_ends_of_the_file_warn(self):
        for voice, where in (([(0.0, 2.0)], "at the start of"), ([(1.1, 4.0)], "at the end of"),
                             ([(0.0, 1.0), (3.1, 4.0)], "at the start and the end of")):
            result = self.check(voice=voice)[CUT]
            self.assertEqual(result.status, "warn", result)
            self.assertIn(where, result.message)

    def test_speech_near_the_ends_over_music_is_not_a_cut_word(self):
        result = self.check(voice=[(0.15, 3.85)], bed=0.02)[CUT]
        self.assertEqual((result.status, result.measured), ("pass", 0))

    def test_an_effect_at_an_end_next_to_whole_speech_is_not_a_cut_word(self):
        result = self.check(voice=[(0.2, 3.8)], effects=[(0.0, 0.04), (3.96, 4.0)])[CUT]
        self.assertEqual((result.status, result.measured), ("pass", 0), result)

    def test_quality_is_the_fitted_dnsmos_signal_score(self):
        good = self.check(voice=[(0.3, 3.5)])[QUALITY]
        self.assertEqual((good.status, good.measured), ("pass", 3.55), good)
        self.assertIn("background 3.93, overall 3.43", good.message)
        self.assertEqual((self.models.scored[0].shape, self.models.scored[0].dtype.name), ((1, 144160), "float32"))
        self.models.raw = (2.0, 4.0, 2.0)
        bad = self.check(voice=[(0.3, 3.5)])[QUALITY]
        self.assertEqual((bad.status, bad.measured), ("warn", 2.11), bad)

    def test_long_speech_is_scored_in_windows(self):
        self.assertEqual(self.check(voice=[(0.0, 12.0)], seconds=12.0)[QUALITY].status, "pass")
        self.assertEqual(len(self.models.scored), 3)

    def test_too_little_speech_is_not_scored(self):
        result = self.check(voice=[(0.3, 0.9)])[QUALITY]
        self.assertEqual(result.status, "skip", result)
        self.assertEqual(self.models.scored, [])

    def test_silence_needs_no_model_and_music_alone_is_not_speech(self):
        self.assert_all_skipped(self.check(), "no speech found")
        self.fetch.assert_not_called()
        self.assert_all_skipped(self.check(bed=0.2), "no speech found")

    def test_a_plan_with_only_music_has_no_voice_to_judge(self):
        music = {"timeline": {"tracks": [{"role": "music"}, {"role": "sfx"}]}}
        self.assert_all_skipped(self.check(meta=music, voice=[(2.0, 3.5)]), "only music and effects")
        narrated = {"timeline": {"tracks": [{"role": "music"}, {"role": "voice"}]}}
        self.assertEqual(self.check(meta=narrated, voice=[(2.0, 3.5)])[START].status, "warn")

    def test_a_video_without_sound_is_skipped(self):
        ffmpeg("-f", "lavfi", "-i", "color=c=gray:size=270x480:rate=10", "-t", "2", str(self.tmp / "mute.mp4"))
        self.assert_all_skipped(run_checks(Media(self.tmp / "mute.mp4"), only=IDS).results, "no audio stream")

    def test_without_the_speech_model_nothing_passes_and_the_download_is_tried_once(self):
        self.fetch.side_effect = models.ModelUnavailable("could not download the silero-vad model")
        self.assert_all_skipped(self.check(voice=[(0.3, 3.5)]), "could not download")
        self.assertEqual(self.fetch.call_count, 1)

    def test_without_onnxruntime_nothing_passes(self):
        with mock.patch.dict(sys.modules, {"onnxruntime": None}):
            self.assert_all_skipped(self.check(voice=[(0.3, 3.5)]), "needs onnxruntime")

    def test_a_model_onnxruntime_cannot_run_skips(self):
        with mock.patch.object(self.models, "InferenceSession", side_effect=RuntimeError("bad graph")):
            self.assert_all_skipped(self.check(voice=[(0.3, 3.5)]), "cannot run the silero-vad model")

    def test_without_the_quality_model_only_quality_is_skipped(self):
        def fetch(name):
            if name == "dnsmos":
                raise models.ModelUnavailable("no dnsmos here")
            return Path(f"/none/{name}.onnx")
        self.fetch.side_effect = fetch
        statuses = self.statuses(self.check(voice=[(0.3, 3.5)]))
        self.assertEqual(statuses, {**dict.fromkeys(IDS, "pass"), QUALITY: "skip"})

    def test_the_energy_gate_is_used_only_when_asked_for_and_says_so(self):
        video = draw(self.tmp / "v.mp4", voice=[(2.0, 3.5)])
        printed = io.StringIO()
        with mock.patch.dict(os.environ, {"SHORTS_VAD": "energy"}), contextlib.redirect_stdout(printed):
            self.assertEqual(main(["check", str(video), "--only", START, PAUSES, "--json"]), 0)
        results = json.loads(printed.getvalue())[0]["results"]
        self.assertEqual((results[START]["status"], results[PAUSES]["status"]), ("warn", "pass"))
        for result in results.values():
            self.assertIn("energy gate, not the speech model", result["message"])
        self.fetch.assert_not_called()

    def test_an_unknown_detector_is_an_error(self):
        with mock.patch.dict(os.environ, {"SHORTS_VAD": "nergy"}):
            result = self.check(voice=[(0.3, 3.5)])[START]
        self.assertEqual(result.status, "error")
        self.assertIn("'nergy'", result.message)


if __name__ == "__main__":
    unittest.main()

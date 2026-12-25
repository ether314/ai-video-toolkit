"""Where somebody is speaking in a video, by Silero VAD: a tiny local model (see shorts/models.py).

    from shorts.speech import vad
    speech = vad.find(media)      # cached on the Media; raises models.ModelUnavailable
    speech.segments               # ((start_s, end_s), ...) in order, never overlapping
    speech.seconds, speech.duration, speech.detector

The model reads 16 kHz mono sound in windows of 512 samples, each led by the last 64 samples of the one before, and
carries a state from window to window. A stretch of speech starts when the chance reaches 0.5, ends once it has
stayed under 0.35 for 0.1 s, is dropped when shorter than 0.25 s and is padded by 0.03 s on both sides: close to the
model's usual settings.

SHORTS_VAD=energy replaces the model with a plain loudness gate, for tests and for a track that holds only a voice:
it takes ANY loud sound for speech, music included. It is never used unless asked for. Without the model the answer
is ModelUnavailable, so the checks say skipped. A silent file has no speech and needs no model.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

from shorts import models

RATE = 16000
WINDOW = 512
CONTEXT = 64
THRESHOLD = 0.5
RELEASE = 0.35
MIN_SILENCE_S = 0.1
MIN_SPEECH_S = 0.25
PAD_S = 0.03
SILENT_PEAK = 0.001          # -60 dBFS: nothing is being said in a file this quiet
GATE_FLOOR_DB = -45.0        # the energy gate: quieter than this is never speech
GATE_RANGE_DB = 30.0         # nor is anything this far under the loudest window


@dataclass(frozen=True)
class Speech:
    segments: tuple          # ((start, end), ...) in seconds
    duration: float          # of the sound
    detector: str            # "silero" or "energy"

    @property
    def seconds(self) -> float:
        return sum(end - start for start, end in self.segments)


def mono(media):
    """The soundtrack as one channel at 16 kHz."""
    return media.samples(RATE).mean(axis=1, dtype="float32")


def _silero(sound) -> list:
    """The chance of speech in each window."""
    import numpy as np

    try:
        import onnxruntime
    except ImportError as error:
        raise models.ModelUnavailable(f"the silero-vad model needs onnxruntime: {error}") from error
    path = models.fetch("silero-vad")
    state = np.zeros((2, 1, 128), np.float32)
    context = np.zeros(CONTEXT, np.float32)
    rate = np.array(RATE, np.int64)
    chances = []
    try:
        session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        for start in range(0, len(sound), WINDOW):
            window = np.zeros(WINDOW, np.float32)
            part = sound[start:start + WINDOW]
            window[:len(part)] = part
            data = np.concatenate([context, window])[None]
            output, state = session.run(None, {"input": data, "state": state, "sr": rate})
            chances.append(float(output[0, 0]))
            context = window[-CONTEXT:]
    except Exception as error:      # onnxruntime raises its own types
        raise models.ModelUnavailable(f"onnxruntime cannot run the silero-vad model: {error}") from error
    return chances


def _energy(sound) -> list:
    import numpy as np

    padded = np.zeros(-(-len(sound) // WINDOW) * WINDOW, np.float32)
    padded[:len(sound)] = sound
    level = 10 * np.log10(np.mean(padded.reshape(-1, WINDOW) ** 2, axis=1) + 1e-12)
    return [float(loud) for loud in level > max(GATE_FLOOR_DB, level.max() - GATE_RANGE_DB)]


def segments(chances: list, duration: float) -> tuple:
    """Stretches of speech from the chance in each window."""
    step = WINDOW / RATE
    found, start, quiet = [], None, None
    for index, chance in enumerate(chances):
        at = index * step
        if chance >= THRESHOLD:
            start, quiet = at if start is None else start, None
        elif start is not None and chance < RELEASE:
            quiet = at if quiet is None else quiet
            if at + step - quiet >= MIN_SILENCE_S:
                found.append((start, quiet))
                start = quiet = None
    if start is not None:
        found.append((start, duration if quiet is None else quiet))
    return tuple((round(max(0.0, begin - PAD_S), 3), round(min(duration, end + PAD_S), 3))
                 for begin, end in found if min(end, duration) - begin >= MIN_SPEECH_S)


def _find(media) -> Speech:
    import numpy as np

    detector = os.environ.get("SHORTS_VAD") or "silero"
    if detector not in ("silero", "energy"):
        raise ValueError(f"SHORTS_VAD is 'silero' or 'energy', not {detector!r}")
    sound = mono(media)
    duration = len(sound) / RATE
    if not len(sound) or float(np.abs(sound).max()) < SILENT_PEAK:
        return Speech((), duration, detector)
    chances = _silero(sound) if detector == "silero" else _energy(sound)
    return Speech(segments(chances, duration), duration, detector)


def find(media) -> Speech:
    def make():
        try:
            return _find(media)
        except models.ModelUnavailable as error:     # remembered: one video does not retry the download per check
            return error
    result = media.cached("speech", make)
    if isinstance(result, Exception):
        raise result
    return result

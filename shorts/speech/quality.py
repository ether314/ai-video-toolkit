"""How clean the speech sounds, scored by DNSMOS: a tiny local model (see shorts/models.py).

DNSMOS P.835 (sig_bak_ovr) is by Microsoft, from the DNS-Challenge repository
(https://github.com/microsoft/DNS-Challenge), licensed CC BY 4.0.

It gives three scores from 1 (bad) to 5: SIG, the voice itself; BAK, how little noise is behind it; OVR, both. It
was made to judge noise suppression, so music under a voice counts as noise (BAK and OVR), and it does not say how
natural a synthetic voice is. Only the stretches of speech are scored, joined, in windows of 9.01 s one second apart
(repeated to fill a window when shorter), with the published fit applied to the model's raw numbers.
"""
from __future__ import annotations

from shorts import models
from shorts.speech import vad

SAMPLES = 144160             # 9.01 s at 16 kHz: the model's input
MOST_WINDOWS = 20
_FIT = {"sig": (-0.08397278, 1.22083953, 0.0052439), "bak": (-0.13166888, 1.60915514, -0.39604546),
        "ovr": (-0.06766283, 1.11546468, 0.04602535)}


def score(media, speech) -> dict:
    """{"sig", "bak", "ovr"} for the speech of a video; raises models.ModelUnavailable."""
    import numpy as np

    try:
        import onnxruntime
    except ImportError as error:
        raise models.ModelUnavailable(f"the dnsmos model needs onnxruntime: {error}") from error
    path = models.fetch("dnsmos")
    sound = vad.mono(media)
    joined = np.concatenate([sound[round(a * vad.RATE):round(b * vad.RATE)] for a, b in speech.segments])
    if len(joined) < SAMPLES:
        joined = np.tile(joined, -(-SAMPLES // len(joined)))
    starts = np.arange(0, len(joined) - SAMPLES + 1, vad.RATE)
    if len(starts) > MOST_WINDOWS:
        starts = starts[np.linspace(0, len(starts) - 1, MOST_WINDOWS).round().astype(int)]
    try:
        session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        name = session.get_inputs()[0].name
        raw = np.array([session.run(None, {name: joined[start:start + SAMPLES][None]})[0][0] for start in starts],
                       np.float64)
    except Exception as error:      # onnxruntime raises its own types
        raise models.ModelUnavailable(f"onnxruntime cannot run the dnsmos model: {error}") from error
    return {key: round(float(np.polyval(fit, raw[:, i]).mean()), 2) for i, (key, fit) in enumerate(_FIT.items())}

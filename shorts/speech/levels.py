"""How loud the voice is against what plays under it, from a finished mix (there are no separate tracks to read).

Levels are weighted as loudness meters weight them (ITU-R BS.1770 K-weighting) and taken over 30 ms blocks, 10 ms
apart. Inside the stretches of speech:

    speech level   the mean of the blocks, leaving out those 10 dB or more under the mean
    bed level      the 10th percentile: what is heard in the short breaks between words and syllables
    margin         (speech level minus bed level, as power) over the bed level, in LU

Reading the bed between the words, not in the long pauses, holds for a bed that is turned down under the voice.
It is an estimate: a bed with gaps of its own (bare drums) reads quieter than it is, and speech run together with no
breaks reads a louder bed than there is.
"""
from __future__ import annotations

from shorts.media import SAMPLE_RATE

BLOCK = SAMPLE_RATE * 3 // 100
HOP = SAMPLE_RATE // 100
BED_PERCENTILE = 10
GATE_DB = 10.0
SILENCE = 1e-10              # mean square of -100 dB: no bed at all
MOST_LU = 60.0
LEAST_LU = -20.0
FFT = 1 << 18
RING = SAMPLE_RATE // 10     # the filters have rung out after this long
_K = (((1.53512485958697, -2.69169618940638, 1.19839281085285), (1.0, -1.69065929318241, 0.73248077421585)),
      ((1.0, -2.0, 1.0), (1.0, -1.99004745483398, 0.99007225036621)))     # BS.1770's two filters at 48 kHz


def power(media):
    """The K-weighted mean square of every sample, summed over the channels."""
    def make():
        import numpy as np

        sound = media.samples()
        z = np.exp(-2j * np.pi * np.arange(FFT // 2 + 1) / FFT)
        response = 1
        for b, a in _K:
            response = response * (b[0] + b[1] * z + b[2] * z * z) / (a[0] + a[1] * z + a[2] * z * z)
        total = np.zeros(len(sound))
        step = FFT - 2 * RING                # a chunk at a time, so a long file does not need gigabytes
        for start in range(0, len(sound), step):
            lead = max(0, start - RING)      # filtered from a little earlier, so there is no seam
            for channel in sound.T:
                part = channel[lead:start + step]
                filtered = np.fft.irfft(np.fft.rfft(part, FFT) * response, FFT)[start - lead:len(part)]
                total[start:start + len(filtered)] += filtered ** 2
        return total
    return media.cached("speech_power", make)


def _blocks(values, width: int, hop: int):
    """(first sample, mean) of each whole block."""
    import numpy as np

    starts = np.arange(0, len(values) - width + 1, hop)
    total = np.concatenate([[0.0], np.cumsum(values)])
    return starts, np.maximum(total[starts + width] - total[starts], 0.0) / width


def voice(media, segments: tuple):
    """(speech level, bed level) as mean squares, or None when the speech is too short to judge."""
    import numpy as np

    starts, means = _blocks(power(media), BLOCK, HOP)
    inside = np.zeros(len(starts), bool)
    for begin, end in segments:
        inside |= (starts >= begin * SAMPLE_RATE) & (starts + BLOCK <= end * SAMPLE_RATE)
    spoken = means[inside]
    if len(spoken) < 10:
        return None
    loud = spoken[spoken > spoken.mean() * 10 ** (-GATE_DB / 10)]
    return float(loud.mean()), float(np.percentile(spoken, BED_PERCENTILE))


def margin(speech: float, bed: float) -> float:
    """LU between the voice alone and the bed."""
    import math

    if bed < SILENCE:
        return MOST_LU
    alone = max(speech - bed, speech * 1e-9)
    return min(MOST_LU, max(LEAST_LU, 10 * math.log10(alone / bed)))


def edge(media, seconds: float, *, last: bool = False) -> float:
    """The loudest 10 ms within the first (or last) `seconds` of the sound, as a mean square."""
    values = power(media)
    count = round(seconds * SAMPLE_RATE)
    part = values[-count:] if last else values[:count]
    _, means = _blocks(part, min(HOP, len(part)), HOP)
    return float(means.max()) if len(means) else 0.0

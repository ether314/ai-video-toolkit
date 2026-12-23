"""Where the beats and the drop are in a music track, accurately enough to cut video on.

Most music used in edits keeps one tempo, so the beats are fitted as an even grid over the whole track,
which also carries them through quiet intros and breakdowns with nothing to hear. Music whose tempo
wanders falls back to a beat-by-beat tracker.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import librosa
import numpy as np
import soxr
from scipy.signal import butter, sosfiltfilt

from editkit.audio import SR

_SR, _HOP, _NFFT, _LAG = 22050, 64, 512, 4
_LATE = 0.002   # seconds an onset peaks in the envelope after the sound starts, measured on synthetic drums


@dataclass
class Beats:
    bpm: float
    times: list[float]    # every beat of the whole track, in seconds, ascending
    drop: int             # index into times; a downbeat by definition, so bar phase = drop % 4
    energy: list[float]   # loudness of each beat, 0..1
    duration: float

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Beats":
        return cls(bpm=float(data["bpm"]), times=[float(t) for t in data["times"]], drop=int(data["drop"]),
                   energy=[float(e) for e in data["energy"]], duration=float(data["duration"]))


def analyze(y: np.ndarray, sr: int = SR) -> Beats:
    """Beats, drop and per-beat energy of a track shaped (2, n) or (n,)."""
    mono = np.asarray(y, dtype=np.float32)
    if mono.ndim == 2:
        mono = mono.mean(axis=0)
    duration = mono.size / sr
    if sr != _SR:
        mono = soxr.resample(mono, sr, _SR)
    if duration < 2.0 or float(np.max(np.abs(mono), initial=0.0)) < 1e-4:   # nothing to find: a plain 120 BPM grid
        times = np.arange(0.0, max(duration, 0.01), 0.5)
        return Beats(120.0, times.tolist(), 0, [0.0] * times.size, duration)

    env, low = _onsets(mono)
    period = _rough_period(env, low)
    offset, period = _comb(env + low, period)
    offset, period = _fit(env, offset, period, duration)
    if _is_steady(env, offset, period, duration):
        offset = _on_the_beat(low, offset, period, duration)
        first = int(np.ceil((-0.03 - offset + _LATE) / period))
        times = offset - _LATE + period * np.arange(first, int((duration - offset) / period) + 2)
    else:
        times = _tracked(env, period, duration) - _LATE
        period = float(np.median(np.diff(times)))
    times = np.clip(times[(times > -0.03) & (times < duration - 0.03)], 0.0, None)

    full, bass = _levels(mono, times, duration)
    return Beats(bpm=round(60.0 / period, 3), times=[round(float(t), 4) for t in times], drop=_find_drop(full, bass),
                 energy=[round(float(e), 4) for e in full], duration=duration)


# --------------------------------------------------------------------------- onsets and tempo
def _onsets(mono: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """How much new sound starts at each frame, over all frequencies and in the bass alone."""
    spec = np.abs(librosa.stft(mono, n_fft=_NFFT, hop_length=_HOP))
    spec = np.log1p(spec * (100.0 / max(float(np.percentile(spec, 99.9)), 1e-9)))
    rise = np.zeros_like(spec)
    rise[:, _LAG:] = np.maximum(spec[:, _LAG:] - spec[:, :-_LAG], 0.0)
    full, low = rise.mean(axis=0), rise[:int(200 * _NFFT / _SR) + 1].mean(axis=0)
    return full / max(float(full.std()), 1e-9), low / max(float(low.std()), 1e-9)


def _at(env: np.ndarray, seconds: np.ndarray) -> np.ndarray:
    return np.interp(seconds * _SR / _HOP, np.arange(env.size), env, left=0.0, right=0.0)


def _rough_period(env: np.ndarray, low: np.ndarray) -> float:
    """Seconds per beat to within a few percent, read between 80 and 185 BPM."""
    # Autocorrelation averaged over 8 s windows (librosa's tempogram does this, in a gigabyte for a full song).
    rate, size = _SR / _HOP, int(8 * _SR / _HOP)
    total = np.zeros(size)
    for start in range(0, max(env.size - size // 2, 1), size // 2):
        chunk = env[start:start + size]
        chunk = chunk - chunk.mean()
        total += np.fft.irfft(np.abs(np.fft.rfft(chunk, 2 * size)) ** 2)[:size]
    lags = np.arange(int(rate * 60 / 240), int(rate * 60 / 50))
    prior = np.exp(-0.5 * np.log2(rate * 60 / lags / 125.0) ** 2)     # tempos near 125 BPM are likelier
    bpm = float(rate * 60 / lags[int((total[lags] * prior).argmax())])
    while bpm < 80:    # cuts want the faster reading of a slow or half-time track
        bpm *= 2
    while bpm > 185:
        bpm /= 2
    # The kick and bass settle the octave: play them on the faster reading and see if every beat has one.
    fast = bpm * 2 if bpm <= 92 else bpm
    if fast >= 160:
        offset, period = _comb(low, 60.0 / fast)
        grid = np.arange(offset % period, env.size * _HOP / _SR, period)
        hits = _peaks(low, grid, 0.03)[1]
        weak, strong = sorted([hits[0::2].sum(), hits[1::2].sum()])
        bpm = fast if weak > 0.6 * strong else fast / 2
    return 60.0 / bpm


def _comb(env: np.ndarray, period: float) -> tuple[float, float]:
    """The offset and period (within 3%) whose even grid collects the most onset strength."""
    step = 0.002
    t = np.arange(0.0, env.size * _HOP / _SR, step)
    strength = _at(env, t)
    best = (-1.0, 0.0, period)
    for candidate in period * np.linspace(0.97, 1.03, 401):
        bins = int(round(candidate / 0.004))
        slot = ((t / candidate % 1.0) * bins).astype(int) % bins
        folded = np.bincount(slot, strength, bins) / np.maximum(np.bincount(slot, minlength=bins), 1)
        folded = (np.roll(folded, 1) + 2 * folded + np.roll(folded, -1)) / 4
        k = int(folded.argmax())
        if folded[k] > best[0]:
            best = (float(folded[k]), (k + 0.5) / bins * candidate, float(candidate))
    return best[1], best[2]


def _peaks(env: np.ndarray, expected: np.ndarray, window: float) -> tuple[np.ndarray, np.ndarray]:
    """The strongest onset within `window` seconds of each expected time, and its strength."""
    found, strength = np.array(expected, dtype=float), np.zeros(len(expected))
    reach = int(window * _SR / _HOP)
    for i, t in enumerate(expected):
        center = int(round(t * _SR / _HOP))
        lo, hi = max(center - reach, 1), min(center + reach + 1, env.size - 1)
        if hi <= lo:
            continue
        k = lo + int(env[lo:hi].argmax())
        a, b, c = env[k - 1], env[k], env[k + 1]
        bend = a - 2 * b + c
        shift = float(np.clip(0.5 * (a - c) / bend, -0.5, 0.5)) if bend < 0 else 0.0
        found[i], strength[i] = (k + shift) * _HOP / _SR, b
    return found, strength


def _fit(env: np.ndarray, offset: float, period: float, duration: float) -> tuple[float, float]:
    """Least-squares grid through the onsets near each beat, ignoring quiet beats and strays."""
    for window in (0.040, 0.025, 0.018):
        k = np.arange(int(np.ceil(-offset / period)), int((duration - offset) / period) + 1)
        found, strength = _peaks(env, offset + period * k, window)
        keep = strength > max(1.0, 0.25 * float(np.percentile(strength, 90)))
        for _ in range(3):
            if keep.sum() < 8:
                return offset, period
            slope, start = np.polyfit(k[keep], found[keep], 1, w=np.sqrt(strength[keep]))
            residual = np.abs(found - (start + slope * k))
            keep = keep & (residual < max(0.012, 2.5 * float(np.median(residual[keep]))))
        offset, period = float(start), float(slope)
    return offset, period


def _is_steady(env: np.ndarray, offset: float, period: float, duration: float) -> bool:
    """Whether one even grid stays on the onsets: check where each 8-beat stretch would rather sit."""
    half = period / 2                                  # off-beats count as on the grid
    shifts = np.arange(-half / 2, half / 2, 0.004)
    offsets, sound = [], []
    for start in np.arange(offset % half, duration - 8 * period, 8 * period):
        grid = start + half * np.arange(16)
        score = _at(env, grid[None, :] + shifts[:, None]).sum(axis=1)
        offsets.append(abs(float(shifts[score.argmax()])))
        sound.append(float(env[int(start * _SR / _HOP):int((start + 8 * period) * _SR / _HOP)].sum()))
    if len(offsets) < 3:
        return True
    heard = np.array(sound) > 0.1 * np.median(sound)      # silent stretches have no say
    return float(np.mean(np.array(offsets)[heard] < 0.025)) >= 0.8


def _on_the_beat(low: np.ndarray, offset: float, period: float, duration: float) -> float:
    """Loud off-beat hats can pull the grid half a beat late. Kicks and bass say where the beat is."""
    grid = np.arange(offset % period, duration, period)
    here = _peaks(low, grid, 0.03)[1].sum()
    between = _peaks(low, grid + period / 2, 0.03)[1].sum()
    return offset + period / 2 if between > 1.25 * here else offset


def _tracked(env: np.ndarray, period: float, duration: float) -> np.ndarray:
    """Beat by beat for a wandering tempo, then filled in evenly wherever there is nothing to hear."""
    coarse = env[: env.size // 4 * 4].reshape(-1, 4).max(axis=1)   # a quarter the frames, far quicker to track
    _, found = librosa.beat.beat_track(onset_envelope=coarse, sr=_SR, hop_length=4 * _HOP, bpm=60.0 / period,
                                       units="time", trim=False)
    snapped, strength = _peaks(env, found, 0.035)
    anchors = snapped[strength > 1.0]      # beats with a real onset; the tracker's guesses in gaps are dropped
    if anchors.size < 4:
        return np.arange(0.0, duration, period)
    filled = [float(anchors[0])]
    for t in anchors[1:]:
        gap = t - filled[-1]
        count = int(round(gap / period))
        if count < 1 or abs(gap - count * period) > (0.18 + 0.02 * count) * period:
            continue                       # an onset between beats, such as a fill, is not a beat
        filled.extend(np.linspace(filled[-1], t, count + 1)[1:].tolist())
    if len(filled) < 4:
        return np.arange(0.0, duration, period)
    head = float(np.median(np.diff(filled[:9])))
    tail = float(np.median(np.diff(filled[-9:])))
    before = np.arange(filled[0] - head, -0.03, -head)[::-1]
    after = np.arange(filled[-1] + tail, duration, tail)
    return np.concatenate([before, filled, after])


# --------------------------------------------------------------------------- energy and drop
def _levels(mono: np.ndarray, times: np.ndarray, duration: float) -> tuple[np.ndarray, np.ndarray]:
    """Loudness of each beat (from it to the next), all frequencies and bass only, each scaled to 0..1."""
    bass = sosfiltfilt(butter(4, 150, "lowpass", fs=_SR, output="sos"), mono)
    ends = np.append(times[1:], min(duration, 2 * times[-1] - times[-2] if times.size > 1 else duration))
    levels = []
    for signal in (mono, bass):
        rms = np.array([np.sqrt(np.mean(np.square(chunk))) if chunk.size else 0.0
                        for chunk in (signal[int(a * _SR):int(b * _SR)] for a, b in zip(times, ends))])
        levels.append(np.clip(rms / max(float(np.percentile(rms, 98)), 1e-9), 0.0, 1.0))
    return levels[0], levels[1]


def _find_drop(full: np.ndarray, bass: np.ndarray) -> int:
    """The first beat where the track jumps up (loudness and bass together) and stays up."""
    n = full.size
    least, span = min(8, n // 4), min(16, n // 4)
    if least < 1:
        return 0
    # Bass mostly comes back on the first beat of a bar, so how much it rises on each of the four
    # beats (over the whole track) says which of them is the downbeat.
    rise = np.maximum(np.diff(full + bass, prepend=full[0] + bass[0]), 0.0)
    downbeat = np.array([rise[phase::4].mean() for phase in range(4)])
    score = np.full(n, -np.inf)
    for i in range(least, n - least + 1):
        after, before = slice(i, i + span), slice(max(i - span, 0), i)
        score[i] = (
            (full[after].mean() - full[before].mean())
            + 1.5 * (bass[after].mean() - bass[before].mean())
            + 0.5 * (bass[i] - bass[max(i - 4, 0):i].mean())      # pins the exact beat
            + 0.5 * bass[after].mean()                             # a drop is a loud part
            + 0.5 * (downbeat[i % 4] - downbeat.mean())
        )
    best = float(score.max())
    for i in range(least, n - least + 1):
        if score[i] >= best - 0.1 * abs(best) and score[i] >= score[max(i - 4, 0):i + 5].max():
            return i
    return int(score.argmax())

"""Music for the edit: decode, TikTok-style effects, the drop's riser and impact, loudness mastering.

Audio is always a float32 array of shape (2, n) at SR. Effects that change speed also change the tempo,
so apply them before analyzing beats.
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
from pedalboard import LowShelfFilter, Pedalboard, Reverb
from scipy.ndimage import minimum_filter1d, uniform_filter1d
from scipy.signal import butter, sosfilt

from vlogkit.media import need_ffmpeg

SR = 44100
TRUE_PEAK_DB = -1.5   # headroom for the AAC encode, same ceiling as vlogkit.media.LOUDNORM


def load(path: Path) -> np.ndarray:
    """The first audio stream of any file ffmpeg reads (music or video), as (2, n) float32 at SR."""
    need_ffmpeg()
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No such file: {path}")
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=channels", "-of", "csv=p=0",
         str(path)],
        capture_output=True, text=True, errors="replace",
    )
    if probe.returncode != 0:
        raise ValueError(f"{path.name} is not a media file ffmpeg can read: {probe.stderr.strip()[-300:]}")
    if not probe.stdout.strip():
        raise ValueError(f"{path.name} has no audio stream")
    # ffmpeg's own mono-to-stereo upmix is 3 dB quieter, so a mono source is copied to both sides here.
    channels = 1 if probe.stdout.strip().split(",")[0] == "1" else 2
    result = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-i", str(path), "-map", "0:a:0",
         "-ac", str(channels), "-ar", str(SR), "-f", "f32le", "-"],
        capture_output=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {result.stderr.decode(errors='replace').strip()[-800:]}")
    samples = np.frombuffer(result.stdout[: len(result.stdout) // (4 * channels) * 4 * channels], dtype="<f4")
    if not samples.size:
        raise ValueError(f"{path.name} has an empty audio stream")
    y = samples.reshape(-1, channels).T.astype(np.float32)
    return np.repeat(y, 2, axis=0) if channels == 1 else y


def save_wav(y: np.ndarray, path: Path) -> Path:
    """Write as 32-bit float WAV, so nothing clips between steps."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.asarray(y, dtype=np.float32).T, SR, subtype="FLOAT", format="WAV")
    return path


def change_speed(y: np.ndarray, factor: float) -> np.ndarray:
    """Play like a record at another speed: factor > 1 is faster and higher, < 1 slower and lower."""
    if factor <= 0:
        raise ValueError(f"speed factor must be positive, got {factor}")
    if abs(factor - 1.0) < 1e-9:
        return np.array(y, dtype=np.float32)
    return soxr.resample(np.asarray(y, dtype=np.float32).T, SR * factor, SR, quality="HQ").T.astype(np.float32)


# --------------------------------------------------------------------------- effects
_SPEED = {"slowed-reverb": 0.85, "sped-up": 1.25}


def speed_of(names: list[str]) -> float:
    """How much faster these effects make a song play: a moment at t seconds moves to t / speed_of(names)."""
    speed = 1.0
    for name in names:
        speed *= _SPEED.get(name, 1.0)
    return speed

def _board(y: np.ndarray, *plugins) -> np.ndarray:
    return Pedalboard(list(plugins))(y.astype(np.float32), SR)


def _slowed_reverb(y: np.ndarray) -> np.ndarray:
    # JUCE's reverb doubles dry_level and triples wet_level internally: 0.42 is about -1.5 dB dry.
    return _board(change_speed(y, _SPEED["slowed-reverb"]), Reverb(room_size=0.7, damping=0.6, wet_level=0.12, dry_level=0.42, width=1.0))


def _sped_up(y: np.ndarray) -> np.ndarray:
    return change_speed(y, _SPEED["sped-up"])


def _bass_boost(y: np.ndarray) -> np.ndarray:
    return _board(y, LowShelfFilter(cutoff_frequency_hz=110, gain_db=8.0, q=0.71))


_EFFECTS = {
    "slowed-reverb": (_slowed_reverb, "slowed to 85% (lower pitch) with a soft, wide reverb"),
    "sped-up": (_sped_up, "sped up to 125% (higher pitch), the nightcore sound"),
    "bass-boost": (_bass_boost, "+8 dB of bass below about 110 Hz"),
}
FX: dict[str, str] = {name: description for name, (_, description) in _EFFECTS.items()}


def apply_fx(y: np.ndarray, names: list[str]) -> np.ndarray:
    """Apply the named effects in order. The result never exceeds full scale."""
    unknown = [name for name in names if name not in _EFFECTS]
    if unknown:
        raise ValueError(f"unknown audio effect {', '.join(map(repr, unknown))}; valid: {', '.join(FX)}")
    out = np.array(y, dtype=np.float32)
    for name in names:
        out = _EFFECTS[name][0](out)
    return _below(out, 1.0)


def _below(y: np.ndarray, ceiling: float) -> np.ndarray:
    """Turn the whole track down (a plain gain, no pumping) if its peak is over `ceiling`."""
    peak = float(np.max(np.abs(y), initial=0.0))
    return y * np.float32(ceiling / peak) if peak > ceiling else y


# --------------------------------------------------------------------------- the edit's shape
def section(y: np.ndarray, start: float, duration: float) -> np.ndarray:
    """Exactly round(duration * SR) samples from `start` seconds, with silence wherever `y` has none."""
    length = max(round(duration * SR), 0)
    first = round(start * SR)
    out = np.zeros((y.shape[0], length), dtype=np.float32)
    src_from, src_to = max(first, 0), min(first + length, y.shape[1])
    if src_to > src_from:
        out[:, src_from - first:src_to - first] = y[:, src_from:src_to]
    return out


def _riser(seconds: float, rng: np.random.Generator) -> np.ndarray:
    """Noise swept from dull to bright over a rising tone, swelling to its end (stereo, peak about 1)."""
    n = round(seconds * SR)
    progress = np.linspace(0.0, 1.0, n, endpoint=False)
    noise = rng.standard_normal((2, n))
    swept = np.zeros((2, n))
    state = np.zeros((2, 2, 2))   # sections, channels, delays
    for i in range(0, n, 256):
        center = 300.0 * (9000.0 / 300.0) ** progress[i]
        sos = butter(2, [center / 1.4, center * 1.4], "bandpass", fs=SR, output="sos")
        swept[:, i:i + 256], state = sosfilt(sos, noise[:, i:i + 256], zi=state)
    swept /= max(float(np.percentile(np.abs(swept), 99.9)), 1e-9) if n else 1.0
    tone = np.sin(2 * np.pi * np.cumsum(180.0 * 8.0 ** progress) / SR)
    out = (0.8 * swept + 0.25 * tone) * progress ** 2.5
    edge = min(round(0.004 * SR), n)   # stop on the drop without a click
    if edge:
        out[:, -edge:] *= np.linspace(1.0, 0.0, edge)
    return out


def _impact(rng: np.random.Generator) -> np.ndarray:
    """A sub boom that falls from 120 to 40 Hz under a short crack of noise (stereo, peak about 1)."""
    t = np.arange(round(1.2 * SR)) / SR
    pitch = 40.0 + 80.0 * np.exp(-t / 0.06)
    boom = np.sin(2 * np.pi * np.cumsum(pitch) / SR) * np.exp(-t / 0.35)
    crack = sosfilt(butter(2, 4000, "lowpass", fs=SR, output="sos"), rng.standard_normal((2, t.size)))
    out = 0.85 * boom + 0.25 * crack * np.exp(-t / 0.05)
    out *= np.minimum(t / 0.002, 1.0) * np.minimum((t[-1] - t) / 0.1, 1.0)
    return out


def shape(y: np.ndarray, *, drop: float | None, muffle: bool, sfx: bool) -> np.ndarray:
    """Make the drop land in an already-cut section. `drop` is in seconds from the section's start.

    muffle low-passes everything before the drop, so it opens up there. sfx adds a synthesized riser
    that ends on the drop and an impact on it. Both ends get a 4 ms fade, short enough to loop.
    """
    out = np.array(y, dtype=np.float32)
    n = out.shape[1]
    if not n:
        return out
    at = None if drop is None else max(round(drop * SR), 0)
    if at is not None and muffle and at > 0:
        # Open up half a video frame early: a drop time rounded to a frame must not dull the drop's first hit.
        end = min(max(at - round(0.017 * SR), 0) if at < n else at, n)
        if end:
            dull = sosfilt(butter(4, 500, "lowpass", fs=SR, output="sos"), out[:, :end]).astype(np.float32)
            if at < n:   # over 10 ms, so the switch does not click
                open_up = min(round(0.010 * SR), end)
                ramp = np.linspace(0.0, 1.0, open_up, endpoint=False, dtype=np.float32)
                dull[:, end - open_up:] += (out[:, end - open_up:end] - dull[:, end - open_up:]) * ramp
            out[:, :end] = dull
    if at is not None and sfx and at <= n:
        source = np.abs(np.asarray(y)[:, at:] if at < n else np.asarray(y))
        level = float(np.percentile(source, 99))
        level = level if level > 0.05 else 0.25
        rng = np.random.default_rng(0)   # the same edit renders the same sound every time
        length = min(at, 2 * SR)
        if length:
            out[:, at - length:at] += (0.3 * level * _riser(length / SR, rng))[:, -length:].astype(np.float32)
        hit = _impact(rng)[:, : n - at]
        out[:, at:at + hit.shape[1]] += (0.7 * level * hit).astype(np.float32)
    edge = min(round(0.004 * SR), n // 2)
    if edge:
        ramp = np.linspace(0.0, 1.0, edge, dtype=np.float32)
        out[:, :edge] *= ramp
        out[:, -edge:] *= ramp[::-1]
    return _below(out, 0.98)


# --------------------------------------------------------------------------- mastering
def _loudness(y: np.ndarray) -> float | None:
    """Integrated loudness in LUFS (ffmpeg's EBU R128 meter), or None for silence and tiny snippets."""
    result = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", "pipe:0",
         "-af", "ebur128=framelog=verbose", "-f", "null", "-"],
        input=np.ascontiguousarray(y.T, dtype="<f4").tobytes(), capture_output=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {result.stderr.decode(errors='replace').strip()[-800:]}")
    found = re.findall(r"I:\s+(-?[\d.]+) LUFS", result.stderr.decode(errors="replace"))
    return float(found[-1]) if found and float(found[-1]) > -69.0 else None


def _true_peak(y: np.ndarray) -> np.ndarray:
    """Per sample, the highest level the reconstructed waveform reaches around it (4x oversampled)."""
    peak = np.abs(y).max(axis=0)
    for channel in y:   # one at a time: a whole song oversampled is large
        up = np.abs(soxr.resample(channel, SR, SR * 4, quality="HQ"))[:4 * peak.size]
        up = np.pad(up, (0, 4 * peak.size - up.size))
        np.maximum(peak, up.reshape(-1, 4).max(axis=1), out=peak)
    return peak


def _limit(y: np.ndarray, ceiling: float) -> np.ndarray:
    """Look-ahead peak limiter. It only touches the few milliseconds around a peak over `ceiling`."""
    need = np.minimum(1.0, ceiling / np.maximum(_true_peak(y), 1e-9))
    if need.min() >= 1.0:
        return y
    look, hold = round(0.005 * SR), round(0.060 * SR)
    look += (look + hold) % 2
    lowest = minimum_filter1d(need, look + hold + 1)
    shift = (look + hold) // 2 - look   # move the window to run from `hold` behind to `look` ahead
    lowest = np.concatenate([np.full(shift, lowest[0]), lowest])[: need.size]
    return y * uniform_filter1d(lowest, 2 * look + 1).astype(np.float32)


def master(y: np.ndarray, target_lufs: float = -14.0) -> np.ndarray:
    """Bring the track to `target_lufs` with peaks held under TRUE_PEAK_DB.

    One gain for the whole track, then a limiter on the peaks alone: a quiet build-up stays quieter
    than its drop.
    """
    y = np.array(y, dtype=np.float32)
    ceiling = 10 ** ((TRUE_PEAK_DB - 0.1) / 20)
    measured = _loudness(y) if y.shape[1] else None
    if measured is None:
        return _below(y, ceiling)
    gain_db = target_lufs - measured
    out = y
    for _ in range(3):   # the limiter takes a little loudness away; give it back
        out = _limit(y * np.float32(10 ** (gain_db / 20)), ceiling)
        now = _loudness(out)
        if now is None or abs(target_lufs - now) < 0.2:
            break
        gain_db += target_lufs - now
    peak = float(_true_peak(out).max())
    return out * np.float32(ceiling / peak) if peak > ceiling else out

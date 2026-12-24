"""The soundtrack of a Timeline: float32 stereo at 48 kHz.

Each Track plays its file from `source_in`, starting at `start`, for `duration` seconds (or until the file or the
video ends), turned up or down by `gain_db`, with a 10 ms fade at both ends so no edge clicks. A mono file is
copied to both sides. A "source" track whose file has no sound is left out and reported; any other track with no
sound is an error.

A file that ffmpeg reports errors for is reported in the warnings; when it also gives clearly less sound than it
states, it is damaged and mixing stops with an error. A file that only comes up short, an Ogg file without its
last page, and a track with a `duration` the file cannot fill are warnings. Damage that leaves no trace (a
stretch of zeros in a WAV) is not found.

A track with `duck=True` is turned down while a "voice" track is speaking. The whole mix is then brought toward
a target of -14 LUFS with its peaks held under -1.5 dBTP, which leaves room for the AAC encode. The peaks win: a
mix of sharp, sparse sounds can end up well under the target, and that is reported in the warnings, as is a mix
that is silent or cannot be measured.

editkit.audio masters too, but loading it needs pedalboard and SciPy; this needs only numpy and ffmpeg. How far
and how fast to duck, and what counts as speaking, are guesses.
"""
from __future__ import annotations

import re
import subprocess
import wave
from pathlib import Path

import numpy as np

from shorts.media import SAMPLE_RATE as RATE, Media
from shorts.timeline import Timeline

TARGET_LUFS = -14.0
TRUE_PEAK_DB = -1.5
DUCK_DB = -12.0              # how much a ducked track is turned down under speech
SPEECH_FLOOR_DB = -50.0      # quieter than this is never speech
SPEECH_RANGE_DB = 30.0       # nor is anything this far under the loudest moment of the voice
_BLOCK = RATE // 100         # ducking is decided every 10 ms
_SHORT_S = 0.5               # more sound than this missing is not a rounding of the stated length


def _stated_seconds(media: Media) -> float:
    """How long the file says its sound is (MKV and WebM keep it in a tag), or 0 when it does not."""
    stream = next(s for s in media.probe["streams"] if s.get("codec_type") == "audio")
    try:
        if "duration" in stream:
            return float(stream["duration"])
        hours, minutes, seconds = stream["tags"]["DURATION"].split(":")       # where the sound ends
        return int(hours) * 3600 + int(minutes) * 60 + float(seconds) - float(stream.get("start_time", 0))
    except (KeyError, ValueError):
        return media.duration if media.video is None else 0.0      # beside a picture it may be the picture's


def _cut_ogg(path: Path) -> bool:
    """An Ogg file marks its last page. A cut one states only what is left, so this is the one sign of it."""
    with path.open("rb") as handle:
        if handle.read(4) != b"OggS":
            return False
        handle.seek(max(0, path.stat().st_size - 65307))            # the largest page there is
        tail = handle.read()
    last = tail.rfind(b"OggS")
    return last < 0 or len(tail) < last + 6 or not tail[last + 5] & 4


def _decode(path: Path, start: float, seconds: float, channels: int) -> tuple[np.ndarray, str]:
    """The sound, and what ffmpeg complained about: it exits cleanly for a damaged file."""
    out = subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin", "-ss", f"{start:.6f}", "-i", str(path), "-map", "0:a:0",
         "-t", f"{seconds:.6f}", "-ac", str(channels), "-ar", str(RATE), "-f", "f32le", "-"],
        capture_output=True,
    )
    if out.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {out.stderr.decode(errors='replace').strip()[-400:]}")
    y = np.frombuffer(out.stdout[: len(out.stdout) // (4 * channels) * 4 * channels], "<f4").reshape(-1, channels)
    said = out.stderr.decode(errors="replace").strip()[-400:]
    return np.repeat(y, 2, axis=1) if channels == 1 else y.copy(), said


def _load(track, total: int, warnings: list[str]) -> tuple[int, np.ndarray] | None:
    """(first sample in the video, the track's sound), or None when there is nothing to hear."""
    path = Path(track.src).resolve()
    media = Media(path)
    info = media.audio
    if info is None:
        if track.role != "source":
            raise ValueError(f"the {track.role} track {path.name} has no sound")
        warnings.append(f"source track {path.name} has no sound")
        return None
    first = round(track.start * RATE)
    room = total - first
    wanted = room if track.duration is None else min(room, round(track.duration * RATE))
    if wanted <= 0:
        warnings.append(f"{track.role} track {path.name} starts after the video ends")
        return None
    y, said = _decode(path, track.source_in, wanted / RATE, 1 if info.channels == 1 else 2)
    y = y[:wanted]
    got = len(y) / RATE
    missing = min(wanted / RATE, _stated_seconds(media) - track.source_in) - got
    if missing > _SHORT_S and said:
        raise RuntimeError(f"{path.name} is damaged: its sound stops {missing:.2f}s short: {said}")
    if missing > _SHORT_S:
        warnings.append(f"{track.role} track {path.name} gives {missing:.2f}s less sound than the file states; "
                        "it may be damaged")
    elif said:
        warnings.append(f"ffmpeg reported errors reading {path.name}: its sound may be damaged")
    if _cut_ogg(path):
        warnings.append(f"{track.role} track {path.name} ends without its last page: it may be cut short")
    if track.duration is not None and wanted / RATE - got > _SHORT_S and missing <= _SHORT_S:
        warnings.append(f"{track.role} track {path.name} has only {got:.2f}s of the {track.duration:g}s asked for")
    if not len(y):
        warnings.append(f"{track.role} track {path.name} has no sound after {track.source_in:g}s")
        return None
    y *= np.float32(10 ** (track.gain_db / 20))
    edge = min(RATE // 100, len(y) // 2)
    if edge:
        ramp = np.linspace(0.0, 1.0, edge, dtype=np.float32)[:, None]
        y[:edge] *= ramp
        y[-edge:] *= ramp[::-1]
    return first, y


def _duck_gain(voice: np.ndarray) -> np.ndarray:
    """A gain per sample that dips while `voice` speaks: down a little early, held over short pauses."""
    blocks = -(-len(voice) // _BLOCK)
    padded = np.zeros((blocks * _BLOCK, voice.shape[1]), np.float32)
    padded[:len(voice)] = voice
    level = 10 * np.log10(np.mean(padded.reshape(blocks, -1) ** 2, axis=1) + 1e-12)
    speaking = level > max(SPEECH_FLOOR_DB, level.max() - SPEECH_RANGE_DB)
    wanted = np.zeros(blocks)
    for i in np.flatnonzero(speaking):
        wanted[max(0, i - 10):i + 26] = DUCK_DB          # 100 ms early, 250 ms after
    gain, current = np.empty(blocks), wanted[0]
    for i, target in enumerate(wanted):                  # down over about 100 ms, back over about 400 ms
        step = -DUCK_DB / (10 if target < current else 40)
        current = max(target, current - step) if target < current else min(target, current + step)
        gain[i] = current
    at = np.arange(len(voice))
    return (10 ** (np.interp(at, np.arange(blocks) * _BLOCK + _BLOCK / 2, gain) / 20)).astype(np.float32)


def _loudness(y: np.ndarray) -> float | None:
    """Integrated loudness in LUFS, or None for silence and snippets too short to measure."""
    out = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-f", "f32le", "-ar", str(RATE), "-ac", "2", "-i", "pipe:0",
         "-af", "ebur128=framelog=verbose", "-f", "null", "-"],
        input=np.ascontiguousarray(y, "<f4").tobytes(), capture_output=True,
    )
    if out.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {out.stderr.decode(errors='replace').strip()[-400:]}")
    found = re.findall(r"I:\s+(-?[\d.]+) LUFS", out.stderr.decode(errors="replace"))
    return float(found[-1]) if found and float(found[-1]) > -69.0 else None


def _true_peak(y: np.ndarray) -> np.ndarray:
    """Per sample, the highest level the waveform reaches around it (4x windowed-sinc interpolation)."""
    peak = np.abs(y).max(axis=1)
    taps = np.arange(-15, 17)
    for phase in (0.25, 0.5, 0.75):
        kernel = np.sinc(taps - phase) * np.hamming(len(taps))
        kernel = (kernel / kernel.sum()).astype(np.float32)[::-1]
        for channel in y.T:
            between = np.convolve(channel, kernel)[16:16 + len(channel)]
            np.maximum(peak, np.abs(between), out=peak)
    return peak


def _sliding_min(x: np.ndarray, width: int) -> np.ndarray:
    """min(x[i:i+width]) for every i, by doubling the span."""
    size = 1
    while size * 2 <= width:
        x = np.minimum(x[:-size], x[size:])
        size *= 2
    return np.minimum(x[:size - width], x[width - size:]) if width > size else x


def _limit(y: np.ndarray, ceiling: float) -> np.ndarray:
    """Look-ahead peak limiter: it only touches the few milliseconds around a peak over `ceiling`."""
    need = np.minimum(1.0, ceiling / np.maximum(_true_peak(y), 1e-9))
    if need.min() >= 1.0:
        return y
    look, hold = RATE // 200, RATE * 6 // 100
    padded = np.concatenate([np.ones(hold), need, np.ones(look)])
    lowest = _sliding_min(padded, hold + look + 1)
    total = np.cumsum(np.concatenate([[0.0], np.pad(lowest, look, mode="edge")]))
    gain = (total[2 * look + 1:] - total[:-(2 * look + 1)]) / (2 * look + 1)
    return y * gain.astype(np.float32)[:, None]


def master(y: np.ndarray, warnings: list[str] | None = None) -> np.ndarray:
    """One gain for the whole mix toward TARGET_LUFS, then a limiter on the peaks alone."""
    ceiling = 10 ** ((TRUE_PEAK_DB - 0.1) / 20)
    measured = _loudness(y)
    gain_db = 0.0 if measured is None else TARGET_LUFS - measured
    out, now = y * np.float32(10 ** (gain_db / 20)), None
    for _ in range(3):                                   # the limiter takes a little loudness away: give it back
        out = _limit(y * np.float32(10 ** (gain_db / 20)), ceiling)
        now = None if measured is None else _loudness(out)
        if now is None or abs(TARGET_LUFS - now) < 0.2:
            break
        gain_db += TARGET_LUFS - now
    peak = float(_true_peak(out).max())
    if peak > ceiling:
        out = out * np.float32(ceiling / peak)
        if now is not None:
            now += float(20 * np.log10(ceiling / peak))
    if warnings is not None:
        if now is None:
            warnings.append(f"the loudness of the sound cannot be measured (too short or too quiet), "
                            f"so it may not be at {TARGET_LUFS:g} LUFS")
        elif abs(TARGET_LUFS - now) > 1.0:
            why = ": its peaks leave no room" if now < TARGET_LUFS else ""
            warnings.append(f"the sound is at {now:.1f} LUFS, not {TARGET_LUFS:g}{why}")
    return out


def mix(timeline: Timeline, seconds: float, warnings: list[str]) -> np.ndarray:
    """The mastered soundtrack, (samples, 2), exactly `seconds` long. Silent when there are no tracks."""
    total = max(1, round(seconds * RATE))
    voice = np.zeros((total, 2), np.float32)
    rest, ducked = voice.copy(), voice.copy()
    for track in timeline.tracks:
        loaded = _load(track, total, warnings)
        if loaded is None:
            continue
        first, y = loaded
        bus = voice if track.role == "voice" else ducked if track.duck else rest
        bus[first:first + len(y)] += y
    if ducked.any() and voice.any():
        ducked *= _duck_gain(voice)[:, None]
    out = voice + rest + ducked
    if out.any():
        return master(out, warnings)
    if timeline.tracks:
        warnings.append("the sound is silent: the tracks add nothing to hear")
    return out


def save(y: np.ndarray, path: Path) -> Path:
    """Write as 24-bit WAV; the limiter has already kept the peaks below full scale."""
    ints = (np.clip(y, -1.0, 1.0) * 8388607).astype("<i4")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(2)
        handle.setsampwidth(3)
        handle.setframerate(RATE)
        handle.writeframes(ints.reshape(-1, 1).view(np.uint8)[:, :3].tobytes())
    return Path(path)

"""Measure a finished clip with ffmpeg alone (no Python packages, no keys, no network).

Clips may come from anywhere, so every ffmpeg call is restricted to local files and only the two
common containers are accepted: a playlist dressed up as a .mp4 cannot make ffmpeg fetch anything.
"""
from __future__ import annotations

import json
import math
import re
import statistics
import subprocess
import sys
from array import array
from pathlib import Path

VIDEO_SUFFIXES = (".mp4", ".mov", ".m4v", ".webm", ".mkv")
_CONTAINERS = {"mov,mp4,m4a,3gp,3g2,mj2", "matroska,webm"}
_LOCAL_ONLY = ["-protocol_whitelist", "file,pipe"]
MAX_SECONDS = 600          # these checks are for short-form video
SCALE_W = 270              # frames are measured at this width, so thresholds mean the same at any size
THUMB = (36, 64)           # first/last frame comparison (width, height)
GAP_SECONDS = 0.5          # how far back a moment is compared, to tell slow movement from a held picture
RATES = (8.0, 24.0)        # slowest and fastest rate at which the picture is sampled for that comparison
BLOCKS = (12, 20)          # ... in this many small blocks across and down


class MeasureError(RuntimeError):
    """The file cannot be read as a video."""


def _ffmpeg(args: list[str]) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(["ffmpeg", "-hide_banner", "-nostdin", "-nostats", *args], capture_output=True)
    except FileNotFoundError:
        raise MeasureError("ffmpeg was not found on PATH") from None


def _input(path: Path) -> list[str]:
    return [*_LOCAL_ONLY, "-i", str(Path(path).resolve())]


def info(path: Path) -> dict:
    """Duration, shape, frame rate and codecs, as the clip is displayed (rotation applied)."""
    path = Path(path)
    if not path.is_file():
        raise MeasureError(f"{path.name}: no such file")
    with path.open("rb") as handle:
        if handle.read(64).lstrip().startswith(b"<"):
            raise MeasureError(f"{path.name}: this is a web page or text, not a video (a failed download?)")
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", *_LOCAL_ONLY, "-print_format", "json", "-show_streams", "-show_format",
             str(path.resolve())],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
    except FileNotFoundError:
        raise MeasureError("ffprobe was not found on PATH") from None
    if result.returncode != 0:
        raise MeasureError(f"{path.name}: not a readable video ({result.stderr.strip()[-200:]})")
    data = json.loads(result.stdout)
    container = data.get("format", {}).get("format_name", "")
    if container not in _CONTAINERS:
        raise MeasureError(f"{path.name}: unsupported container {container!r} (use MP4, MOV or WebM)")
    video = next((s for s in data["streams"] if s["codec_type"] == "video"
                  and not s.get("disposition", {}).get("attached_pic")), None)
    if video is None:
        raise MeasureError(f"{path.name}: it has no video stream")
    audio = next((s for s in data["streams"] if s["codec_type"] == "audio"), None)
    width, height = int(video.get("width") or 0), int(video.get("height") or 0)
    rotation = 0
    for side in video.get("side_data_list") or []:
        rotation = int(side.get("rotation", rotation) or 0)
    if abs(rotation) % 180 == 90:
        width, height = height, width
    duration = float(data["format"].get("duration") or video.get("duration") or 0.0)
    if duration > MAX_SECONDS:
        raise MeasureError(f"{path.name}: {duration:.0f}s is too long (limit {MAX_SECONDS}s)")
    def seconds(stream: dict | None) -> float | None:
        try:
            return float(stream["duration"])
        except (TypeError, KeyError, ValueError):
            return None

    num, _, den = str(video.get("avg_frame_rate") or "0/1").partition("/")
    fps = float(num) / float(den) if den and float(den) else 0.0
    return {
        "duration": duration, "width": width, "height": height, "fps": round(fps, 3),
        "video_codec": video.get("codec_name"), "audio_codec": audio.get("codec_name") if audio else None,
        "has_audio": audio is not None, "video_seconds": seconds(video), "audio_seconds": seconds(audio),
    }


_FRAME = re.compile(r"^frame:\d+\s+pts:\S+\s+pts_time:(\S+)")
_KEYS = {
    "lavfi.signalstats.YAVG": "luma", "lavfi.signalstats.YLOW": "low", "lavfi.signalstats.YHIGH": "high",
    "lavfi.signalstats.YMIN": "min", "lavfi.signalstats.YMAX": "max",
    "lavfi.signalstats.UMIN": "umin", "lavfi.signalstats.UMAX": "umax",
    "lavfi.signalstats.VMIN": "vmin", "lavfi.signalstats.VMAX": "vmax",
    "lavfi.signalstats.YDIF": "motion", "lavfi.signalstats.SATAVG": "sat", "lavfi.scd.score": "change",
    "lavfi.blur": "blur", "lavfi.cropdetect.w": "crop_w", "lavfi.cropdetect.h": "crop_h",
    "lavfi.cropdetect.x": "crop_x", "lavfi.cropdetect.y": "crop_y",
}


def _number(text: str) -> float | None:
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def parse_frames(text: str) -> list[dict]:
    """The `metadata=print` output of the video pass, one dict per frame."""
    frames: list[dict] = []
    for line in text.splitlines():
        match = _FRAME.match(line)
        if match:
            frames.append({"t": _number(match.group(1)) or 0.0, "luma": None, "low": None, "high": None,
                           "min": None, "max": None, "umin": None, "umax": None, "vmin": None, "vmax": None,
                           "motion": 0.0, "sat": None, "change": 0.0, "blur": None,
                           "crop_w": None, "crop_h": None, "crop_x": None, "crop_y": None})
        elif frames:
            key, sep, value = line.partition("=")
            if sep and key in _KEYS:
                number = _number(value)
                if number is not None:
                    frames[-1][_KEYS[key]] = number
    return frames


def frames(path: Path) -> tuple[list[dict], str]:
    """(per-frame measures, decoder complaints)."""
    # cropdetect runs first, on the full picture; reset=0 keeps the union of everything that was not black.
    chain = ("format=yuv420p,cropdetect=limit=24:round=2:reset=0,"
             f"scale={SCALE_W}:-2,signalstats,scdet=t=100,blurdetect,metadata=mode=print:file=-")
    result = _ffmpeg(["-loglevel", "error", *_input(path), "-map", "0:V:0", "-vf", chain, "-f", "null", "-"])
    parsed = parse_frames(result.stdout.decode("utf-8", "replace"))
    errors = result.stderr.decode("utf-8", "replace").strip()
    if not parsed:
        raise MeasureError(f"{Path(path).name}: no frames could be decoded ({errors[-200:]})")
    return parsed, errors


def sample_rate(seen: list[dict]) -> float:
    """How many times a second to look at the picture: the clip's own frame rate, within RATES."""
    steps = [b["t"] - a["t"] for a, b in zip(seen, seen[1:]) if b["t"] > a["t"]]
    step = statistics.median(steps) if steps else 1 / RATES[1]
    return round(min(max(1 / step, RATES[0]), RATES[1]), 3)


def differences(path: Path, rate: float) -> list[tuple[float, list[float]]]:
    """How much the picture has changed, at `rate` moments a second of screen time.

    For each moment: (floor, back). back[k-1] is the biggest change, in any small block and in brightness or
    color, since k moments earlier, for k up to half a second. floor is how much a typical block changed since
    the moment before, which in a picture that stands still is only grain or noise.

    Sampling by screen time means that a frame which stays up for long (a variable frame rate) counts for as
    long as it is seen. A whole-frame average cannot tell a held picture with fresh grain (small change
    everywhere) from a still shot where only the mouth moves (big change in one place). The blocks can.
    """
    lags = max(round(rate * GAP_SECONDS), 1)
    across, down = BLOCKS
    clock = f"setpts=N/({rate}*TB)"
    # The last frame is repeated `lags` times, so that even a very short clip has something at every distance.
    graph = [f"[0:V:0]fps={rate},tpad=stop={lags}:stop_mode=clone,{clock},scale=192:320,format=yuv420p,"
             f"split={lags * 2}" + "".join(f"[now{k}][old{k}]" for k in range(1, lags + 1))]
    for k in range(1, lags + 1):
        graph.append(f"[now{k}]trim=start_frame={k},{clock}[late{k}];"
                     f"[late{k}][old{k}]blend=all_mode=difference:shortest=1,format=yuv420p16le,"
                     f"scale={across}:{down}:flags=area,tpad=start={k}[back{k}]")
    stack = "".join(f"[back{k}]" for k in range(1, lags + 1))
    graph.append(stack + (f"vstack=inputs={lags}" if lags > 1 else "null") + "[out]")
    result = _ffmpeg(["-loglevel", "error", *_input(path), "-filter_complex", ";".join(graph), "-map", "[out]",
                      "-r", str(rate), "-f", "rawvideo", "-pix_fmt", "yuv420p16le", "-"])
    if result.returncode != 0:
        raise MeasureError(f"{Path(path).name}: the picture could not be compared "
                           f"({result.stderr.decode('utf-8', 'replace').strip()[-200:]})")
    values = array("H")
    values.frombytes(result.stdout[: len(result.stdout) // 2 * 2])
    if sys.byteorder == "big":
        values.byteswap()
    # One picture per moment: the brightness grids for every distance stacked, then both color grids.
    luma, chroma = across * down, across * down // 4
    size = lags * (luma + 2 * chroma)
    moments = []
    for start in range(0, len(values) - size + 1, size):
        colors = start + lags * luma
        back = []
        for k in range(lags):
            grids = [values[start + k * luma:start + (k + 1) * luma]]
            for plane in (0, 1):
                at = colors + (plane * lags + k) * chroma
                grids.append(values[at:at + chroma])
            back.append(max(max(grid) for grid in grids) / 256)
        moments.append((statistics.median(values[start:start + luma]) / 256, back))
    return moments[:max(len(moments) - lags, 0)]        # without the repeats of the last frame


_SILENCE = re.compile(r"silence_(start|end):\s*(-?[\d.]+)")


def parse_audio(log: str, duration: float) -> dict:
    """silencedetect, ebur128 and volumedetect output of the audio pass."""
    silences: list[list[float]] = []
    for kind, value in _SILENCE.findall(log):
        if kind == "start":
            silences.append([max(float(value), 0.0), duration])   # open until an end is reported
        elif silences:
            silences[-1][1] = float(value)
    summary = log[log.rfind("Summary:"):] if "Summary:" in log else ""
    integrated = re.search(r"\bI:\s*(-?[\d.]+|-inf)\s*LUFS", summary)
    true_peak = re.search(r"True peak:\s*\n\s*Peak:\s*(-?[\d.]+|-inf)\s*dBFS", summary)
    loudest = re.search(r"max_volume:\s*(-?[\d.]+|-inf)\s*dB", log)

    def db(match) -> float | None:
        return float(match.group(1)) if match and match.group(1) != "-inf" else None

    return {
        "silences": [(round(a, 3), round(b, 3)) for a, b in silences],
        "lufs": db(integrated), "true_peak_db": db(true_peak), "max_db": db(loudest),
    }


def audio(path: Path, duration: float) -> dict:
    chain = "silencedetect=noise=-45dB:d=0.3,ebur128=peak=true:framelog=quiet,volumedetect"
    result = _ffmpeg([*_input(path), "-map", "0:a:0", "-af", chain, "-f", "null", "-"])
    log = result.stderr.decode("utf-8", "replace")
    if result.returncode != 0:
        raise MeasureError(f"{Path(path).name}: the audio could not be decoded ({log.strip()[-200:]})")
    return parse_audio(log, duration)


def edge_frames(path: Path, duration: float) -> tuple[bytes, bytes]:
    """The first and the last frame as tiny color images, for judging whether the clip loops."""
    width, height = THUMB
    size = width * height * 3
    shrink = ["-vf", f"scale={width}:{height}:flags=area,format=rgb24", "-f", "rawvideo", "-"]
    first = _ffmpeg(["-loglevel", "error", *_input(path), "-map", "0:V:0", "-frames:v", "1", *shrink]).stdout[:size]
    start = max(duration - 1.0, 0.0)
    tail = _ffmpeg(["-loglevel", "error", "-ss", f"{start:.3f}", *_input(path), "-map", "0:V:0", *shrink]).stdout
    last = tail[len(tail) // size * size - size:len(tail) // size * size] if len(tail) >= size else b""
    return first, last


def measure(path: Path) -> dict:
    """Everything the free checks need, measured once."""
    meta = info(path)
    seen, errors = frames(path)
    rate = sample_rate(seen)
    first, last = edge_frames(path, meta["duration"])
    return {
        "info": meta, "frames": seen, "decode_errors": errors, "first": first, "last": last,
        "rate": rate, "start": seen[0]["t"], "moments": differences(path, rate),
        "audio": audio(path, meta["duration"]) if meta["has_audio"] else None,
    }

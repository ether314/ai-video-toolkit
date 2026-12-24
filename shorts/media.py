"""One finished (or candidate) video, measured lazily. Checks and fixes share what is decoded here.

    media = Media("edit.mp4", platform="tiktok")
    media.video.width, media.duration
    times, frames = media.frames(fps=4, width=270)     # BGR uint8, shape (n, h, 270, 3)
    sound = media.samples()                            # float32, shape (n, channels), 48 kHz
    faces = media.cached("faces", lambda: find_faces(media))

`meta` is what is known about the video beyond its pixels: <name>.meta.json beside it (title, caption, hashtags,
format, ai_generated, timeline), or what the caller passes in.
"""
from __future__ import annotations

import json
import math
import subprocess
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

from shorts import platforms
from vlogkit.media import need_ffmpeg

SAMPLE_RATE = 48000


@dataclass(frozen=True)
class VideoInfo:
    width: int              # as shown: rotation applied
    height: int
    fps: float
    codec: str
    profile: str
    pix_fmt: str
    color_transfer: str
    bit_rate: int           # 0 when the file does not say


@dataclass(frozen=True)
class AudioInfo:
    codec: str
    sample_rate: int
    channels: int
    bit_rate: int


def _rate(text: str) -> float:
    top, _, bottom = (text or "0/0").partition("/")
    return float(top) / float(bottom or 1) if float(bottom or 1) else 0.0


class Media:
    def __init__(self, path: str | Path, platform: str = "default", meta: dict | None = None):
        need_ffmpeg()
        self.path = Path(path).resolve()
        if not self.path.is_file():
            raise FileNotFoundError(f"No such file: {path}")
        self.spec = platforms.load(platform)
        self._meta = meta
        self._cache: dict = {}

    @cached_property
    def meta(self) -> dict:
        if self._meta is not None:
            return self._meta
        sidecar = self.path.with_suffix(".meta.json")
        return json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.is_file() else {}

    @cached_property
    def probe(self) -> dict:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_format", str(self.path)],
            capture_output=True, encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL,
        )
        if out.returncode != 0:
            raise ValueError(f"not a media file: {self.path.name}: {out.stderr.strip()[-300:]}")
        return json.loads(out.stdout)

    def _stream(self, kind: str) -> dict | None:
        return next((s for s in self.probe.get("streams", []) if s.get("codec_type") == kind
                     and not s.get("disposition", {}).get("attached_pic")), None)

    @cached_property
    def video(self) -> VideoInfo | None:
        stream = self._stream("video")
        if not stream:
            return None
        width, height = int(stream["width"]), int(stream["height"])
        rotation = next((d["rotation"] for d in stream.get("side_data_list", []) if "rotation" in d),
                        stream.get("tags", {}).get("rotate", 0))
        if round(float(rotation)) % 180 == 90:
            width, height = height, width
        fps = _rate(stream.get("avg_frame_rate")) or _rate(stream.get("r_frame_rate"))
        return VideoInfo(width, height, fps, stream.get("codec_name", ""), str(stream.get("profile", "")),
                         stream.get("pix_fmt", ""), stream.get("color_transfer", ""), int(stream.get("bit_rate", 0) or 0))

    @cached_property
    def audio(self) -> AudioInfo | None:
        stream = self._stream("audio")
        if not stream:
            return None
        return AudioInfo(stream.get("codec_name", ""), int(stream.get("sample_rate", 0) or 0),
                         int(stream.get("channels", 0) or 0), int(stream.get("bit_rate", 0) or 0))

    @cached_property
    def duration(self) -> float:
        return float(self.probe.get("format", {}).get("duration", 0.0) or 0.0)

    def cached(self, key, make):
        if key not in self._cache:
            self._cache[key] = make()
        return self._cache[key]

    def _decode(self, args: list[str]) -> bytes:
        out = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", *args], capture_output=True)
        if out.returncode != 0:
            raise RuntimeError(f"ffmpeg failed: {out.stderr.decode(errors='replace').strip()[-400:]}")
        return out.stdout

    def frames(self, fps: float = 4.0, width: int = 270):
        """(times in seconds, frames) sampled evenly; fps=0 means every frame the file has."""
        def make():
            import numpy as np

            info = self.video
            if info is None:
                return np.zeros(0), np.zeros((0, 0, 0, 3), np.uint8)
            height = max(2, int(math.floor(info.height * width / info.width / 2 + 0.5)) * 2)
            rate = fps or info.fps or 30.0
            filters = f"scale={width}:{height}:flags=area" if not fps else f"fps={fps},scale={width}:{height}:flags=area"
            raw = self._decode(["-i", str(self.path), "-map", "0:v:0", "-vf", filters, "-fps_mode", "passthrough",
                                "-f", "rawvideo", "-pix_fmt", "bgr24", "-"])
            count = len(raw) // (width * height * 3)
            data = np.frombuffer(raw[: count * width * height * 3], np.uint8).reshape(count, height, width, 3)
            return np.arange(count) / rate, data
        return self.cached(("frames", fps, width), make)

    def samples(self, sample_rate: int = SAMPLE_RATE):
        """The first audio stream as float32 (n, channels), mono or stereo; empty when there is none."""
        def make():
            import numpy as np

            if self.audio is None:
                return np.zeros((0, 1), np.float32)
            channels = 1 if self.audio.channels == 1 else 2
            raw = self._decode(["-i", str(self.path), "-map", "0:a:0", "-ac", str(channels), "-ar", str(sample_rate),
                                "-f", "f32le", "-"])
            return np.frombuffer(raw, "<f4").reshape(-1, channels)
        return self.cached(("samples", sample_rate), make)

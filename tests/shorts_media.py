"""Generated test videos for the shorts pipeline: no downloads, no keys. Shared by the shorts tests."""
from __future__ import annotations

import subprocess
from pathlib import Path


def ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", *args], check=True, stdin=subprocess.DEVNULL)


def make_video(path: Path, *, picture: str = "testsrc2", size: str = "1080x1920", seconds: float = 8.0,
               fps: int = 30, sound: str | None = "sine=frequency=440", gain_db: float = 7.0) -> Path:
    """`picture` is an lavfi source ("testsrc2", "color=c=black"), `sound` an lavfi audio source or None.
    The default tone at the default gain measures about -14 LUFS, so the default video passes the checks."""
    joiner = ":" if "=" in picture else "="
    args = ["-f", "lavfi", "-i", f"{picture}{joiner}size={size}:rate={fps}"]
    if sound:
        args += ["-f", "lavfi", "-i", f"{sound}:sample_rate=48000"]
    args += ["-t", str(seconds), "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p"]
    if sound:
        args += ["-af", f"volume={gain_db}dB", "-c:a", "aac", "-ac", "2"]
    ffmpeg(*args, str(path))
    return path


def join(path: Path, parts: list[Path]) -> Path:
    """The parts one after another (same size, rate and streams)."""
    inputs = [arg for part in parts for arg in ("-i", str(part))]
    streams = "".join(f"[{i}:v][{i}:a]" for i in range(len(parts)))
    ffmpeg(*inputs, "-filter_complex", f"{streams}concat=n={len(parts)}:v=1:a=1[v][a]", "-map", "[v]", "-map", "[a]",
           "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", str(path))
    return path

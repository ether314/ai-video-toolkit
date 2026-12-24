"""Draws a Timeline to a finished video.

    from shorts.render import render
    render(timeline, "out/video.mp4")              # also writes out/video.meta.json
    render(timeline, "out/draft.mp4", draft=True)  # half size and quicker, to look at

The file is H.264 High, yuv420p, BT.709, with stereo AAC at 48 kHz mastered toward a target of -14 LUFS (when
the peaks leave no room for that, the warnings say where it ended up), and the index at the front (faststart). A timeline with no tracks gets a silent track. Frames go to the encoder one at a time, so the
length of the video does not set how much memory the picture needs.

The picture is in draw.py and the sound in sound.py; their docstrings say what each setting of a Clip, a Text
and a Track does. <name>.meta.json is timeline.meta plus "timeline" (the plan that was drawn), "draft" when it
is one, and "render_warnings" when something in the plan could not be used or did not come out as asked.
"""
from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

from shorts import platforms
from shorts.render import draw, sound
from shorts.timeline import Timeline
from vlogkit.media import need_ffmpeg

__all__ = ["render"]

_COLOR = ("scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,"
          "setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709")


def _problems(timeline: Timeline) -> list[str]:
    problems = timeline.validate()
    for i, clip in enumerate(timeline.clips):
        x, y, width, height = clip.region
        if not (0 <= x < 1 and 0 <= y < 1 and 0 < width <= 1 - x + 1e-6 and 0 < height <= 1 - y + 1e-6):
            problems.append(f"clip {i}: region outside the frame")
    for i, track in enumerate(timeline.tracks):
        if track.source_in < 0 or (track.duration is not None and track.duration <= 0):
            problems.append(f"track {i}: bad timing")
    if timeline.fps <= 0 or timeline.width < 4 or timeline.height < 4:
        problems.append("bad frame size or rate")
    elif timeline.clips and round(timeline.duration * timeline.fps) < 1:
        problems.append("shorter than one frame")
    return problems


def _encoder(out: Path, mix: Path, width: int, height: int, fps: float, draft: bool, errors) -> subprocess.Popen:
    preset, crf, rate, buffer = ("veryfast", 26, "6M", "12M") if draft else ("medium", 19, "16M", "32M")
    return subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y",
         "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "pipe:0",
         "-i", str(mix), "-map", "0:v:0", "-map", "1:a:0", "-vf", _COLOR,
         "-c:v", "libx264", "-profile:v", "high", "-preset", preset, "-crf", str(crf),
         "-maxrate", rate, "-bufsize", buffer,
         "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
         "-c:a", "aac", "-b:a", "192k", "-ar", str(sound.RATE), "-ac", "2",
         "-movflags", "+faststart", "-f", "mp4", str(out)],
        stdin=subprocess.PIPE, stderr=errors)


def render(timeline: Timeline, out: str | Path, *, draft: bool = False) -> Path:
    """Draw `timeline` into the MP4 `out` and write its .meta.json beside it. Raises ValueError for a plan that
    cannot be drawn and RuntimeError when ffmpeg fails or a source is damaged; either way an earlier `out` and its
    .meta.json are left as they were."""
    need_ffmpeg()
    problems = _problems(timeline)
    if problems:
        raise ValueError("this timeline cannot be drawn: " + "; ".join(problems))
    out = Path(out).resolve()
    if out in {Path(item.src).resolve() for item in (*timeline.clips, *timeline.tracks)}:
        raise ValueError(f"{out.name} is one of the sources; write the video somewhere else")
    scale = 0.5 if draft else 1.0
    width, height = (max(2, int(round(side * scale / 2)) * 2) for side in (timeline.width, timeline.height))
    try:
        spec = platforms.load(timeline.meta.get("platform") or "default")
    except KeyError as error:
        raise ValueError(f"this timeline cannot be drawn: {error.args[0]}") from error
    warnings: list[str] = []
    picture = draw.Picture(timeline, width, height, spec.get("safe_zone", "strict", [120, 270, 940, 1248]), warnings)

    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".render-", dir=out.parent) as work, tempfile.TemporaryFile() as errors:
        mix = sound.save(sound.mix(timeline, picture.frames / timeline.fps, warnings), Path(work) / "mix.wav")
        part = Path(work) / "video.mp4"
        encoder = _encoder(part, mix, width, height, timeline.fps, draft, errors)
        try:
            try:
                for number in range(picture.frames):
                    encoder.stdin.write(picture.frame(number).data)
                encoder.stdin.close()
            except BrokenPipeError:
                pass                                      # the encoder stopped early: its message says why
            if encoder.wait() != 0:
                errors.seek(0)
                raise RuntimeError(f"ffmpeg failed: {errors.read().decode(errors='replace').strip()[-600:]}")
        finally:
            picture.close()
            if encoder.poll() is None:
                encoder.kill()
                encoder.wait()
            if not encoder.stdin.closed:
                try:
                    encoder.stdin.close()
                except BrokenPipeError:
                    pass

        meta = {**timeline.meta, "timeline": {k: v for k, v in timeline.to_dict().items() if k != "meta"}}
        meta.pop("draft", None)
        meta.pop("render_warnings", None)
        if draft:
            meta["draft"] = True
        if warnings:
            meta["render_warnings"] = warnings
        sidecar = Path(work) / "video.meta.json"
        try:                                                  # before anything old is replaced
            sidecar.write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
        except (TypeError, ValueError) as error:
            raise ValueError(f"the timeline's meta cannot be written as JSON: {error}") from error
        part.replace(out)
        sidecar.replace(out.with_suffix(".meta.json"))
    return out

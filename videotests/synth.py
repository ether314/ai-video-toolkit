"""Clips with one known defect each, made by ffmpeg, so every check can be shown to work.

`good` passes everything; each other clip is `good` with one thing wrong.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

SECONDS = 6
SIZE = "720x1280"
# A picture that moves all over and comes back to its first frame after SECONDS.
_PICTURE = f"testsrc2=size={SIZE}:rate=24:duration={SECONDS}"
_MOVING = f"crop=640:1136:x='40+40*sin(2*PI*t/{SECONDS})':y='72+72*sin(2*PI*t/{SECONDS})',scale={SIZE},setsar=1"
_LOOP = f"split[a][b];[b]trim=end_frame=1,loop=loop=11:size=1,setpts=N/24/TB[first];[a]trim=end={SECONDS - 0.5},setpts=PTS-STARTPTS[body];[body][first]concat=n=2:v=1"
_TONE = f"sine=frequency=330:sample_rate=48000:duration={SECONDS}"


def _video_filter(extra: str = "") -> str:
    return f"{_MOVING},{_LOOP}" + (f",{extra}" if extra else "")


# name -> (video filter after the moving picture, audio filter, the check it must trip)
DEFECTS: dict[str, tuple[str, str, str | None]] = {
    "good": ("", "volume=2.5", None),
    "frozen": ("select='lt(t,2)+gt(t,3.6)',setpts=PTS-STARTPTS,fps=24", "volume=2.5", "frozen"),
    # held picture with fresh grain: frame-to-frame differencing alone does not see this one
    "grainy_hold": ("split[c][d];[c][d]freezeframes=first=48:last=83:replace=48,noise=alls=10:allf=t:enable='between(t,2,3.5)'",
                    "volume=2.5", "frozen"),
    "bars": ("crop=720:960:0:160,pad=720:1280:0:160:black", "volume=2.5", "bars"),
    "short_sound": ("", "volume=2.5,atrim=end=4.5", "av_length"),
    "black": ("drawbox=color=black:t=fill:enable='between(t,2,2.6)'", "volume=2.5", "blank"),
    "flicker": ("eq=brightness=0.2:enable='between(t,2,3.5)*eq(mod(n,2),0)':eval=frame", "volume=2.5", "flicker"),
    "cut": ("negate=enable='between(t,3,4)'", "volume=2.5", "cuts"),
    "blurry": ("gblur=sigma=9:enable='between(t,2,3.5)'", "volume=2.5", "sharpness"),
    "silent": ("", "volume=0", "audio"),
    "dead_air": ("", "volume=2.5,volume=0:enable='between(t,1,5.5)'", "dead_air"),
    "quiet": ("", "volume=0.25", "loudness"),
    "slow_start": ("", "volume=2.5,volume=0:enable='lt(t,1.8)'", "opening_sound"),
}


def make(name: str, folder: Path) -> Path:
    video_filter, audio_filter, _ = DEFECTS[name]
    out = Path(folder) / f"{name}.mp4"
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", _PICTURE,
         "-f", "lavfi", "-i", _TONE, "-filter_complex", f"[0:v]{_video_filter(video_filter)}[v];[1:a]{audio_filter}[a]",
         "-map", "[v]", "-map", "[a]", "-t", str(SECONDS), "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
         "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", str(out)],
        check=True,
    )
    return out


def spec(name: str) -> dict:
    """What every synthetic clip was meant to be."""
    return {"expect_audio": True, "aspect": "9:16", "duration": SECONDS, "single_take": True, "loop": True}

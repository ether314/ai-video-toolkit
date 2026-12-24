"""Clips with one known defect each, made by ffmpeg, so every check can be shown to work.

`good` passes everything; each other defect is `good` with one thing wrong. Lookalikes must pass too.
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
    "grainy_hold": ("split[c][d];[c][d]freezeframes=first=48:last=83:replace=48,noise=alls=20:allf=t:enable='between(t,2,3.5)'",
                    "volume=2.5", "frozen"),
    "bars": ("crop=720:960:0:160,pad=720:1280:0:160:black", "volume=2.5", "bars"),
    "short_sound": ("", "volume=2.5,atrim=end=4.5", "av_length"),
    "black": ("drawbox=color=black:t=fill:enable='between(t,2,2.6)'", "volume=2.5", "blank"),
    # a white dropout with a caption still on top of it
    "white_captioned": ("drawbox=color=white:t=fill:enable='between(t,2,2.6)',drawbox=x=160:y=900:w=400:h=60:color=black:t=fill",
                        "volume=2.5", "blank"),
    "flicker": ("eq=brightness=0.2:enable='between(t,2,3.5)*eq(mod(n,2),0)':eval=frame", "volume=2.5", "flicker"),
    "cut": ("negate=enable='between(t,3,4)'", "volume=2.5", "cuts"),
    "blurry": ("gblur=sigma=9:enable='between(t,2,3.5)'", "volume=2.5", "sharpness"),
    "silent": ("", "volume=0", "audio"),
    "dead_air": ("", "volume=2.5,volume=0:enable='between(t,1,5.5)'", "dead_air"),
    "quiet": ("", "volume=0.25", "loudness"),
    "slow_start": ("", "volume=2.5,volume=0:enable='lt(t,1.8)'", "opening_sound"),
}


# clips whose fault only shows when encoded a certain way: name -> extra encoder settings
ENCODING = {"held_still": ["-g", "12", "-crf", "28"]}

_FRAMES = SECONDS * 24
_MOUTH = "drawbox=x=320:y={y}:w=80:h={h}:color=0x441111:t=fill:enable='{when}(mod(t,0.3),0.15)'"
# Good clips that a cruder check once called broken: name -> (picture source, video filter)
LOOKALIKES: dict[str, tuple[str, str]] = {
    # a smooth 4 pixels a second: every step is tiny, so frame to frame it looks held
    "slow_pan": ("mandelbrot=size=820x1280:rate=24",
                 f"trim=end_frame=1,loop=loop={_FRAMES - 1}:size=1,setpts=N/24/TB,perspective=eval=frame:"
                 "x0='4*on/24':y0=0:x1='W+4*on/24':y1=0:x2='4*on/24':y2=H:x3='W+4*on/24':y3=H,"
                 f"crop={SIZE.replace('x', ':')}:0:0,setsar=1"),
    "talking_head": (f"color=c=0x8899aa:size={SIZE}:rate=24:duration={SECONDS}",
                     "drawbox=x=200:y=380:w=320:h=420:color=0xc99a7a:t=fill,"
                     "drawbox=x=200:y=300:w=320:h=90:color=0x3b2a1f:t=fill,"
                     "drawbox=x=260:y=500:w=50:h=24:color=0x222222:t=fill,"
                     "drawbox=x=410:y=500:w=50:h=24:color=0x222222:t=fill,"
                     + _MOUTH.format(y=680, h=16, when="lt") + "," + _MOUTH.format(y=670, h=42, when="gte")),
}
# A lookalike with one thing wrong: name -> (the lookalike, filter added to its picture, the check it must trip)
SPOILED = {
    # a short hold inside slow motion, where the frames on both sides of it are nearly the same picture
    "frozen_pan": ("slow_pan", "split[c][d];[c][d]freezeframes=first=48:last=65:replace=48", "frozen"),
    # one still for the whole clip: with keyframes every half second it looks to be creeping
    "held_still": ("slow_pan", f"trim=end_frame=1,loop=loop={_FRAMES - 1}:size=1,setpts=N/24/TB", "frozen"),
}
NAMES = [*DEFECTS, *SPOILED, *LOOKALIKES]


def target(name: str) -> str | None:
    """The check a clip must trip, or None for a clip that nothing may flag."""
    return DEFECTS[name][2] if name in DEFECTS else SPOILED[name][2] if name in SPOILED else None


def make(name: str, folder: Path) -> Path:
    if name in LOOKALIKES or name in SPOILED:
        lookalike, added = SPOILED[name][:2] if name in SPOILED else (name, "")
        picture, chain = LOOKALIKES[lookalike]
        chain += f",{added}" if added else ""
        audio_filter = "volume=2.5"
    else:
        video_filter, audio_filter, _ = DEFECTS[name]
        picture, chain = _PICTURE, _video_filter(video_filter)
    out = Path(folder) / f"{name}.mp4"
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", picture,
         "-f", "lavfi", "-i", _TONE, "-filter_complex", f"[0:v]{chain}[v];[1:a]{audio_filter}[a]",
         "-map", "[v]", "-map", "[a]", "-t", str(SECONDS), "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
         *ENCODING.get(name, []), "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", str(out)],
        check=True,
    )
    return out


def spec(name: str) -> dict:
    """What a synthetic clip was meant to be. Only the moving test picture is made to loop."""
    return {"expect_audio": True, "aspect": "9:16", "duration": SECONDS, "single_take": True,
            "loop": name in DEFECTS}

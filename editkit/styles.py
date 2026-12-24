"""Edit presets: how often to cut, how each shot moves and how it is colored. Tune these to taste.

Shot lengths are counted in beats, so a preset works with a song of any tempo.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Style:
    about: str
    intro_beats: int                          # beats per shot before the drop
    drop_beats: tuple[int, ...]               # repeating shot lengths after it (add up to whole bars of 4)
    drop_at: float                            # where the drop lands, as a fraction of the edit
    intro_speed: tuple[float, ...] = (1.0,)   # playback speed across a shot; several values make a ramp
    drop_speed: tuple[float, ...] = (1.0,)
    zoom: float = 0.06                        # slow push over a shot
    punch: float = 0.0                        # extra zoom on a cut that snaps back
    shake: float = 0.0                        # camera shake on bar starts, pixels at 1080 wide
    flash: str = "none"                       # white flash: "none", "drop" or "bar"
    rgb: float = 0.0                          # color fringe on a cut, pixels at 1080 wide
    grade: str = "none"                       # see effects.GRADES
    grain: float = 0.0
    vignette: float = 0.0
    bloom: float = 0.0
    letterbox: float = 0.0                    # height of each black bar, as a fraction of the frame
    dip: float = 0.0                          # seconds faded to black either side of a cut
    muffle: bool = False                      # low-pass the music until the drop
    sfx: bool = False                         # riser into the drop and an impact on it
    snow: float = 0.0                         # falling snow over the picture, 1 is a steady fall


STYLES: dict[str, Style] = {
    "phonk": Style(
        "Dark car and gym edit: slow build, then hard cuts, punch zooms, shake and flashes",
        intro_beats=4, drop_beats=(2, 1, 1), drop_at=0.3, intro_speed=(0.6,), drop_speed=(2.2, 0.8, 0.8),
        zoom=0.07, punch=0.10, shake=24, flash="bar", rgb=12, grade="crimson", grain=7, vignette=0.35,
        bloom=0.2, muffle=True, sfx=True),
    "velocity": Style(
        "Speed ramps: each shot rushes in, hangs in slow motion, rushes into the next cut",
        intro_beats=4, drop_beats=(2,), drop_at=0.25, intro_speed=(1.7, 0.7, 1.7), drop_speed=(2.8, 0.3, 0.3, 1.6),
        zoom=0.05, punch=0.08, shake=8, flash="drop", rgb=7, grade="teal_orange", grain=4, vignette=0.3, sfx=True),
    "cinematic": Style(
        "Travel film: long slow-motion shots, letterbox, film grain, soft fades",
        intro_beats=8, drop_beats=(4,), drop_at=0.4, intro_speed=(0.6,), drop_speed=(0.7,),
        zoom=0.10, grade="teal_orange", grain=6, vignette=0.35, letterbox=0.11, dip=0.12),
    "y2016": Style(
        "The 2016 throwback: warm faded color, glow and grain, flashes on each bar",
        intro_beats=4, drop_beats=(2,), drop_at=0.25, zoom=0.05, punch=0.05, flash="bar",
        grade="faded", grain=11, vignette=0.35, bloom=0.35),
    "festive": Style(
        "Holiday edit: warm glow, falling snow, beat cuts with a bounce and a flash on the drop",
        intro_beats=4, drop_beats=(2,), drop_at=0.25, intro_speed=(0.8,), zoom=0.08, punch=0.08, flash="drop",
        grade="warm", grain=3, vignette=0.25, bloom=0.3, snow=1.0),
    "clean": Style(
        "Plain beat cuts for products and vlogs: a little zoom and color, nothing else",
        intro_beats=4, drop_beats=(2,), drop_at=0.25, zoom=0.06, grade="punchy"),
}


def get(name: str) -> Style:
    if name not in STYLES:
        raise ValueError(f"unknown style {name!r}; choose from: {', '.join(STYLES)}")
    return STYLES[name]

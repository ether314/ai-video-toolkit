"""What beat_montage, seamless_loop and pov_caption share: options, footage, photos and the song's beats.

Not a plugin (the leading underscore keeps the registry away from it).

Beats come from editkit.beats, which needs the packages of requirements-edit.txt. When they will not import, or
nothing can be heard in the song, `Song.skipped` says why: each format then times itself without the beats and
records "skipped: <why>" in its meta, never a beat that was not found.
"""
from __future__ import annotations

import importlib
import math
import warnings
from dataclasses import dataclass
from pathlib import Path

from shorts.media import Media
from shorts.timeline import FITS

FPS = 30
MOVES = ("zoom_in", "pan_right", "zoom_out", "pan_left", "pan_up", "pan_down")
ZOOMS = ("zoom_in", "zoom_out")        # for a picture shown whole: a pan would push its sides out of the frame
WIDEST_COVER = 0.8                     # a picture wider than this (width / height) loses too much to a 9:16 crop


def on_frame(seconds: float) -> float:
    return round(round(seconds * FPS) / FPS, 4)


def number(options: dict, key: str) -> float | None:
    value = options.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value < math.inf:
        raise ValueError(f"{key} must be a positive number, not {value!r}")
    return float(value)


def lines(options: dict, most: int = 2) -> list[str]:
    """options["text"] split at "|" or newlines, else the title; empty when neither is given."""
    value = str(options.get("text") or options.get("title") or "")
    found = [" ".join(line.split()) for line in value.replace("\n", "|").split("|")]
    found = [line for line in found if line]
    if len(found) > most:
        raise ValueError(f"give at most {most} lines of text with | between them, not {len(found)}")
    return found


@dataclass
class Footage:
    """One video or picture as a clip draws it."""
    path: str
    still: bool
    width: int = 0               # 0 when a picture cannot be read here (the renderer may still, through ffmpeg)
    height: int = 0
    length: float = 0.0          # seconds of picture; 0 for a still
    sound: bool = False

    def fit(self, options: dict) -> str:
        """options["fit"], else "cover" for an upright picture and "blur" (shown whole) for a wide one."""
        wanted = options.get("fit")
        if wanted is not None:
            if wanted not in FITS:
                raise ValueError(f"fit must be one of {', '.join(FITS)}, not {wanted!r}")
            return wanted
        return "cover" if self.height and self.width / self.height <= WIDEST_COVER else "blur"


def footage(asset) -> Footage:
    if asset.kind == "image":
        import cv2
        import numpy as np

        picture = cv2.imdecode(np.fromfile(asset.path, np.uint8), cv2.IMREAD_COLOR)     # applies EXIF rotation
        height, width = picture.shape[:2] if picture is not None else (0, 0)
        return Footage(asset.path, True, width, height)
    media = Media(asset.path)
    info = media.video
    if info is None:
        raise ValueError(f"{Path(asset.path).name} has no picture")
    from shorts.render.draw import _stated_seconds

    stream = next(s for s in media.probe["streams"] if s.get("codec_type") == "video")
    length = _stated_seconds(stream, media)     # as the renderer reads it: the sound may run on after the picture
    if length <= 0:
        raise ValueError(f"{Path(asset.path).name} does not say how long it is")
    return Footage(asset.path, False, info.width, info.height, length, media.audio is not None)


def visuals(assets: list) -> list:
    return [asset for asset in assets if asset.kind in ("video", "image")]


@dataclass
class Song:
    path: str
    length: float
    beats: tuple = ()            # seconds into the file
    drop: float | None = None    # None when the track has no drop to speak of
    skipped: str = ""            # why there are no beats


def song(assets: list, seed: int) -> Song | None:
    """The sound file this seed uses, with its beats and drop; None when there is none."""
    songs = [asset for asset in assets if asset.kind == "audio"]
    if not songs:
        return None
    path = songs[seed % len(songs)].path
    media = Media(path)
    if media.audio is None:
        raise ValueError(f"{Path(path).name} has no sound")
    found = Song(path, media.duration)
    try:
        beats = importlib.import_module("editkit.beats")
    except (ImportError, OSError) as error:        # OSError: soundfile without its library
        found.skipped = f"beat tracking needs requirements-edit.txt ({error})"
    else:
        heard = beats.analyze(media.samples(44100).T, 44100)
        if any(heard.energy) and len(heard.times) > 1:
            found.beats = tuple(heard.times)
            found.drop = heard.times[heard.drop] if heard.drop > 0 else None
        else:
            found.skipped = f"no beats heard in {Path(path).name}"
    if found.skipped:
        warnings.warn(f"not timed to the beat: {found.skipped}")
    return found

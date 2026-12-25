"""What the list formats (countdown, how_to, scale_comparison) share: the lines, the shape and motion of each
picture, the timing and the song. Not a plugin (the leading underscore keeps the registry away from it).

Every file is one item of the list, in the order given (a folder is read by name). A song is optional: it plays
under the whole video, starting over when it is shorter; the changes are not cut to its beats. A video's own sound
is not used.

Which shapes are cropped, the motions and the shortest time an item stays up are guesses about what looks
reasonable; none is measured.
"""
from __future__ import annotations

import math
import random
import re
from itertools import accumulate
from pathlib import Path

from shorts.media import Media
from shorts.timeline import FITS, Clip, Track

PHOTO_MOVES = ("zoom_in", "zoom_out", "pan_up", "pan_down")
# For a picture framed whole. The renderer moves over the framed picture, so a pan would push a wide one's sides far
# out of the frame; a zoom still trims them, by up to about 6.5% each side at its closest.
WHOLE_MOVES = ("zoom_in", "zoom_out")
WIDEST_COVER = 0.8                         # a wider picture (width / height) loses too much to a 9:16 crop
LEAST_S = 1.5
HOOK_S = 1.2                               # how long a hook has the screen before the first item's words
MIN_SONG_S = 2.0


def visuals(assets: list, ident: str, least: int) -> list:
    """The photos and videos, in the order given."""
    found = [asset for asset in assets if asset.kind in ("image", "video")]
    if len(found) < least:
        raise ValueError(f"{ident} needs at least {least} photos or videos, not {len(found)}")
    return found


def lines(options: dict) -> list[str]:
    """options["lines"] (a list) or options["text"], one line each, "|" or newline between them. Empty when
    neither is given."""
    value = options.get("lines")
    if value is None:
        value = options.get("text")
    if value is None:
        return []
    if isinstance(value, str):
        value = re.split(r"[\n|]", value.strip())
    if not isinstance(value, list):
        raise ValueError(f"lines must be a list or text with | between them, not {value!r}")
    found = [" ".join(str(line).split()) for line in value]
    if not all(found):
        raise ValueError("a line is empty")
    return found


def _size(asset) -> tuple[int, int]:
    """Width and height as the picture is shown: the camera's rotation applied."""
    if asset.kind == "image":
        import cv2
        import numpy as np

        picture = cv2.imdecode(np.fromfile(asset.path, np.uint8), cv2.IMREAD_COLOR)     # applies EXIF rotation
        if picture is not None:
            return picture.shape[1], picture.shape[0]
    info = Media(asset.path).video
    if info is None:
        raise ValueError(f"no picture in {Path(asset.path).name}")
    return info.width, info.height


def fit(asset, options: dict) -> str:
    """options["fit"], else "cover" for an upright picture and "blur" (shown whole) for a wider one."""
    wanted = options.get("fit")
    if wanted is not None:
        if wanted not in FITS:
            raise ValueError(f"fit must be one of {', '.join(FITS)}, not {wanted!r}")
        return wanted
    width, height = _size(asset)
    return "cover" if width / height <= WIDEST_COVER else "blur"


def moves(rng: random.Random, shown: list, fits: list[str], lengths: list[float]) -> list[str]:
    """A motion for every item, never the same one twice in a row. A video moves by itself and gets none, unless
    it is shorter than its time, where its last picture is held."""
    chosen: list[str] = []
    for asset, how, length in zip(shown, fits, lengths):
        if asset.kind == "video" and Media(asset.path).duration >= length - 0.05:
            chosen.append("none")
            continue
        last = chosen[-1] if chosen else None
        chosen.append(rng.choice([m for m in (PHOTO_MOVES if how == "cover" else WHOLE_MOVES) if m != last]))
    return chosen


def seconds(options: dict) -> float | None:
    value = options.get("seconds")
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value < math.inf:
        raise ValueError(f"seconds must be a positive number, not {value!r}")
    return float(value)


def scale(options: dict, lengths: list[float], shortest: float) -> float:
    """What to multiply `lengths` by so they add up to options["seconds"]; 1 when that is not given. `shortest` is
    the shortest time anything is up, which may not fall under LEAST_S."""
    total = seconds(options)
    if total is None:
        return 1.0
    factor = total / sum(lengths)
    if shortest * factor < LEAST_S - 1e-9:
        least = math.ceil(sum(lengths) * LEAST_S / shortest * 10 - 1e-6) / 10
        raise ValueError(f"{total:g} s is too short for this list: give at least {least:g} s")
    return factor


def cuts(lengths: list[float]) -> list[float]:
    """Where each item starts, and the end."""
    return [round(at, 4) for at in accumulate(lengths, initial=0.0)]


def clips(shown: list, at: list[float], fits: list[str], motions: list[str], changes: list[str]) -> list[Clip]:
    return [Clip(asset.path, at[i], round(at[i + 1] - at[i], 4), fit=fits[i], motion=motions[i],
                 transition=changes[i]) for i, asset in enumerate(shown)]


def music(assets: list, seed: int, total: float) -> list[Track]:
    """The sound file this seed uses, under the whole video; none when no sound file is given."""
    songs = [asset for asset in assets if asset.kind == "audio"]
    if not songs:
        return []
    path = songs[seed % len(songs)].path
    media = Media(path)
    if media.audio is None:
        raise ValueError(f"{Path(path).name} has no sound")
    if media.duration < MIN_SONG_S:
        raise ValueError(f"the song {Path(path).name} is shorter than {MIN_SONG_S:g} s")
    starts = [i * media.duration for i in range(math.ceil(total / media.duration))]
    return [Track(path, role="music", start=round(start, 4)) for start in starts if total - start > 0.05]

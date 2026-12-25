"""What the still-photo formats share: story lines, photo shape, motion, the song and beat-timed changes.

Not a plugin (the leading underscore keeps the registry away from it).

A song is optional. With one, the changes between slides move to its beats (editkit.beats, which needs the packages
of requirements-edit.txt), and a song shorter than the video starts over. `meta["beat_sync"]` says how many changes
landed on a beat, or "skipped: <why>" when the beats could not be found: the slides are then timed without them,
which is never reported as beat-synced.

Which motion, fit and transition a slide gets are guesses about what looks reasonable; none is measured.
"""
from __future__ import annotations

import importlib
import math
import random
import re
import warnings
from dataclasses import dataclass
from itertools import accumulate
from pathlib import Path

from shorts.media import Media
from shorts.timeline import FITS, Clip, Track

MOVES = ("zoom_in", "pan_right", "zoom_out", "pan_left", "pan_up", "pan_down")
ZOOMS = ("zoom_in", "zoom_out")        # for a photo shown whole: a pan would push its sides out of the frame
WIDEST_COVER = 0.8                     # a photo wider than this (width / height) loses too much to a 9:16 crop
MIN_SONG_S = 2.0


def photos(assets: list) -> list:
    return [asset for asset in assets if asset.kind == "image"]


def story_lines(options: dict) -> list[str]:
    """The words for the slides: options["lines"] (a list) or options["text"], one line each, "|" or newline
    between them. Empty when neither is given."""
    value = options.get("lines")
    if value is None:
        value = options.get("text")
    if value is None:
        return []
    if isinstance(value, str):
        value = re.split(r"[\n|]", value.strip())
    if not isinstance(value, list):
        raise ValueError(f"story lines must be a list or text with | between them, not {value!r}")
    lines = [" ".join(str(line).split()) for line in value]
    if not all(lines):
        raise ValueError("a story line is empty")
    return lines


def size(path: str) -> tuple[int, int]:
    """Width and height of a photo as its EXIF orientation shows it."""
    from PIL import Image

    with Image.open(path) as image:
        width, height = image.size
        turned = image.getexif().get(274) in (5, 6, 7, 8)
    return (height, width) if turned else (width, height)


def fit(path: str, options: dict) -> str:
    """options["fit"], else "cover" for an upright photo and "blur" (shown whole) for a wide one."""
    wanted = options.get("fit")
    if wanted is not None:
        if wanted not in FITS:
            raise ValueError(f"fit must be one of {', '.join(FITS)}, not {wanted!r}")
        return wanted
    width, height = size(path)
    return "cover" if width / height <= WIDEST_COVER else "blur"


def motions(rng: random.Random, fits: list[str]) -> list[str]:
    """A motion for every slide, never the same one twice in a row."""
    chosen: list[str] = []
    for how in fits:
        last = chosen[-1] if chosen else None
        chosen.append(rng.choice([move for move in (MOVES if how == "cover" else ZOOMS) if move != last]))
    return chosen


def seconds(options: dict) -> float | None:
    value = options.get("seconds")
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value < math.inf:
        raise ValueError(f"seconds must be a positive number, not {value!r}")
    return float(value)


def reading_s(line: str) -> float:
    """How long a line of text is left up to be read: longer for more words, 4 s at most. A design guess."""
    return min(4.0, 1.2 + 0.3 * len(line.split()))


def hook_time(hook: str, line: str, span: float) -> float:
    """How long a hook stays when a line follows it within `span` seconds. The two are never up together, as a long
    hook reaches down to where captions go. The hook gets its reading time, or its share of a span too short for
    both."""
    read = reading_s(hook)
    return round(min(read, span * read / (read + reading_s(line))), 4)


def stretched(lengths: list[float], options: dict, least: float) -> list[float]:
    """The slide lengths scaled to add up to options["seconds"], when that is given."""
    total = seconds(options)
    if total is None:
        return lengths
    if total < len(lengths) * least - 1e-9:
        raise ValueError(f"{total:g} s is too short for {len(lengths)} slides: give at least "
                         f"{len(lengths) * least:g} s")
    return [length * total / sum(lengths) for length in lengths]


@dataclass
class Song:
    path: str
    length: float
    beats: tuple = ()            # seconds into the file
    drop: float | None = None
    skipped: str = ""            # why there are no beats

    def beats_from(self, source_in: float, total: float) -> list[float]:
        """The beats as times in a video that starts `source_in` into the song and starts it over when it ends."""
        found, lap = [], 0
        while self.beats and lap * self.length - source_in < total:
            found += [beat + lap * self.length - source_in for beat in self.beats if beat < self.length]
            lap += 1
        return [beat for beat in found if 0 < beat < total]

    def tracks(self, source_in: float, total: float) -> list[Track]:
        out, at = [], 0.0
        while at < total - 0.05:
            # the duration ends a lap where the next one starts, even when the file holds more than it states
            out.append(Track(self.path, role="music", start=round(at, 4), source_in=round(source_in, 4),
                             duration=round(self.length - source_in, 4)))
            at += self.length - source_in
            source_in = 0.0
        return out


def song(assets: list, seed: int) -> Song | None:
    """The sound file this seed uses, with its beats; None when there is none."""
    songs = [asset for asset in assets if asset.kind == "audio"]
    if not songs:
        return None
    path = songs[seed % len(songs)].path
    media = Media(path)
    if media.audio is None:
        raise ValueError(f"{Path(path).name} has no sound")
    if media.duration < MIN_SONG_S:
        raise ValueError(f"the song {Path(path).name} is shorter than {MIN_SONG_S:g} s")
    found = Song(path, media.duration)
    try:
        audio = importlib.import_module("editkit.audio")
        beats = importlib.import_module("editkit.beats")
        heard = beats.analyze(audio.load(Path(path)))
    except (ImportError, OSError) as error:          # OSError: a package without its system library
        found.skipped = f"beat tracking needs requirements-edit.txt ({error})"
    else:
        if any(heard.energy):
            # the length the beats were found in: what a file states can be shorter than what it holds
            found.length, found.beats, found.drop = heard.duration, tuple(heard.times), heard.times[heard.drop]
        else:
            found.skipped = f"no beats heard in {Path(path).name}"
    if found.skipped:
        warnings.warn(f"not cut to the beat: {found.skipped}")
    return found


def cut_times(lengths: list[float], beats: list[float], least: float) -> list[float]:
    """Where each slide starts, and the end. Each change moves to the beat nearest to where the lengths put it, as
    long as every slide keeps `least` seconds. The end stays where the lengths put it."""
    ends = list(accumulate(lengths))
    total, count = ends[-1], len(lengths)
    cuts = [0.0]
    for i, wanted in enumerate(ends[:-1]):
        low = cuts[-1] + least
        high = total - (count - 1 - i) * least
        fits = [beat for beat in beats if low - 1e-6 <= beat <= high + 1e-6]
        cuts.append(min(fits, key=lambda beat: abs(beat - wanted)) if fits else min(max(wanted, low), high))
    cuts.append(total)
    return [round(cut, 4) for cut in cuts]


def beat_note(found: Song, cuts: list[float], beats: list[float]) -> str:
    if found.skipped:
        return f"skipped: {found.skipped}"
    on = sum(any(abs(cut - beat) < 1e-3 for beat in beats) for cut in cuts[1:-1])
    return f"{on} of {len(cuts) - 2} changes on a beat"


def on_the_beat(lengths: list[float], assets: list, seed: int, least: float) -> tuple[list[float], list[Track], dict]:
    """Cut times, music tracks and meta for slides of these lengths, with the song starting on its first beat."""
    found = song(assets, seed)
    if found is None:
        return cut_times(lengths, [], least), [], {}
    total = sum(lengths)
    source_in = found.beats[0] if found.beats else 0.0
    beats = found.beats_from(source_in, total)
    cuts = cut_times(lengths, beats, least)
    return cuts, found.tracks(source_in, cuts[-1]), {"beat_sync": beat_note(found, cuts, beats)}


def clips(paths: list[str], cuts: list[float], fits: list[str], moves: list[str], changes: list[str]) -> list[Clip]:
    return [Clip(path, cuts[i], round(cuts[i + 1] - cuts[i], 4), fit=fits[i], motion=moves[i],
                 transition=changes[i]) for i, path in enumerate(paths)]

"""A year in photos (docs/research/platforms.md section 4, item 16): "2026 in review", a photo on every beat or so.

    python shorts.py make year_recap --assets photos/ song.mp3 --option year=2026

A photo's date is what its EXIF says it was taken, else a date in its name (20260314, 2026-03-14). Never the file's
own time, and never today's: the same files give the same video. When every photo has a date they are shown in that
order, else in the order given. The year is --option year, else the one year the dated photos share; photos dated in
another year are left out.

The story line under each photo is --text ("|" between them) or --option lines, one per photo shown, in the order
shown, and a longer line keeps its photo up longer. Without them it is the month each photo is from, so every photo then needs a date; photos of one month in a
row share one caption.

The first photo carries the title (--title, else "2026 in review"). Under the default title a month's name shows at
once; a title or story lines of your own are shown one after the other, the title first, so that long ones are never
on top of each other, and the first photo stays up long enough for both. At most --option max_photos (15) are shown when there are no lines, spread evenly from the
first to the last. Whatever is left out is named in meta["left_out"] and in a warning.

With a song the changes move to its beats (shorts/formats/_stills.py). --seed picks the motions, the transition
and which song. --option fit=cover|contain|blur overrides how every photo fills the frame.

The timings and the photo limit are design guesses from the research notes, not measurements.
"""
from __future__ import annotations

import random
import re
import warnings
from datetime import datetime
from pathlib import Path

from shorts.formats import _stills, video_format
from shorts.timeline import Text, Timeline

CHANGES = ("cut", "flash", "zoom")
MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December")
MOST_PHOTOS = 15
FIRST_S, EACH_S, LAST_S = 1.5, 1.2, 2.5
LEAST_S = 0.5
_NAMED = re.compile(r"(?<!\d)(20\d\d)([-_.]?)(0[1-9]|1[0-2])\2(0[1-9]|[12]\d|3[01])(?!\d)")


def taken(path: str) -> datetime | None:
    """When the photo was taken, as far as the file or its name says."""
    from PIL import Image

    with Image.open(path) as image:
        exif = image.getexif().get_ifd(0x8769)
    for tag in (36867, 36868):                 # DateTimeOriginal, DateTimeDigitized
        try:
            return datetime.strptime(str(exif.get(tag, "")).strip("\0 "), "%Y:%m:%d %H:%M:%S")
        except ValueError:
            pass
    for year, _, month, day in _NAMED.findall(Path(path).stem):
        try:
            return datetime(int(year), int(month), int(day))
        except ValueError:                     # the 30th of February
            pass
    return None


def _whole(options: dict, key: str, low: int, high: int) -> int | None:
    value = options.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ValueError(f"{key} must be a whole number from {low} to {high}, not {value!r}")
    return value


def _year(options: dict, dated: list) -> int:
    year = _whole(options, "year", 1900, 2999)
    if year is not None:
        return year
    years = sorted({when.year for when in dated if when})
    if len(years) != 1:
        found = f"the photos are from {', '.join(map(str, years))}" if years else "no photo has a date"
        raise ValueError(f"{found}: say which year this is with --option year=YYYY")
    return years[0]


def _names(paths: list[str]) -> str:
    return ", ".join(Path(path).name for path in paths)


@video_format("year_recap", summary="The year in photos on the beat, month by month", needs=("image",))
def build(assets, options):
    given = [(asset.path, taken(asset.path)) for asset in _stills.photos(assets)]
    year = _year(options, [when for _, when in given])
    shown = [(path, when) for path, when in given if when is None or when.year == year]
    left_out = [path for path, when in given if when is not None and when.year != year]
    if all(when for _, when in shown):
        shown.sort(key=lambda item: item[1])           # stable: a tie keeps the order given

    lines = _stills.story_lines(options)
    given_lines = bool(lines)
    most = _whole(options, "max_photos", 3, 1000) or MOST_PHOTOS
    if not lines and len(shown) > most:
        keep = {round(i * (len(shown) - 1) / (most - 1)) for i in range(most)}
        left_out += [path for i, (path, _) in enumerate(shown) if i not in keep]
        shown = [item for i, item in enumerate(shown) if i in keep]
    paths = [path for path, _ in shown]
    if len(paths) < 3:
        raise ValueError(f"year_recap needs at least three photos from {year}, there are {len(paths)}")
    if lines and len(lines) != len(paths):
        raise ValueError(f"year_recap needs one story line per photo, {len(paths)} of them, not {len(lines)}"
                         + (f" (left out as from another year: {_names(left_out)})" if left_out else ""))
    if not lines:
        undated = [path for path, when in shown if when is None]
        if undated:
            raise ValueError(f"no date in {_names(undated[:5])}: give one story line per photo with --text")
        lines = [MONTHS[when.month - 1] for _, when in shown]

    seed = options.get("seed", 0)
    rng = random.Random(seed)
    lengths = [FIRST_S] + [EACH_S] * (len(paths) - 2) + [LAST_S]
    if given_lines:                                    # sentences need longer than month names
        lengths = [max(length, _stills.reading_s(line)) for length, line in zip(lengths, lines)]
    title = str(options.get("title") or f"{year} in review")
    # only the default title and a month's name are known to be short enough to share the screen
    in_turn = given_lines or bool(options.get("title"))
    if in_turn:
        lengths[0] = _stills.reading_s(title) + _stills.reading_s(lines[0])
    lengths = _stills.stretched(lengths, options, LEAST_S)
    cuts, tracks, meta = _stills.on_the_beat(lengths, assets, seed, LEAST_S)

    fits = [_stills.fit(path, options) for path in paths]
    change = rng.choice(CHANGES)
    clips = _stills.clips(paths, cuts, fits, _stills.motions(rng, fits), ["cut"] + [change] * (len(paths) - 1))
    texts = [Text(title, 0.0, clips[0].duration, role="hook", position="upper")]
    for i, line in enumerate(lines):
        if i and line == lines[i - 1]:                 # one caption held over both
            texts[-1].duration = round(cuts[i + 1] - texts[-1].start, 4)
        else:
            texts.append(Text(line, clips[i].start, clips[i].duration, role="caption", position="lower"))
    if in_turn:
        hook, first = texts[:2]
        hook.duration = first.start = _stills.hook_time(title, lines[0], clips[0].duration)
        first.duration = round(first.duration - first.start, 4)

    meta = {"format": "year_recap", "title": title, **meta}
    if left_out:
        meta["left_out"] = [Path(path).name for path in left_out]
        warnings.warn(f"left out of the {year} recap: {_names(left_out)}")
    return Timeline(clips=clips, texts=texts, tracks=tracks, meta=meta)

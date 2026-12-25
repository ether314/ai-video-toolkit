"""Scale comparison (docs/research/platforms.md section 4): from the smallest to the largest, each pulled back from.

    python shorts.py make scale_comparison --assets sizes/ song.mp3 --text "Ant | Cat | Elephant" \
        --option sizes="[0.005, 0.46, 3.2]" --option unit=m

One line per file is required: what a thing is, or how big, is never made up. --option sizes='[...]' (one number
per file, in the order of the files, all in the same unit) puts them smallest first; without it the files are taken
to be given smallest first, and meta["order"] says which it was. With --option unit=... every item also carries its
size as a badge. Every item stays up the same time (3 s, or an equal share of --seconds) and is pulled back from in
the same way, so the zoom keeps one direction and pace; the renderer eases each pull at its start and end. Pictures
are framed whole over a blurred copy, not cropped to 9:16, unless --option fit=cover|contain says otherwise. The
renderer zooms the framed picture, so each pull starts with about 6.5% of a wide picture cut off each side and ends
on all of it. The first item opens with the hook (--title, or "SMALLEST TO LARGEST") before its line. --seed picks
which song. See shorts/formats/_lists.py for the song.

The timings are design guesses from the research notes, not measurements.
"""
from __future__ import annotations

import math
from decimal import Decimal

from shorts.formats import _lists, video_format
from shorts.timeline import Text, Timeline

ITEM_S = 3.0


def _sizes(options: dict, count: int) -> list | None:
    value = options.get("sizes")
    if value is None:
        if options.get("unit") is not None:
            raise ValueError("unit needs sizes: --option sizes='[...]'")
        return None
    if not isinstance(value, list) or len(value) != count or not all(
            isinstance(n, (int, float)) and not isinstance(n, bool) and 0 < n < math.inf for n in value):
        raise ValueError(f"sizes must be a list of {count} positive numbers, one per file, not {value!r}")
    return value


def _number(value) -> str:
    """Written out in full: never 1e-07."""
    return f"{int(value):,}" if value == int(value) else format(Decimal(repr(float(value))), ",f")


@video_format("scale_comparison", summary="Smallest to largest, with a steady zoom")
def build(assets, options):
    shown = _lists.visuals(assets, "scale_comparison", 2)
    count = len(shown)
    names = _lists.lines(options)
    if len(names) != count:
        raise ValueError(f"scale_comparison needs one line per item, {count} of them, not {len(names)}: "
                         '--text "smallest | larger | largest"')
    sizes = _sizes(options, count)
    order = sorted(range(count), key=sizes.__getitem__) if sizes else range(count)

    length = ITEM_S * _lists.scale(options, [ITEM_S] * count, ITEM_S)
    at = _lists.cuts([length] * count)
    shown = [shown[i] for i in order]
    fits = [_lists.fit(asset, {"fit": options.get("fit") or "blur"}) for asset in shown]
    clips = _lists.clips(shown, at, fits, ["zoom_out"] * count, ["cut", *["fade"] * (count - 1)])

    hook_s = round(min(_lists.HOOK_S, 0.4 * length), 4)
    texts = [Text(str(options.get("title") or "SMALLEST TO LARGEST"), 0.0, hook_s, role="hook", position="upper")]
    unit = options.get("unit")
    for place, (i, clip) in enumerate(zip(order, clips)):
        start = hook_s if place == 0 else clip.start
        span = round(clip.start + clip.duration - start, 4)
        if unit is not None:
            texts.append(Text(f"{_number(sizes[i])} {unit}", start, span, role="title", position="top", style="box"))
        texts.append(Text(names[i], start, span, role="caption", position="bottom"))
    meta = {"format": "scale_comparison", "order": "sorted by sizes" if sizes else "as given"}
    return Timeline(clips=clips, texts=texts, tracks=_lists.music(assets, options.get("seed", 0), at[-1]), meta=meta)

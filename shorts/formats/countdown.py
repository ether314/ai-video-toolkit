"""Ranked countdown (docs/research/platforms.md section 4): from the last place up to #1.

    python shorts.py make countdown --assets top5/ song.mp3 --title "Best budget lunches" \
        --text "Ramen | Tacos | Curry | Dumplings | Toast"

The files and the lines are in rank order, #1 first, as a list is written (a folder is read by name); the video
plays them the other way round. Every item carries its rank badge. The lines are optional, one per file when given:
names are never made up. The first item opens with the hook (--title, or "TOP n") before its badge appears. An item
stays up 2.5 to 3.5 s, longer for a longer line, and #1 stays longest, 1.6 times the longest of the others; with
--seconds they all stretch or shrink together. #1 comes in with a flash and is closed in on; one framed whole is pulled back
back from instead, so its longest hold ends with nothing trimmed. --seed picks the motions, the transition
and which song. --option fit=cover|contain|blur overrides how every picture fills the frame. See
shorts/formats/_lists.py for the song and the pictures.

The timings are design guesses from the research notes, not measurements.
"""
from __future__ import annotations

import random

from shorts.formats import _lists, video_format
from shorts.timeline import Text, Timeline

CHANGES = ("slide", "wipe", "zoom")
TOP_HOLD = 1.6


@video_format("countdown", summary="Ranked countdown with rank badges and the longest hold on #1")
def build(assets, options):
    ranked = _lists.visuals(assets, "countdown", 2)
    names = _lists.lines(options)
    if names and len(names) != len(ranked):
        raise ValueError(f"countdown needs one line per item or none, {len(ranked)} of them, not {len(names)}")
    shown, names = ranked[::-1], names[::-1]
    count = len(shown)
    seed = options.get("seed", 0)
    rng = random.Random(seed)

    words = [len(name.split()) for name in names] or [0] * count
    holds = [min(3.5, max(2.5, 1.5 + 0.25 * n)) for n in words[:-1]]
    holds.append(TOP_HOLD * max(holds))
    lengths = [holds[0] + _lists.HOOK_S, *holds[1:]]
    factor = _lists.scale(options, lengths, min(holds))
    at = _lists.cuts([length * factor for length in lengths])
    hook_s = round(_lists.HOOK_S * factor, 4)

    fits = [_lists.fit(asset, options) for asset in shown]
    motions = _lists.moves(rng, shown, fits, [length * factor for length in lengths])
    motions[-1] = "zoom_in" if fits[-1] == "cover" else "zoom_out"   # a zoom_in would end with a wide one trimmed
    change = rng.choice(CHANGES)
    changes = ["cut", *[change] * (count - 2), "flash"]
    clips = _lists.clips(shown, at, fits, motions, changes)

    texts = [Text(str(options.get("title") or f"TOP {count}"), 0.0, hook_s, role="hook", position="upper")]
    for i, clip in enumerate(clips):
        start = hook_s if i == 0 else clip.start
        span = round(clip.start + clip.duration - start, 4)
        texts.append(Text(f"#{count - i}", start, span, role="hook" if i == count - 1 else "title",
                          position="top", style="box"))
        if names:
            texts.append(Text(names[i], start, span, role="caption", position="bottom"))
    return Timeline(clips=clips, texts=texts, tracks=_lists.music(assets, seed, at[-1]),
                    meta={"format": "countdown"})

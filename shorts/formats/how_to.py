"""Numbered how-to (docs/research/platforms.md section 4): the finished result first, then the steps.

    python shorts.py make how_to --assets folding/ song.mp3 --title "A shirt in two seconds" \
        --text "Lay it flat | Pinch these two points | Lift and shake"

The files are the steps in order and then the result, so the last file is shown first (a folder is read by name);
--option result=NAME picks another file as the result, and the others are the steps. One line per step is required:
instructions are never made up. The result opens the video for 2 s under the hook (--title, or "n STEPS TO THIS").
Each step carries "STEP i OF n" and its line, and stays up 2 to 5 s, longer for a longer line; with --seconds all
stretch or shrink together. --seed picks the motions, the transition and which song. --option
fit=cover|contain|blur overrides how every picture fills the frame. See shorts/formats/_lists.py for the song and
the pictures.

The timings are design guesses from the research notes, not measurements.
"""
from __future__ import annotations

import random
from pathlib import Path

from shorts.formats import _lists, video_format
from shorts.timeline import Text, Timeline

CHANGES = ("slide", "wipe", "fade")
RESULT_S = 2.0


def _split(shown: list, wanted) -> tuple:
    """(the result, the steps in order)."""
    if wanted is None:
        return shown[-1], shown[:-1]
    found = [asset for asset in shown if str(wanted) in (asset.path, Path(asset.path).name)]
    if len(found) != 1:
        raise ValueError(f"result={wanted} must name one of the photos or videos, it names {len(found)}")
    return found[0], [asset for asset in shown if asset is not found[0]]


@video_format("how_to", summary="Numbered how-to that shows the result first")
def build(assets, options):
    result, steps = _split(_lists.visuals(assets, "how_to", 3), options.get("result"))
    said = _lists.lines(options)
    if len(said) != len(steps):
        raise ValueError(f"how_to needs one line per step, {len(steps)} of them (every file but the result), "
                         f'not {len(said)}: --text "first step | second step"')
    count = len(steps)
    seed = options.get("seed", 0)
    rng = random.Random(seed)

    lengths = [RESULT_S, *(min(5.0, max(2.0, 1.2 + 0.35 * len(line.split()))) for line in said)]
    factor = _lists.scale(options, lengths, min(lengths))
    lengths = [length * factor for length in lengths]
    at = _lists.cuts(lengths)

    shown = [result, *steps]
    fits = [_lists.fit(asset, options) for asset in shown]
    change = rng.choice(CHANGES)
    clips = _lists.clips(shown, at, fits, _lists.moves(rng, shown, fits, lengths), ["cut", *[change] * count])

    hook = str(options.get("title") or f"{count} STEPS TO THIS")
    texts = [Text(hook, 0.0, clips[0].duration, role="hook", position="upper")]
    for number, (line, clip) in enumerate(zip(said, clips[1:]), 1):
        texts.append(Text(f"STEP {number} OF {count}", clip.start, clip.duration, role="label", position="top",
                          style="box"))
        texts.append(Text(line, clip.start, clip.duration, role="caption", position="bottom"))
    return Timeline(clips=clips, texts=texts, tracks=_lists.music(assets, seed, at[-1]), meta={"format": "how_to"})

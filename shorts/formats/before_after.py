"""Before/after reveal (docs/research/platforms.md section 4, item 14): a glimpse of the after, the before, then the
after, held.

    python shorts.py make before_after --assets before.jpg after.jpg song.mp3 --text "Day one | Six weeks later"

Two photos. Which is which: --option before=NAME / after=NAME, else the word "before" or "after" in a file name, else
the order given.

On screen: a hook from the start, over the glimpse (about 1 s) and on into the before for as long as its words take
to read (never past the reveal), and "Before" and "After" on their photos. --text ("|" between
them) or --option lines adds the story: two lines go under the before and the after, three start with the hook. The
default hook is "Wait for the after".

The line under the before comes in when the hook has gone. The reveal comes 5 s in (later when the hook and that line
need longer to read) and the after is held 4 s (9 s in all); --seconds changes both, and the after keeps at
least 3 s. With a song the reveal lands on its drop: the song starts far enough in for that, or, when the drop comes
too early to, the reveal moves to the drop. When neither works it moves to a beat (shorts/formats/_stills.py).
--seed picks the transition of the reveal and which song. --option fit=cover|contain|blur overrides how both photos
fill the frame; by default both are shown the same way.

The timings are design guesses from the research notes, not measurements.
"""
from __future__ import annotations

import os
import random
import re
from pathlib import Path

from shorts.formats import _stills, video_format
from shorts.timeline import Text, Timeline

REVEALS = ("wipe", "flash", "slide", "zoom")
TEASER_S, BEFORE_S, AFTER_S = 1.0, 4.0, 4.0
LEAST_BEFORE_S, LEAST_AFTER_S = 1.5, 3.0
HOOK = "Wait for the after"


def _says(path: str) -> str | None:
    """"before" or "after" when the name says one of them, and only one."""
    words = set(re.findall(r"(?<![a-z])(before|after)(?![a-z])", Path(path).stem.lower()))
    return words.pop() if len(words) == 1 else None


def _asked(options: dict, key: str, paths: list[str]) -> str | None:
    name = options.get(key)
    if name is None:
        return None
    found = [path for path in paths
             if Path(path).name == str(name) or os.path.realpath(path) == os.path.realpath(str(name))]
    if len(found) != 1:
        raise ValueError(f"--option {key}={name} names {'no' if not found else 'more than one'} photo")
    return found[0]


def pair(paths: list[str], options: dict) -> tuple[str, str]:
    """(before, after)."""
    before, after = _asked(options, "before", paths), _asked(options, "after", paths)
    if before and after:
        if before == after:
            raise ValueError("before and after are the same photo")
        return before, after
    if len(paths) != 2:
        raise ValueError(f"before_after takes two photos, the before and the after, not {len(paths)}")
    if before or after:
        other = paths[1] if (before or after) == paths[0] else paths[0]
        return (before, other) if before else (other, after)
    first, second = (_says(path) for path in paths)
    if first and first == second:
        raise ValueError(f'both photo names say "{first}": name them with --option before=NAME')
    swapped = first == "after" or second == "before"
    return (paths[1], paths[0]) if swapped else (paths[0], paths[1])


def _nearest(beats: list[float], wanted: float, low: float, high: float) -> float:
    fits = [beat for beat in beats if low <= beat <= high]
    return min(fits, key=lambda beat: abs(beat - wanted)) if fits else wanted


def _timing(found, before_s: float, after_s: float) -> tuple[list[float], float, str]:
    """(cuts: start, end of the glimpse, reveal, end; where the song starts; the beat_sync note)."""
    reveal, total = TEASER_S + before_s, TEASER_S + before_s + after_s
    source_in, beats, on_drop = 0.0, [], False
    if found and found.beats:
        earliest, latest = TEASER_S + LEAST_BEFORE_S, total - LEAST_AFTER_S
        if found.drop >= reveal:
            source_in, on_drop = found.drop - reveal, True
        elif earliest <= found.drop <= latest:
            reveal, on_drop = found.drop, True
        else:
            source_in = found.beats[0]
        beats = found.beats_from(source_in, total)
        if not on_drop:
            reveal = _nearest(beats, reveal, earliest, latest)
    teaser = _nearest(beats, TEASER_S, 0.5, 1.2)
    cuts = [round(cut, 4) for cut in (0.0, teaser, reveal, total)]
    note = ""
    if found:
        note = _stills.beat_note(found, cuts, beats)
        if on_drop:
            note += ", the reveal on the drop"
    return cuts, source_in, note


@video_format("before_after", summary="A glimpse of the after, the before, then the reveal on the drop",
              needs=("image",))
def build(assets, options):
    before, after = pair([asset.path for asset in _stills.photos(assets)], options)
    lines = _stills.story_lines(options)
    if len(lines) not in (0, 2, 3):
        raise ValueError(f"before_after takes two story lines (before, after) or three (hook first), not {len(lines)}")
    hook = lines.pop(0) if len(lines) == 3 else str(options.get("title") or HOOK)

    total = _stills.seconds(options)
    before_s, after_s = BEFORE_S, AFTER_S
    if total is not None:
        least = TEASER_S + LEAST_BEFORE_S + LEAST_AFTER_S
        if total < least:
            raise ValueError(f"{total:g} s is too short for before_after: give at least {least:g} s")
        after_s = max(LEAST_AFTER_S, (total - TEASER_S) / 2)
        before_s = total - TEASER_S - after_s

    read_s = _stills.reading_s(hook)
    if total is None and lines:                       # time for the hook, then for the line under the before
        before_s = max(BEFORE_S, read_s + _stills.reading_s(lines[0]) - TEASER_S)

    seed = options.get("seed", 0)
    rng = random.Random(seed)
    found = _stills.song(assets, seed)
    cuts, source_in, note = _timing(found, before_s, after_s)

    # one fit for both: a comparison has to be framed the same way. Wide wins, so neither photo loses its sides.
    fits = {_stills.fit(before, options), _stills.fit(after, options)}
    how = "blur" if "blur" in fits else fits.pop()
    clips = _stills.clips([after, before, after], cuts, [how] * 3, ["zoom_in", "zoom_in", "zoom_out"],
                          ["cut", "cut", rng.choice(REVEALS)])
    # long enough to read, into the before if need be, and gone by the reveal
    hook_s = round(min(cuts[2], max(cuts[1], read_s)), 4)
    texts = [Text(hook, 0.0, hook_s, role="hook", position="upper")]
    for label, clip in (("Before", clips[1]), ("After", clips[2])):
        texts.append(Text(label, clip.start, clip.duration, role="label", position="top"))
    if lines:
        # a long hook reaches down to where captions go: the line under the before waits for it to leave. When the
        # reveal comes too soon for that (--seconds, or a song's drop), it goes below the hook instead.
        waits = cuts[2] - hook_s >= _stills.reading_s(lines[0]) - 0.5       # 0.5: the reveal may move to a beat
        start = hook_s if waits else clips[1].start
        texts.append(Text(lines[0], start, round(cuts[2] - start, 4), role="caption",
                          position="lower" if waits else "bottom"))
        texts.append(Text(lines[1], clips[2].start, clips[2].duration, role="caption", position="lower"))

    meta = {"format": "before_after"}
    if note:
        meta["beat_sync"] = note
    tracks = found.tracks(source_in, cuts[-1]) if found else []
    return Timeline(clips=clips, texts=texts, tracks=tracks, meta=meta)

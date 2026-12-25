"""Beat-synced montage (docs/research/platforms.md section 4, item 1): cuts on the beats, a payoff on the drop.

    python shorts.py make beat_montage --assets clips/ song.mp3 --title "One week in the mountains"

Needs a song and at least one video or picture. The first one given opens the video (give the best first) and
closes it, so that the loop comes round; the last one given is the payoff on the drop, or name it with
--option payoff=<file name>. The others fill the cuts in the order given; --seed other than 0 shuffles them. With
fewer than two others, the first and the payoff take turns with them, so that no shot repeats the one before (two
files alone cannot always avoid it).
The video is --seconds long (18 by default, ending on a beat; never longer than the song). The song is entered
so that its drop, as editkit.beats finds it, lands about 40% in. Shots last about 1.6 s before the drop and 0.8 s
after it. --text or --title is the hook on the first shot, --option payoff_text=... a label on the payoff, and
--option fit=cover|contain|blur overrides how every shot fills the frame. The clips' own sound is not used.

meta["beat_sync"] says how many cuts landed on a beat, or "skipped: <why>": the cuts are then evenly timed, and
meta["drop_s"] (where the drop is in the video) is None, as it is when the drop could not be placed.

When the opening shot is a video long enough, it starts where the closing shot stops, so the end runs into the
start; a picture zooms in at the start and back out at the end.

The shot lengths and the 40% are design guesses from the research notes, not measurements.
"""
from __future__ import annotations

import math
import random
import statistics
from pathlib import Path

from shorts.formats import _montage, video_format
from shorts.timeline import Clip, Text, Timeline, Track

DEFAULT_S = 18.0
LEAST_S = 4.0
DROP_AT = 0.4                # where in the video the drop should land
BEFORE_S, AFTER_S = 1.6, 0.8 # shot lengths aimed at before and after the drop
OPENING_S = (1.0, 2.0)       # the first cut comes no sooner, and is split when it comes later
SHOT_S = 0.5                 # no shot is shorter
PAYOFF_ROOM_S = 1.0          # the payoff and the closing shot need this much after the drop
SKIPPED_BEAT_S = 0.5         # the even grid used when there are no beats


def _enter_song(found: _montage.Song, total: float) -> float:
    """Where in the song the video starts: on a beat, with the drop about DROP_AT of the way through."""
    fits = [beat for beat in found.beats if beat + total <= found.length + 1e-6]
    if not fits:
        return 0.0
    if found.drop is None:
        return fits[0]
    ahead = [beat for beat in fits if found.drop - beat >= OPENING_S[0]]
    return min(ahead or fits, key=lambda beat: abs(found.drop - beat - DROP_AT * total))


def _cuts(beats: list[float], total: float, payoff: float) -> list[float]:
    """Where each shot starts, and the end. `payoff` (one of the cuts) is where the payoff shot starts."""
    period = statistics.median(b - a for a, b in zip(beats, beats[1:]))
    least = math.ceil(SHOT_S / period - 1e-6)
    before, after = (max(1, least, round(length / period)) for length in (BEFORE_S, AFTER_S))
    at = min(range(len(beats)), key=lambda i: abs(beats[i] - payoff))
    earlier = [beats[i] for i in range(at - before, -1, -before) if beats[i] >= OPENING_S[0]][::-1]
    later = [beats[i] for i in range(at + before, len(beats), after)          # the payoff is held longer
             if payoff + SHOT_S <= beats[i] <= total - SHOT_S]
    if not later:
        later = [b for b in beats if payoff + SHOT_S <= b <= total - SHOT_S][-1:] or [(payoff + total) / 2]
    cuts = [0.0, *earlier, payoff, *later, total]
    if cuts[1] > OPENING_S[1]:
        middle = [b for b in beats if SHOT_S <= b <= cuts[1] - SHOT_S]
        if middle:
            cuts.insert(1, min(middle, key=lambda b: abs(b - cuts[1] / 2)))
    return cuts


def _payoff_shot(shown: list, options: dict) -> int:
    name = options.get("payoff")
    if name is None:
        return len(shown) - 1
    for i, asset in enumerate(shown):
        if str(name) in (asset.path, Path(asset.path).name):
            return i
    raise ValueError(f"payoff: no video or picture called {name!r} among the assets")


def _order(count: int, payoff: int, shots: int, hero: int, rng: random.Random, seed: int) -> list[int]:
    """Which asset each shot shows: 0 opens and closes, `payoff` is shot number `hero`, the rest take turns."""
    middle = [i for i in range(count) if i not in (0, payoff)]
    if len(middle) < 2:          # one spare asset alone would follow itself: the first and the payoff join in
        middle += sorted({0, payoff})
    if seed:
        rng.shuffle(middle)
    order: list = [None] * shots
    order[0], order[hero], order[-1] = 0, payoff, 0
    turn = 0
    for slot in range(1, shots - 1):
        if order[slot] is not None:
            continue
        near = {order[slot - 1], order[slot + 1]}
        for _ in middle:
            chosen = middle[turn % len(middle)]
            turn += 1
            if chosen not in near:
                break
        else:                    # one or two assets: repeat the shot before, not the payoff or the closing one
            chosen = next((i for i in middle if i != order[slot + 1]), middle[0])
        order[slot] = chosen
    return order


@video_format("beat_montage", summary="Cuts on the song's beats, a payoff shot on the drop, loops back to the start",
              needs=("audio",))
def build(assets, options):
    shown = _montage.visuals(assets)
    if not shown:
        raise ValueError("beat_montage needs at least one video or picture")
    seed = options.get("seed", 0)
    rng = random.Random(seed)
    found = _montage.song(assets, seed)
    asked = _montage.number(options, "seconds")
    if asked is not None and asked > found.length + 0.05:
        raise ValueError(f"the song is only {found.length:.1f} s long, not {asked:g} s")
    spare = found.length - (found.beats[0] if found.beats else 0.0)
    wanted = asked or min(DEFAULT_S, spare)
    if wanted < LEAST_S:
        raise ValueError(f"beat_montage needs at least {LEAST_S:g} s of song and of video")

    drop = None
    if found.skipped:
        source_in, total = 0.0, wanted
        beats = [i * SKIPPED_BEAT_S for i in range(int(total / SKIPPED_BEAT_S) + 1)]
    else:
        source_in = _enter_song(found, wanted)
        beats = [beat - source_in for beat in found.beats if 0 <= beat - source_in <= wanted + 1e-6]
        total = wanted if asked else max([b for b in beats if b >= LEAST_S], default=wanted)
        if found.drop is not None and OPENING_S[0] <= found.drop - source_in <= total - PAYOFF_ROOM_S:
            drop = found.drop - source_in
    room = [b for b in beats if OPENING_S[0] <= b <= total - PAYOFF_ROOM_S]
    if len(beats) < 2 or (drop is None and not room):
        raise ValueError("this song has too few beats to cut a montage to")
    payoff = drop if drop is not None else min(room, key=lambda b: abs(b - DROP_AT * total))

    exact = _cuts(beats, total, payoff)
    cuts = [_montage.on_frame(cut) for cut in exact]
    shots = len(cuts) - 1
    hero = exact.index(payoff)
    order = _order(len(shown), _payoff_shot(shown, options), shots, hero, rng, seed)

    footage = {i: _montage.footage(shown[i]) for i in sorted(set(order))}
    lengths = [round(end - start, 4) for start, end in zip(cuts, cuts[1:])]
    opener = footage[0]
    # the opener picks up where the closing shot stops, when it is long enough for both
    lead = lengths[-1] if not opener.still and opener.length >= lengths[0] + lengths[-1] else 0.0
    cursor = {0: lead + lengths[0]}
    clips, motion = [], None
    for i, (which, length) in enumerate(zip(order, lengths)):
        shot = footage[which]
        fit = shot.fit(options)
        source_in_clip, speed = 0.0, 1.0
        if i == 0:
            source_in_clip = lead
        elif not shot.still and i != shots - 1:
            source_in_clip = cursor.get(which, 0.0)
            if order[i - 1] == which:        # carrying straight on would be no cut at all: jump ahead
                source_in_clip += length
            if source_in_clip + length > shot.length:
                source_in_clip = 0.0
            cursor[which] = source_in_clip + length
        if not shot.still and shot.length < length:
            speed = round(max(0.5, shot.length / length), 4)
        if i == 0:
            motion = "zoom_in" if shot.still else "none"
        elif i == shots - 1:
            motion = "zoom_out" if shot.still else "none"
        elif i == hero:
            motion = "zoom_in"
        elif shot.still:
            motion = rng.choice([m for m in (_montage.MOVES if fit == "cover" else _montage.ZOOMS) if m != motion])
        else:
            motion = "none"
        clips.append(Clip(shot.path, cuts[i], length, source_in=round(source_in_clip, 4), speed=speed, fit=fit,
                          motion=motion, transition="flash" if i == hero else "cut"))

    texts = []
    title = str(options.get("text") or options.get("title") or "").strip()
    if title:
        texts.append(Text(title, 0.0, lengths[0], role="hook", position="upper"))
    label = str(options.get("payoff_text") or "").strip()
    if label:
        texts.append(Text(label, cuts[hero], lengths[hero], role="caption", position="lower"))
    if found.skipped:
        sync = f"skipped: {found.skipped}"
    else:
        on = sum(any(abs(cut - beat) <= 0.5 / _montage.FPS + 1e-4 for beat in beats) for cut in cuts[1:-1])
        sync = f"{on} of {shots - 1} cuts on a beat"
    tracks = [Track(found.path, role="music", duration=cuts[-1], source_in=round(source_in, 4))]
    return Timeline(clips=clips, texts=texts, tracks=tracks, fps=_montage.FPS,
                    meta={"format": "beat_montage", "beat_sync": sync,
                          "drop_s": None if drop is None else cuts[hero]})

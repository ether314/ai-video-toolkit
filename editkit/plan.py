"""Turns a song's beats and a pile of shots into a cut list.

The result is plain JSON, so one bad shot can be swapped by hand and only that shot is rendered again.
"""
from __future__ import annotations

import random

import numpy as np

from editkit import styles

FPS = 30
_EDGE = 0.06        # seconds kept clear of each end of a shot, so a neighboring scene never flashes through
_DULL = 0.10        # less visible detail than this is a near-black or featureless picture


def source_times(frames: int, fps: float, speed: list[float]) -> tuple[np.ndarray, float]:
    """For each output frame, how many seconds into the shot's source to sample, and the total used.

    `speed` is one playback speed, or several spread evenly across the shot and eased between.
    """
    fine = np.linspace(0.0, 1.0, frames * 4 + 1)
    knots = np.asarray(speed, dtype=float)
    rate = np.interp(fine, np.linspace(0.0, 1.0, len(knots)), knots) if len(knots) > 1 else np.full_like(fine, knots[0])
    step = (frames / fps) / (frames * 4)
    elapsed = np.concatenate([[0.0], np.cumsum((rate[1:] + rate[:-1]) / 2) * step])
    return elapsed[:-1:4], float(elapsed[-1])


def _beat_time(times: list[float], index: int, period: float) -> float:
    return times[index] if index < len(times) else times[-1] + (index - len(times) + 1) * period


def song_window(beats, style: styles.Style, seconds: float, start: float | None) -> tuple[int, int]:
    """(first beat, number of beats): whole bars, so the edit loops, with the drop where the style wants it."""
    period = 60.0 / beats.bpm
    if start is not None and start > beats.duration - 4 * period:
        raise ValueError(f"--start {start:g} leaves less than a bar of this {beats.duration:.1f}s song")
    count = max(8, round(seconds / period / 4) * 4)
    phase = beats.drop % 4
    if start is not None:
        first = min(range(len(beats.times)), key=lambda i: abs(beats.times[i] - start))
    else:
        first = beats.drop - round(style.drop_at * count / 4) * 4
    last_fit = len(beats.times) - 1 - count
    if start is None and first > last_fit:
        first = last_fit - (last_fit - phase) % 4
    if first < 0:
        first = phase
    fits = int((beats.duration - _beat_time(beats.times, first, period)) / period + 0.25) // 4 * 4
    return first, max(4, min(count, fits))                 # never past the end of the song


def _window(values: list[float], shot, t_in: float, length: float) -> float:
    """The mean of a per-half-second measure of `shot` over one stretch of it."""
    if not values:
        return 0.0
    a = int(max(t_in - shot.start, 0.0) / 0.5)
    b = max(a + 1, int(np.ceil((t_in + length - shot.start) / 0.5)))
    part = values[a:b] or values[-1:]
    return float(sum(part) / len(part))


def _motion(shot, t_in: float, length: float) -> float:
    return _window(shot.motion, shot, t_in, length)


def _glare(shot, t_in: float, length: float) -> float:
    """How much a stretch is spoiled by headlights or sky burnt out to white; a little is normal."""
    return max(0.0, _window(getattr(shot, "blown", []), shot, t_in, length) - 0.12)


def _dull(shot, t_in: float, length: float) -> float:
    """0 for a picture with something in it, up to 1 for a black or blank one."""
    values = getattr(shot, "detail", [])
    return max(0.0, _DULL - _window(values, shot, t_in, length)) / _DULL if values else 0.0


def _striking(shot, t_in: float, length: float) -> float:
    """What the opening shot is chosen by: plenty to look at (beyond a point, more is not better)."""
    return min(_window(getattr(shot, "detail", []), shot, t_in, length), 0.35)


def _overlap(spans: list, a: float, b: float) -> float:
    """The share of a..b that the spans cover, counting each span."""
    return sum(max(0.0, min(b, end) - max(a, begin)) for begin, end in spans) / max(b - a, 1e-6)


def _allowed(shot, need: float, avoid: dict) -> bool:
    """Whether the shot still has a stretch of `need` seconds that was never turned down."""
    spans = avoid.get(shot.path)
    if not spans:
        return True
    if shot.is_image:
        return False
    first = shot.start + _EDGE
    starts = np.arange(first, max(shot.end - _EDGE - need, first) + 1e-9, 0.25)
    return any(_overlap(spans, t, t + need) < 0.05 for t in starts)


def _pick(shots: list, need: float, rng: random.Random, used: dict, previous: str | None, hot: bool, *,
          hook: bool = False, avoid: dict | None = None, seen: dict | None = None, once: bool = False):
    """A shot and where to start in it: fresh footage first, never the same file twice running, and after the
    drop the busiest moments. With `once`, a file already used is not an option at all. `hook` asks for an opening shot. `avoid` holds rejected moments and `seen` those
    of earlier edits, both as {path: [(from, to), ...]}."""
    avoid, seen = avoid or {}, seen or {}
    if once:
        shots = [s for s in shots if s.path not in used] or shots
    shots = ([s for s in shots if _allowed(s, need, avoid)]              # "never" is not a matter of score
             or [s for s in shots if _allowed(s, 0.25, avoid)] or shots)

    def room(shot) -> float:
        return shot.end - shot.start - 2 * _EDGE

    def score(shot) -> float:
        taken = used.get(shot.path, [])
        whole = shot.end - shot.start
        busy = _motion(shot, shot.start, whole)
        return (rng.random() + (1.6 * busy if hot else -0.3 * busy) - 6 * _glare(shot, shot.start, whole)
                - 3 * _dull(shot, shot.start, whole) + (3 * _striking(shot, shot.start, whole) if hook else 0.0)
                - 1.5 * len(taken) - 0.3 * min(3, len(seen.get(shot.path, [])))
                - (10 if shot.path == previous else 0) - (3 if room(shot) < need else 0))

    shot = max(shots, key=score)
    first, last = shot.start + _EDGE, shot.end - _EDGE - need
    if shot.is_image or last <= first:
        return shot, first if not shot.is_image else 0.0
    taken = used.get(shot.path, [])

    def worth(t: float) -> float:
        return (rng.random() * 0.35 + (_motion(shot, t, need) if hot else 0.0)
                + (3 * _striking(shot, t, need) if hook else 0.0)
                - 2.0 * _overlap(taken, t, t + need) - 12 * _glare(shot, t, need) - 3 * _dull(shot, t, need)
                - 1.0 * min(1.0, _overlap(seen.get(shot.path, []), t, t + need))
                - 20 * min(1.0, _overlap(avoid.get(shot.path, []), t, t + need)))

    spots = [first + i * 0.25 for i in range(int((last - first) / 0.25) + 1)] or [first]
    return shot, max(spots, key=worth)


def _fit_cuts(cuts: list[int], count: int, drop: int, most: int) -> list[int]:
    """Join neighboring shots, shortest pairs first, until there are no more than `most`. `cuts` are the beats
    shots start on; the cut on the drop stays, and cuts on the start of a bar stay as long as they can."""
    cuts = list(cuts)
    while len(cuts) > most:
        ends = cuts[1:] + [count]
        joinable = [i for i in range(1, len(cuts)) if cuts[i] != drop]
        if not joinable:
            break
        cuts.pop(min(joinable, key=lambda i: (ends[i] - cuts[i - 1], (cuts[i] - drop) % 4 == 0, i)))
    return cuts


def repeats(plan: dict) -> list[tuple[int, int, str]]:
    """(shot number, the earlier shot, file) for every shot that shows a video the edit has already used."""
    first: dict[str, int] = {}
    found = []
    for number, segment in enumerate(plan["segments"], 1):
        earlier = first.setdefault(segment["clip"], number)
        if earlier != number:
            found.append((number, earlier, segment["clip"]))
    return found


def _close_loop(segments: list, shots: list, fps: int, avoid: dict | None = None) -> bool:
    """Make the last shot run straight into the first, so the video loops with no seam. False if the opening
    clip cannot provide the lead-in."""
    first, last = segments[0], segments[-1]
    if len(segments) < 2:
        return False
    shot = next(s for s in shots if s.path == first["clip"] and (s.is_image or s.start <= first["in"] < s.end))
    speed = [first["speed"][0]]
    need = source_times(last["frames"], fps, speed)[1]
    opening = source_times(first["frames"], fps, first["speed"])[1]
    start = first["in"]
    if not shot.is_image:
        start = max(start, shot.start + _EDGE + need)           # the opening moves later to make room before it
        if start + opening > shot.end - _EDGE or _overlap((avoid or {}).get(shot.path, []), start - need, start) > 0.05:
            return False
    first.update({"in": round(start, 3), "dip": 0.0})
    for key in ("clip", "focus", "image", "fps", "hdr", "bt601"):
        last[key] = first[key]
    last.pop("base_speed", None)
    last.update({"in": 0.0 if shot.is_image else round(start - need, 3), "speed": speed,
                 "zoom": [last["zoom"][0], first["zoom"][0]], "shake": 0.0, "flash": 0.0, "rgb": 0.0, "dip": 0.0,
                 "punch": 0.0})
    return True


def reroll(plan: dict, shots: list, numbers: list[int], seed: int, avoid: dict | None = None) -> dict:
    """Swap the footage of the given shots (numbered from 1), keeping their timing and effects.
    In a looping edit the last shot belongs to the first, so asking for it changes both."""
    segments = plan["segments"]
    wrong = [n for n in numbers if not 1 <= n <= len(segments)]
    if wrong:
        raise ValueError(f"there is no shot {wrong[0]}; this edit has {len(segments)}")
    looped = plan.get("loop") and len(segments) > 1
    if looped and len(segments) in numbers:
        numbers = sorted({1, *numbers} - {len(segments)})
    rng = random.Random(seed)
    drop = plan["music"].get("drop")
    for number in numbers:
        index = number - 1
        segment = segments[index]
        offset = sum(s["frames"] for s in segments[:index])
        used: dict[str, list] = {}
        for other in segments:                       # the shot being replaced counts, so it is not picked again
            span = source_times(other["frames"], plan["fps"], other["speed"])[1]
            used.setdefault(other["clip"], []).append((other["in"], other["in"] + span))
        speed = list(segment.pop("base_speed", segment["speed"]))     # undo an earlier slow-down for a short clip
        _, need = source_times(segment["frames"], plan["fps"], speed)
        previous = segments[index - 1]["clip"] if index else None
        beside = {previous, segments[index + 1]["clip"] if index + 1 < len(segments) else None}
        once = not plan.get("repeat", False)
        pool = shots
        if once:                                      # nothing any other shot shows
            elsewhere = {other["clip"] for i, other in enumerate(segments) if i != index}
            pool = [s for s in shots if s.path not in elsewhere]
            if not pool:
                raise ValueError(f"every other video is already in this edit, so there is nothing new for shot "
                                 f"{number}: add footage")
        usable = [s for s in pool if _allowed(s, need, avoid or {})] or pool
        apart = [s for s in usable if s.path not in beside]               # not the same file twice running
        choices = [s for s in apart if s.path != segment["clip"]] or apart or usable
        after = drop is not None and offset >= round(drop * plan["fps"])
        shot, t_in = _pick(choices, need, rng, used, previous, hot=after, hook=index == 0, avoid=avoid)
        have = shot.end - shot.start - 2 * _EDGE
        if not shot.is_image and need > have:
            segment["base_speed"] = speed
            speed = [round(v * max(have, 0.1) / need, 3) for v in speed]
        segment["speed"] = speed
        segment.update(clip=shot.path, image=shot.is_image, fps=round(shot.fps, 3), hdr=shot.hdr, bt601=shot.bt601,
                       focus=round(shot.focus, 3), **{"in": round(t_in, 3)})
    if looped and 1 in numbers:
        plan["loop"] = _close_loop(segments, shots, plan["fps"], avoid)
        if not plan["loop"]:                          # the end still shows the old lead-in: give it its own shot
            reroll(plan, shots, [len(segments)], seed + 1, avoid)
    if len(segments) - 1 not in numbers:
        _part_ways(plan, shots, seed, avoid)
    return plan


def _part_ways(plan: dict, shots: list, seed: int, avoid: dict | None) -> None:
    """A loop ends on the opening file, so the shot before the end should come from another one."""
    segments = plan["segments"]
    if plan.get("loop") and len(segments) > 2 and segments[-2]["clip"] == segments[0]["clip"]:
        reroll(plan, shots, [len(segments) - 1], seed + 2, avoid)


def build(*, beats, shots: list, style_name: str, seconds: float = 15.0, seed: int = 0,
          start: float | None = None, title: str = "", drop_title: str = "", title_look: str = "flat",
          color: str = "#ff2d95", fps: int = FPS, hook: str | None = None, loop: bool = False,
          avoid: dict | None = None, seen: dict | None = None, repeat: bool = False) -> dict:
    """The edit as a dictionary: settings, one entry per shot, and the titles.

    No video file appears twice unless `repeat` is set; with too few files for the style's pace, shots get
    longer. `hook` is the file the video must open on. `loop` makes the end run into the start (plan["loop"]
    says whether it could), which shows the opening file twice, so it needs `repeat`. `avoid` and `seen` are moments to leave out or to use less, {path: [(from, to), ...]}."""
    style = styles.get(style_name)
    if not shots:
        raise ValueError("no footage to cut from")
    opening = [s for s in shots if s.path == hook] if hook else shots
    if not opening:
        raise ValueError(f"the opening clip is not usable footage: {hook}")
    if loop and not repeat:
        raise ValueError("a seamless loop ends on the opening video, which would show it twice: "
                         "allow that with --repeats, or leave out --loop")
    rng = random.Random(seed)
    period = 60.0 / beats.bpm
    first, count = song_window(beats, style, seconds, start)
    origin = _beat_time(beats.times, first, period)

    def frame_at(beat: int) -> int:
        return round((_beat_time(beats.times, first + beat, period) - origin) * fps)

    cuts, beat, step = [], 0, 0                   # the beats that shots start on
    while beat < count:
        cuts.append(beat)
        if first + beat >= beats.drop:
            beat += style.drop_beats[step % len(style.drop_beats)]
            step += 1
        else:
            beat += min(style.intro_beats, beats.drop - first - beat)
    if not repeat:
        files = {s.path for s in [*opening, *shots] if _allowed(s, 0.25, avoid or {})}
        cuts = _fit_cuts(cuts, count, beats.drop - first, max(1, len(files)))
        if len(cuts) > max(1, len(files)):
            raise ValueError("this edit needs at least 2 different videos, one either side of the drop: add footage, "
                             "or allow repeats with --repeats")

    segments, used, previous = [], {}, None
    for beat, stop in zip(cuts, cuts[1:] + [count]):
        here = first + beat
        after = here >= beats.drop
        length = stop - beat
        frames = frame_at(beat + length) - frame_at(beat)
        speed = list(style.drop_speed if after else style.intro_speed)
        _, need = source_times(frames, fps, speed)
        shot, t_in = _pick(opening if not segments else shots, need, rng, used, previous, hot=after,
                           hook=not segments, avoid=avoid, seen=seen, once=not repeat)
        have = shot.end - shot.start - 2 * _EDGE
        slowed = {}
        if not shot.is_image and need > have:       # a short clip is slowed to last the whole shot
            slowed = {"base_speed": speed}
            speed = [round(v * max(have, 0.1) / need, 3) for v in speed]
            need = max(have, 0.1)
        used.setdefault(shot.path, []).append((t_in, t_in + need))
        previous = shot.path
        bar_start = (here - beats.drop) % 4 == 0
        is_drop = here == beats.drop
        flash = 0.0
        if style.flash != "none" and is_drop:
            flash = 0.95
        elif style.flash == "bar" and after and bar_start:
            flash = 0.55
        push = [1.0, 1.0 + style.zoom]
        if len(segments) % 2:
            push.reverse()
        segments.append({
            "frames": frames, "clip": shot.path, "in": round(t_in, 3), "speed": speed,
            "focus": round(shot.focus, 3), "zoom": [round(z, 3) for z in push],
            "punch": round(style.punch * (1.0 if after else 0.35), 3),
            "shake": style.shake if after and bar_start else 0.0,
            "flash": flash, "rgb": style.rgb if after else 0.0, "dip": style.dip,
            "image": shot.is_image, "fps": round(shot.fps, 3), "hdr": shot.hdr, "bt601": shot.bt601, **slowed,
        })

    looped = _close_loop(segments, shots, fps, avoid) if loop else False
    total = frame_at(count)
    drop_beat = beats.drop - first
    drop_frame = frame_at(drop_beat) if 0 <= drop_beat < count else None
    titles = []
    no_lead_in = bool(drop_title) and drop_frame is not None and drop_frame < fps
    if title and not no_lead_in:                    # or the two titles would be drawn over each other
        end = drop_frame if drop_frame and drop_frame >= fps else min(total, round(2.5 * fps))
        titles.append({"text": title, "from": 0, "to": end, "look": title_look, "color": color})
    if drop_title and drop_frame is not None:
        end = min(total, frame_at(drop_beat + 4))
        titles.append({"text": drop_title, "from": drop_frame, "to": end, "look": title_look, "color": color})

    plan = {
        "version": 1, "style": style_name, "seed": seed, "fps": fps, "frames": total, "loop": looped, "repeat": repeat,
        "music": {
            "start": round(origin, 3), "bpm": round(beats.bpm, 2), "muffle": style.muffle, "sfx": style.sfx,
            "drop": None if drop_frame is None else round(_beat_time(beats.times, beats.drop, period) - origin, 3),
        },
        "look": {"grade": style.grade, "grain": style.grain, "vignette": style.vignette,
                 "bloom": style.bloom, "letterbox": style.letterbox, "snow": style.snow},
        "segments": segments, "titles": titles,
    }
    _part_ways(plan, shots, seed, avoid)
    return plan

"""Where a video cuts, and how long its picture stays the same.

    from shorts.vision import shots
    shots.cuts(media)        # [2.0, 4.5]: seconds at which a new shot starts
    shots.shots(media)       # [Shot(0.0, 2.0), Shot(2.0, 4.5), ...], covering the whole picture
    shots.stills(media)      # [Shot(...)]: stretches through which the picture hardly changes, covering it too
    shots.fade_out(media)    # second at which a closing fade to black sets in; the duration when there is none

All cached on the Media. A cut is taken from three places: the clip starts of a timeline in the video's meta, ffmpeg's
scdet filter (hard cuts), and pictures that differ strongly half a second apart for no more than a second (fades and
other transitions; a fade from black at the start or to black at the end is none). Without a timeline, a slow
cross-fade or one between two alike pictures is not seen, and a whip pan can be read as a cut.

The timeline is the plan, not a measurement: it is used only while it ends where the picture does (within SAME_CUT),
so a video trimmed afterwards is only measured. A change that keeps the length is not noticed, and two clips that
look like one (a source carried on from one into the next) still count as two shots.

A "still" stretch ends at the first sample in which enough pixels differ from the sample that began it, so a slow
zoom adds up to a change and a frozen or motionless picture does not. A change on a very small part of the picture
(a lit word in a caption, a blinking cursor) stays under that.

All numbers are guesses, overridable in platforms.json under "pacing.shots": threshold 10 (scdet's score),
gradual 35 (mean pixel change over half a second), pixel 12 (change that makes a pixel differ), min_changed 0.02
(share of differing pixels that makes a different picture).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

FPS = 8.0
WIDTH = 135                 # with FPS, the same decoded frames as the blank and face checks
BACK = 4                    # samples: half a second
LONGEST_TRANSITION = 8      # samples: a change that goes on longer is movement, not a transition
SAME_CUT = 0.4              # seconds: two signs of a change closer than this are one cut
EDGE = 0.1                  # seconds: nothing this close to either end starts or ends a shot
BLACK = 48                  # a picture is black when next to nothing in it (0.5 %) is brighter than this
DIMMING = 0.03              # share of its brightness a fading picture loses from one sample to the next, at least


@dataclass(frozen=True)
class Shot:
    start: float
    end: float

    @property
    def length(self) -> float:
        return self.end - self.start


def _setting(media, key: str, fallback: float) -> float:
    return media.spec.get("pacing.shots", key, fallback)


def _frames(media):
    return media.frames(fps=FPS, width=WIDTH)[1]


def duration(media) -> float:
    """Seconds of picture that could be decoded: 0 when there is none."""
    return len(_frames(media)) / FPS


def _planned(media, total: float) -> list[float]:
    """The clip starts of the video's own timeline, if that timeline is `total` seconds long; whatever in it cannot be
    read is left out."""
    timeline = media.meta.get("timeline")
    clips = timeline.get("clips") if isinstance(timeline, dict) else None
    starts, ends = [], []
    for clip in clips if isinstance(clips, list) else []:
        start = clip.get("start") if isinstance(clip, dict) else None
        if isinstance(start, (int, float)):
            starts.append(float(start))
            if isinstance(clip.get("duration"), (int, float)):
                ends.append(start + clip["duration"])
    return sorted(starts) if ends and abs(max(ends) - total) <= SAME_CUT else []


def _hard(media) -> list[float]:
    """Hard cuts by ffmpeg's scdet, on RGB so that a change of color counts as much as one of brightness."""
    filters = (f"scale=270:-2:flags=area,format=rgb24,scdet=threshold={_setting(media, 'threshold', 10.0):g},"
               "metadata=mode=print:key=lavfi.scd.time:file=-")
    out = media._decode(["-i", str(media.path), "-map", "0:v:0", "-vf", filters, "-f", "null", "-"])
    return [float(value) for value in re.findall(r"lavfi\.scd\.time=([0-9.]+)", out.decode(errors="replace"))]


def _black(frame) -> bool:
    return (frame.max(axis=2) > BLACK).mean() < 0.005


def _fade_start(frames) -> int:
    """The sample at which a closing fade to black sets in; len(frames) when `frames` do not end in one. Given the
    frames backwards, it finds the fade from black they start with."""
    if not len(frames):
        return 0
    level = frames.mean(axis=(1, 2, 3))
    i = len(frames) - 1
    while i > 0 and _black(frames[i - 1]) and _black(frames[i]):
        i -= 1
    while i > 0 and level[i - 1] - level[i] > DIMMING * level[i - 1]:
        i -= 1
    return i if i > 0 and level[-1] < level[i] / 2 else len(frames)


def fade_out(media) -> float:
    return media.cached("shots.fade_out", lambda: _fade_start(_frames(media)) / FPS)


def _transitions(media) -> list[tuple]:
    """(first, last) sample times of each short run of samples unlike the one half a second before."""
    import numpy as np

    frames = _frames(media)
    least = _setting(media, "gradual", 35.0)
    opened = len(frames) - 1 - _fade_start(frames[::-1])        # where a fade from black is over; -1 without one
    closing = _fade_start(frames)
    runs, run = [], []
    for i in range(BACK, len(frames) + 1):
        if i < len(frames) and np.abs(frames[i].astype(np.int16) - frames[i - BACK]).mean() > least:
            run.append(i)
            continue
        # not a transition: every earlier picture still in the opening fade, or every later one in the closing fade
        if run and len(run) <= LONGEST_TRANSITION and run[-1] - BACK >= opened and run[0] <= closing:
            runs.append((run[0] / FPS, run[-1] / FPS))
        run = []
    return runs


def cuts(media) -> list[float]:
    """Seconds at which a new shot starts, the video's own start not counted."""
    def make():
        total = duration(media)
        found: list[float] = []

        def add(time: float) -> None:
            if EDGE < time < total - EDGE and all(abs(time - other) > SAME_CUT for other in found):
                found.append(time)

        if total:
            for time in (*_planned(media, total), *_hard(media)):
                add(time)
            half = BACK / FPS
            for first, last in _transitions(media):
                if not any(first - half - SAME_CUT <= other <= last + SAME_CUT for other in found):
                    add((first + last - half) / 2)
        return sorted(found)
    return media.cached("shots.cuts", make)


def shots(media) -> list[Shot]:
    total = duration(media)
    if not total:
        return []
    edges = [0.0, *cuts(media), total]
    return [Shot(start, end) for start, end in zip(edges, edges[1:])]


def stills(media) -> list[Shot]:
    def make():
        import numpy as np

        frames = _frames(media)
        if not len(frames):
            return []
        differs = _setting(media, "pixel", 12.0)
        enough = _setting(media, "min_changed", 0.02)
        found, anchor = [], 0
        for i in range(1, len(frames)):
            change = np.abs(frames[i].astype(np.int16) - frames[anchor]).max(axis=2)
            if (change > differs).mean() >= enough:
                found.append(Shot(anchor / FPS, i / FPS))
                anchor = i
        found.append(Shot(anchor / FPS, len(frames) / FPS))
        return found
    return media.cached("shots.stills", make)

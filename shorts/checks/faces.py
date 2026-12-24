"""Can the viewer see the faces? Cut off by the frame, under the platform's own buttons and text, too small to read,
or changing into another face in the middle of a shot (a common fault of AI footage).

Every check is skipped, never passed, when a model is missing or no face is found. A problem has to show in two
samples in a row (see shorts/vision/faces.py), so a face passing through the edge of the picture is not reported.
Only the main faces of a frame are judged: those at least half as wide as the largest, and not tiny.

face_drift follows a face only within one shot. A new shot starts where the whole picture changes (at once, or within
half a second) and at the clip starts of a timeline in the video's meta. A cut or fade between two people over the same
backdrop changes too little to be seen that way, so without a timeline it is reported as a changed face.

All thresholds are guesses to tune on real results, overridable in platforms.json, except face_drift's
min_similarity, which is the same-person cosine threshold OpenCV publishes for SFace.

    picture.face_cut       edge 0.005 (how near the frame edge a box counts as cut)
    picture.face_covered   max_share 0.25 (of a face outside the safe_zone box: strict warns, hard fails)
    picture.face_small     min_width 0.09 (of the frame width), max_share 0.5 (of the frames with a face)
    content.face_drift     min_similarity 0.363, min_width 0.11, cut 25 (mean pixel change that starts a new shot)
"""
from __future__ import annotations

from functools import wraps

from shorts import models
from shorts.checks import check, failed, passed, skipped, warned
from shorts.vision import faces

TRANSITION_SECONDS = 0.5        # a guess: the timeline does not say how long a transition lasts


def _with_faces(function):
    @wraps(function)
    def run(media):
        try:
            samples = faces.find(media)
            if not any(sample.faces for sample in samples):
                return skipped("no face found in the sampled frames")
            return function(media, samples)
        except models.ModelUnavailable as error:
            return skipped(str(error))
    return run


def _held(times: list, flags: list) -> list:
    """Where each stretch of two or more flagged samples in a row begins."""
    starts, run = [], 0
    for index, flag in enumerate(flags):
        run = run + 1 if flag else 0
        if run == 2:
            starts.append(times[index - 1])
    return starts


def _at(starts: list) -> str:
    return "at " + ", ".join(f"{time:.1f}s" for time in starts[:5])


def _small_width(media) -> float:
    return media.spec.get("picture.face_small", "min_width", 0.09)


def _main(media, sample) -> list:
    if not sample.faces:
        return []
    least = max(_small_width(media), sample.faces[0].width / 2)
    return [face for face in sample.faces if face.width >= least]


def _area(box) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def _common(one, other) -> tuple:
    return (max(one[0], other[0]), max(one[1], other[1]), min(one[2], other[2]), min(one[3], other[3]))


@check("picture.face_cut", category="picture", summary="No face cut off by the edge of the frame")
@_with_faces
def face_cut(media, samples):
    edge = media.spec.get("picture.face_cut", "edge", 0.005)
    main = [_main(media, sample) for sample in samples]
    if not any(main):
        return skipped("no face large enough to judge")
    cut = [any(min(f.box[0], f.box[1], 1 - f.box[2], 1 - f.box[3]) <= edge for f in found) for found in main]
    starts = _held([sample.time for sample in samples], cut)
    share = round(sum(cut) / sum(bool(found) for found in main), 3)
    if starts:
        return warned(f"a face is cut off by the frame edge {_at(starts)}", measured=share, expected="0",
                      fixes=("picture.reframe",))
    return passed(measured=share)


@check("picture.face_covered", category="picture", summary="No face under the platform's buttons and text", weight=1.5)
@_with_faces
def face_covered(media, samples):
    video = media.video
    if abs(video.width / video.height - 9 / 16) > 0.02:
        return skipped(f"the platform zones are for 9:16, this video is {video.width}x{video.height}")
    limit = media.spec.get("picture.face_covered", "max_share", 0.25)
    main = [_main(media, sample) for sample in samples]
    if not any(main):
        return skipped("no face large enough to judge")
    times = [sample.time for sample in samples]
    expected = f"no two samples in a row with more than {limit:.0%} of a face outside the safe zone"

    def hidden(face, zone) -> float:
        seen = _common(face.box, (0.0, 0.0, 1.0, 1.0))     # the part outside the frame is face_cut's matter
        return 1 - _area(_common(seen, zone)) / _area(seen) if _area(seen) else 0.0

    worst = 0.0
    for level, result in (("hard", failed), ("strict", warned)):
        box = media.spec.get("safe_zone", level)
        if not box:
            continue
        zone = (box[0] / 1080, box[1] / 1920, box[2] / 1080, box[3] / 1920)
        shares = [max((hidden(face, zone) for face in found), default=0.0) for found in main]
        worst = max(shares)
        starts = _held(times, [share > limit for share in shares])
        if starts:
            return result(f"a face is under the platform's buttons or text {_at(starts)}", measured=round(worst, 3),
                          expected=expected, fixes=("picture.reframe",))
    return passed(measured=round(worst, 3), expected=expected)


@check("picture.face_small", category="picture", summary="Faces large enough to read on a phone")
@_with_faces
def face_small(media, samples):
    least = _small_width(media)
    most = media.spec.get("picture.face_small", "max_share", 0.5)
    widths = [sample.faces[0].width for sample in samples if sample.faces]
    tiny = [bool(sample.faces) and sample.faces[0].width < least for sample in samples]
    share = sum(tiny) / len(widths)
    measured = round(share, 3)
    expected = (f"under {most:.0%} of the frames with a face having the largest below {least:.0%} of the width, "
                "or no two such samples in a row")
    if share >= most and _held([sample.time for sample in samples], tiny):
        return warned(f"even the largest face is tiny in {share:.0%} of the frames with a face", measured=measured,
                      expected=expected)
    return passed(measured=measured, expected=expected)


def _clip_starts(media) -> list:
    """Where a clip of the video's own timeline comes in, and ends coming in when it does not simply cut."""
    timeline = media.meta.get("timeline")
    starts = []
    for clip in (timeline.get("clips", []) if isinstance(timeline, dict) else []):
        starts.append(float(clip["start"]))
        if clip.get("transition", "cut") != "cut":
            starts.append(float(clip["start"]) + TRANSITION_SECONDS)
    return starts


def _shot_starts(media) -> list:
    """Times where a new shot starts. Missing a cut would compare two people, so it errs low."""
    def make():
        import numpy as np

        times, frames = media.frames(fps=8.0, width=135)
        jump = media.spec.get("content.face_drift", "cut", 25)

        def changed(one, other) -> bool:
            return np.abs(frames[one].astype(np.int16) - frames[other]).mean() > jump

        steps = [i > 0 and changed(i, i - 1) for i in range(len(frames))]
        # A fade changes little from frame to frame: compare across half a second too, where no cut explains it.
        fades = [not any(steps[max(0, i - 3):i + 1]) and changed(i, max(0, i - 4)) for i in range(len(frames))]
        return _clip_starts(media) + [float(times[i]) for i in range(len(frames)) if steps[i] or fades[i]]
    return media.cached("faces.shot_starts", make)


def _overlap(one, other) -> float:
    shared = _area(_common(one, other))
    total = _area(one) + _area(other) - shared
    return shared / total if total else 0.0


def _tracks(media, samples) -> list:
    """Each face followed from sample to sample: same shot, about the same place, no sample missed."""
    tracks, previous, before = [], [], 0.0
    for sample in samples:
        # A sample at time t shows the picture up to a quarter second later.
        if any(before + 0.125 < start <= sample.time + 0.25 for start in _shot_starts(media)):
            previous = []
        now = []
        for face in sample.faces:
            best = max(previous, key=lambda item: _overlap(item[0].box, face.box), default=None)
            if best and _overlap(best[0].box, face.box) >= 0.2:
                previous.remove(best)
                track = best[1]
            else:
                track = []
                tracks.append(track)
            track.append((sample, face))
            now.append((face, track))
        previous, before = now, sample.time
    return tracks


@check("content.face_drift", category="content", summary="A face stays the same face through a shot")
@_with_faces
def face_drift(media, samples):
    least = media.spec.get("content.face_drift", "min_similarity", 0.363)
    width = media.spec.get("content.face_drift", "min_width", 0.11)
    held = [[(sample, face) for sample, face in track if face.width >= width and face.frontal]
            for track in _tracks(media, samples)]
    held = [track for track in held if len(track) >= 3]       # one to compare with, two that must both differ
    if not held:
        return skipped("no face seen from the front for long enough in one shot to compare")
    recognizer = faces.Recognizer()
    lowest, starts = 1.0, []
    for track in held:
        first = recognizer.feature(track[0][0].image, track[0][1])
        alike = [faces.similarity(first, recognizer.feature(sample.image, face)) for sample, face in track[1:]]
        lowest = min(lowest, *alike)
        starts += _held([sample.time for sample, _ in track[1:]], [value < least for value in alike])
    expected = f"no two samples in a row with a similarity under {least:g}"
    if starts:
        return warned(f"a face turns into a different-looking one within a shot {_at(sorted(starts))} "
                      "(a cut or fade between two people over one backdrop reads the same)",
                      measured=round(lowest, 3), expected=expected)
    return passed(measured=round(lowest, 3), expected=expected)

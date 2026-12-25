"""Does the video drag? Long shots, a picture that stands still, a lull in the middle and an ending that goes on.

Cuts and still stretches come from shorts/vision/shots.py, which says what it can miss.

How often to cut is folklore (docs/research/platforms.md: no study links cut rate to engagement), so every one of
these only warns, and every number is a guess to tune on real results:

    pacing.shot_length     max_median_s 4 (median shot), one_take_max_s 15 (longest video with no cut at all that
                           is taken as one take and skipped), one_take false
    pacing.static_stretch  max_s 5 (longest the picture may hardly change)
    pacing.mid_lull        min_s 4 and ratio 2.5: a shot that is neither first nor last, at least this long and this
                           many times the median of the other shots
    pacing.dead_ending     max_still_s 2.5 (picture standing still at the end); min_s 4 and ratio 2.5 for the last
                           shot, as in mid_lull. A closing fade to black does not hide what stood still before it. With
                           fewer than three shots there is no pace to compare the last one with: only the standing
                           still is judged

Some formats have their own numbers (BY_FORMAT), going by the "format" in the video's meta. platforms.json overrides
both, for every video or for one format:

    "pacing.static_stretch": {"max_s": 4, "formats": {"quiz": {"max_s": 9}}}
"""
from __future__ import annotations

from statistics import median

from shorts.checks import check, passed, skipped, warned
from shorts.vision import shots

_ONE_TAKE = {"one_take": True}
BY_FORMAT = {
    "beat_montage": {"pacing.shot_length": {"max_median_s": 2.5}, "pacing.static_stretch": {"max_s": 3.0}},
    "how_to": {"pacing.shot_length": {"max_median_s": 5.0}},          # a step stays up to 5 s to be read
    "myth_vs_fact": {"pacing.shot_length": {"max_median_s": 8.0}, "pacing.static_stretch": {"max_s": 8.0}},
    "pov_caption": {"pacing.shot_length": _ONE_TAKE},
    "quiz": {"pacing.shot_length": {"max_median_s": 8.0}, "pacing.static_stretch": {"max_s": 8.0}},
    "seamless_loop": {"pacing.shot_length": _ONE_TAKE},
    "this_or_that": {"pacing.shot_length": {"max_median_s": 5.0}},
}
_NO_PICTURE = "no picture frames could be decoded"


def _limit(media, ident: str, key: str, fallback):
    name = str(media.meta.get("format") or "")
    own = media.spec.get(ident, "formats", {}).get(name, {})
    if key in own:
        return own[key]
    value = media.spec.get(ident, key)
    if value is not None:
        return value
    return BY_FORMAT.get(name, {}).get(ident, {}).get(key, fallback)


def _drawn_out(media, ident: str, shot, others: list) -> float:
    """How many times the typical other shot `shot` lasts, when that makes it a drag; else 0."""
    typical = median(other.length for other in others)
    times = shot.length / typical if typical else 0.0
    long_enough = shot.length >= _limit(media, ident, "min_s", 4.0)
    return times if long_enough and times >= _limit(media, ident, "ratio", 2.5) else 0.0


@check("pacing.shot_length", category="pacing", summary="Shots short enough to keep the eye")
def shot_length(media):
    ident = "pacing.shot_length"
    found = shots.shots(media)
    if not found:
        return skipped(_NO_PICTURE)
    if _limit(media, ident, "one_take", False):
        return skipped("this format is one take")
    most = _limit(media, ident, "max_median_s", 4.0)
    typical = round(median(shot.length for shot in found), 2)
    expected = f"a median shot of at most {most:g} s"
    if len(found) == 1:
        one_take = _limit(media, ident, "one_take_max_s", 15.0)
        if typical <= one_take:
            return skipped(f"no cut found: one take of {typical:g} s, no shot length to judge")
        return warned(f"no cut found in {typical:g} s", measured=typical,
                      expected=f"{expected}, or one take of at most {one_take:g} s")
    if typical > most:
        return warned(f"the median shot lasts {typical:g} s", measured=typical, expected=expected)
    return passed(measured=typical, expected=expected)


@check("pacing.static_stretch", category="pacing", summary="The picture never stands still for long")
def static_stretch(media):
    found = shots.stills(media)
    if not found:
        return skipped(_NO_PICTURE)
    most = _limit(media, "pacing.static_stretch", "max_s", 5.0)
    longest = max(found, key=lambda still: still.length)
    measured = round(longest.length, 2)
    expected = f"no stretch of over {most:g} s with the picture hardly changing"
    if longest.length > most:
        return warned(f"the picture hardly changes from {longest.start:.1f}s to {longest.end:.1f}s",
                      measured=measured, expected=expected)
    return passed(measured=measured, expected=expected)


@check("pacing.mid_lull", category="pacing", summary="No lull in the middle: one shot far longer than the rest")
def mid_lull(media):
    ident = "pacing.mid_lull"
    found = shots.shots(media)
    if not found:
        return skipped(_NO_PICTURE)
    if len(found) < 3:
        return skipped("fewer than three shots: no middle pace to compare")
    worst, at = 0.0, None
    for index in range(1, len(found) - 1):
        times = _drawn_out(media, ident, found[index], found[:index] + found[index + 1:])
        if times > worst:
            worst, at = times, found[index]
    expected = (f"no middle shot of {_limit(media, ident, 'min_s', 4.0):g} s or more lasting "
                f"{_limit(media, ident, 'ratio', 2.5):g} times the typical one")
    if at:
        return warned(f"the pace drops from {at.start:.1f}s to {at.end:.1f}s, a shot {worst:.1f} times as long as "
                      "the others", measured=round(at.length, 2), expected=expected)
    return passed(measured=round(max(shot.length for shot in found[1:-1]), 2), expected=expected)


@check("pacing.dead_ending", category="pacing", summary="An ending that does not drag")
def dead_ending(media):
    ident = "pacing.dead_ending"
    found = shots.shots(media)
    if not found:
        return skipped(_NO_PICTURE)
    stretches = shots.stills(media)
    fade = shots.fade_out(media)            # the duration when there is no closing fade
    most = _limit(media, ident, "max_still_s", 2.5)
    tail = stretches[-1].length
    # a fade is a change of picture, so what stood still before it is a stretch of its own
    before = max((fade - still.start for still in stretches if still.start < fade <= still.end), default=0.0)
    measured = round(max(tail, before), 2)
    until_fade = [shot for shot in found if shot.start < fade]
    expected = f"the picture standing still for at most {most:g} s at the end"
    if len(until_fade) >= 3:
        expected += ", and no last shot far longer than the rest"
    if tail > most:
        return warned(f"the picture stands still for the last {tail:.1f} s", measured=measured, expected=expected)
    if before > most:
        return warned(f"the picture stands still for {before:.1f} s before it fades out", measured=measured,
                      expected=expected)
    if len(until_fade) >= 3:
        last = shots.Shot(until_fade[-1].start, fade)
        if _drawn_out(media, ident, last, until_fade[:-1]):
            return warned(f"the last shot drags: {last.length:.1f} s, far longer than the ones before",
                          measured=round(last.length, 2), expected=expected)
    return passed(measured=measured, expected=expected)

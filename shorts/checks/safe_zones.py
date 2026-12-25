"""Can the viewer read the text, or is it under the platform's own buttons and captions? Text outside the strict
safe zone warns, outside the hard one fails (the `safe_zone` boxes of platforms.json, docs/research/platforms.md
section 1). The zones are for 9:16; other shapes are skipped.

A problem has to show in two samples in a row (see shorts/vision/text.py). Only what the reader makes out as at least
two letters or digits counts (with more confidence when it is only two), so patterns the detector mistakes for text do not fail a video, and neither does writing
the model cannot read. Text in the footage itself (a sign, a label) counts like a caption: the check cannot tell
which text matters. Skipped, never passed, when a model is missing or no text can be judged.

All thresholds are guesses to tune on real results, overridable in platforms.json.

    text.safe_zone    tolerance 12 (px on 1080x1920 that a box may stick out: the detector's boxes are not exact)
                      margin 0.15 (of the text's height, allowed instead where that is more: the detector's box has
                      a margin around the letters that grows with their size)
                      min_height 0.02 (of the frame height, 38 px of 1920; a box whose short side is less is not
                      judged: specks in the picture, such as falling snow, make boxes up to about 36 px)
                      min_score 0.5 (the reader's confidence)
                      min_short_score 0.8 (the confidence needed for a reading of only two letters or digits, which
                      is what specks and patterns are usually read as)
"""
from __future__ import annotations

import math

from shorts import models
from shorts.checks import check, failed, passed, skipped, warned
from shorts.vision import text

TOLERANCE = 12
MARGIN = 0.15
MIN_HEIGHT = 0.02
MIN_SCORE = 0.5
MIN_SHORT_SCORE = 0.8


def _outside(box, zone) -> float:
    """How far a box sticks out of the zone, in pixels of a 1080x1920 frame."""
    left, top, right, bottom = box.box
    return max(0.0, zone[0] - left * 1080, zone[1] - top * 1920, right * 1080 - zone[2], bottom * 1920 - zone[3])


def _line_height(box, image) -> float:
    """The short side of the box's own rectangle, as a fraction of the frame height. The upright box around it is
    taller than the line when the line is tilted, as two specks side by side on a slant are."""
    top_left, top_right, _, bottom_left = box.quad
    return min(math.dist(top_left, top_right), math.dist(top_left, bottom_left)) / image.shape[0]


def _held(flags: list) -> list:
    """The samples that are flagged together with a neighbor: a stretch of two or more in a row."""
    return [i for i, flag in enumerate(flags) if flag and (any(flags[i - 1:i]) or any(flags[i + 1:i + 2]))]


def _judge(media, samples):
    tolerance = media.spec.get("text.safe_zone", "tolerance", TOLERANCE)
    least = media.spec.get("text.safe_zone", "min_height", MIN_HEIGHT)
    sure = media.spec.get("text.safe_zone", "min_score", MIN_SCORE)
    sure_short = media.spec.get("text.safe_zone", "min_short_score", MIN_SHORT_SCORE)
    judged = [[box for box in sample.boxes if _line_height(box, sample.image) >= least] for sample in samples]
    if not any(judged):
        if any(sample.boxes for sample in samples):
            return skipped("the only text found is too small to judge")
        return skipped("no text found in the sampled frames")
    reader, lines = text.Reader(), {}

    def read(index, box):
        """The text of a box, or None when it cannot be read."""
        if (index, box) not in lines:
            line = reader.read(samples[index].image, box)
            count = sum(character.isalnum() for character in line.text)
            readable = count >= 2 and line.score >= (sure if count > 2 else max(sure, sure_short))
            lines[index, box] = line.text.strip() if readable else None
        return lines[index, box]

    margin = media.spec.get("text.safe_zone", "margin", MARGIN)
    expected = (f"no two samples in a row with text outside the safe zone by more than {tolerance:g} px "
                f"(on 1080x1920) or {margin:.0%} of its height")

    def slack(box) -> float:
        left, top, right, bottom = box.box
        return max(tolerance, margin * min((right - left) * 1080, (bottom - top) * 1920))

    worst = 0.0
    for level, result in (("hard", failed), ("strict", warned)):
        zone = media.spec.get("safe_zone", level)
        if not zone:
            continue
        out = []                                    # per sample: (px outside, words) of each text that sticks out
        for index, boxes in enumerate(judged):
            far = [(_outside(box, zone), box) for box in boxes]
            out.append([(over, read(index, box)) for over, box in far if over > slack(box) and read(index, box)])
        worst = max((over for found in out for over, _ in found), default=0.0)
        held = _held([bool(found) for found in out])
        if held:
            over, words = max((item for i in held for item in out[i]), key=lambda item: item[0])
            starts = [samples[i].time for i in held if i - 1 not in held]
            at = ", ".join(f"{time:.1f}s" for time in starts[:5])
            return result(f"text is outside the {level} safe zone at {at}: {words[:40]!r}", measured=round(over),
                          expected=expected)
    if not any(read(index, box) for index, boxes in enumerate(judged) for box in boxes):
        return skipped("something like text was found, but none of it could be read")
    return passed(measured=round(worst), expected=expected)


@check("text.safe_zone", category="text", summary="Text clear of the platform's buttons and captions", weight=1.5)
def safe_zone(media):
    video = media.video
    if abs(video.width / video.height - 9 / 16) > 0.02:
        return skipped(f"the platform zones are for 9:16, this video is {video.width}x{video.height}")
    try:
        return _judge(media, text.find(media))
    except models.ModelUnavailable as error:
        return skipped(str(error))

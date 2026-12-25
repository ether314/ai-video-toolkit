"""Can the viewer read the text, or is it under the platform's own buttons and captions? Text outside the strict
safe zone warns, outside the hard one fails (the `safe_zone` boxes of platforms.json, docs/research/platforms.md
section 1). The zones are for 9:16; other shapes are skipped.

A problem has to show in two samples in a row (see shorts/vision/text.py). Only what the reader makes out as at least
two letters or digits counts, so patterns the detector mistakes for text do not fail a video, and neither does writing
the model cannot read. Text in the footage itself (a sign, a label) counts like a caption: the check cannot tell
which text matters. Skipped, never passed, when a model is missing or no text can be judged.

All thresholds are guesses to tune on real results, overridable in platforms.json.

    text.safe_zone    tolerance 12 (px on 1080x1920 that a box may stick out: the detector's boxes are not exact)
                      margin 0.15 (of the text's height, allowed instead where that is more: the detector's box has
                      a margin around the letters that grows with their size)
                      min_height 0.015 (of the frame height; smaller text is not judged)
                      min_score 0.5 (the reader's confidence)
"""
from __future__ import annotations

from shorts import models
from shorts.checks import check, failed, passed, skipped, warned
from shorts.vision import text

TOLERANCE = 12
MARGIN = 0.15
MIN_HEIGHT = 0.015
MIN_SCORE = 0.5


def _outside(box, zone) -> float:
    """How far a box sticks out of the zone, in pixels of a 1080x1920 frame."""
    left, top, right, bottom = box.box
    return max(0.0, zone[0] - left * 1080, zone[1] - top * 1920, right * 1080 - zone[2], bottom * 1920 - zone[3])


def _held(flags: list) -> list:
    """The samples that are flagged together with a neighbor: a stretch of two or more in a row."""
    return [i for i, flag in enumerate(flags) if flag and (any(flags[i - 1:i]) or any(flags[i + 1:i + 2]))]


def _judge(media, samples):
    tolerance = media.spec.get("text.safe_zone", "tolerance", TOLERANCE)
    least = media.spec.get("text.safe_zone", "min_height", MIN_HEIGHT)
    sure = media.spec.get("text.safe_zone", "min_score", MIN_SCORE)
    judged = [[box for box in sample.boxes if box.height >= least] for sample in samples]
    if not any(judged):
        if any(sample.boxes for sample in samples):
            return skipped("the only text found is too small to judge")
        return skipped("no text found in the sampled frames")
    reader, lines = text.Reader(), {}

    def read(index, box):
        """The text of a box, or None when it cannot be read."""
        if (index, box) not in lines:
            line = reader.read(samples[index].image, box)
            readable = line.score >= sure and sum(character.isalnum() for character in line.text) >= 2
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

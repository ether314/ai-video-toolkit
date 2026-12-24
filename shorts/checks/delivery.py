"""Is the file the shape and length the platforms take?"""
from __future__ import annotations

from shorts.checks import check, failed, passed, warned


@check("delivery.frame", category="delivery", summary="9:16 and at least 1080x1920", weight=2.0)
def frame(media):
    v = media.video
    want_w = media.spec.get("delivery.frame", "width", 1080)
    want_h = media.spec.get("delivery.frame", "height", 1920)
    measured = f"{v.width}x{v.height}"
    expected = f"{want_w}x{want_h}"
    if abs(v.width / v.height - want_w / want_h) > 0.01:
        return failed("not vertical 9:16", measured=measured, expected=expected, fixes=("picture.reframe",))
    if v.width < want_w * 0.66:
        return failed("too small to look sharp", measured=measured, expected=expected, fixes=("picture.upscale",))
    if v.width < want_w:
        return warned("below full resolution", measured=measured, expected=expected, fixes=("picture.upscale",))
    return passed(measured=measured, expected=expected)


@check("delivery.duration", category="delivery", summary="Within the length that gets finished", weight=1.5)
def duration(media):
    low = media.spec.get("delivery.duration", "min_s", 6.0)
    ideal = media.spec.get("delivery.duration", "ideal_max_s", 60.0)
    shortest = media.spec.get("delivery.duration", "hard_min_s", 3.0)
    hard = media.spec.get("delivery.duration", "max_s", 180.0)
    seconds = round(media.duration, 2)
    expected = f"{low:g}-{ideal:g} s"
    if seconds < shortest or seconds > hard:
        return failed("length the platform will not take", measured=seconds, expected=f"{shortest:g}-{hard:g} s")
    if seconds < low or seconds > ideal:
        return warned("outside the length that tends to be watched to the end", measured=seconds, expected=expected)
    return passed(measured=seconds, expected=expected)


@check("delivery.frame_rate", category="delivery", summary="A steady 24 to 60 fps")
def frame_rate(media):
    fps = round(media.video.fps, 2)
    low = media.spec.get("delivery.frame_rate", "min_fps", 23.9)
    high = media.spec.get("delivery.frame_rate", "max_fps", 60.1)
    if not low <= fps <= high:
        return failed("unusual frame rate", measured=fps, expected=f"{low:g}-{high:g}")
    return passed(measured=fps)

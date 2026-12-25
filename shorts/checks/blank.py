"""Black or empty pictures, which read as a broken video and lose the viewer."""
from __future__ import annotations

from shorts.checks import check, failed, passed, warned


def blank_times(media, fps: float = 8.0) -> list[float]:
    """Times at which the picture is near black or near one flat color."""
    times, frames = media.frames(fps=fps, width=135)
    return [float(t) for t, frame in zip(times, frames)
            if frame.mean() < 14 or frame.reshape(-1, 3).std(axis=0).max() < 4]


@check("picture.blank", category="picture", summary="No black or flat frames", weight=1.5)
def blank(media):
    times, frames = media.frames(fps=8.0, width=135)
    if len(times) == 0:
        # Nothing was decoded, so the picture was never looked at: that is not a pass.
        return failed("no picture frames could be decoded, so the picture was not checked",
                      expected="at least one frame")
    empty = blank_times(media)
    if not empty:
        return passed(measured=0.0)
    share = len(empty) / max(len(frames), 1)
    message = f"blank picture at {', '.join(f'{t:.1f}s' for t in empty[:5])}"
    if empty[0] < 0.2:
        return failed(message + " (the very first frame)", measured=round(share, 3), expected="0",
                      fixes=("picture.trim_blank",))
    result = failed if share > media.spec.get("picture.blank", "fail_share", 0.08) else warned
    return result(message, measured=round(share, 3), expected="0", fixes=("picture.trim_blank",))

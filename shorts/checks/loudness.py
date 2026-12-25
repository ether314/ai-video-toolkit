"""Is the sound at the level the platforms play, without clipping?"""
from __future__ import annotations

import re
import subprocess

from shorts.checks import check, failed, passed, warned


def measure(media) -> dict:
    """Integrated loudness (LUFS) and true peak (dBTP) by ffmpeg's EBU R128 meter.

    lufs is None for measured silence; lufs_measured is False when ffmpeg printed no loudness line at all.
    true_peak is -inf for silence and None when ffmpeg printed no Peak line, so no case looks like another."""
    def make():
        out = subprocess.run(
            ["ffmpeg", "-hide_banner", "-nostats", "-nostdin", "-i", str(media.path), "-map", "0:a:0",
             "-af", "ebur128=peak=true:framelog=verbose", "-f", "null", "-"],
            capture_output=True, encoding="utf-8", errors="replace",
        )
        if out.returncode != 0:
            raise RuntimeError(f"ffmpeg failed: {out.stderr.strip()[-300:]}")
        summary = out.stderr.split("Summary:")[-1]
        loud = re.search(r"I:\s+(-?[\d.]+) LUFS", summary)
        peak = re.search(r"Peak:\s+(-?[\d.]+|-inf) dBFS", summary)
        # ffmpeg reports silence as -70 LUFS (the gate); no I: line at all means nothing was measured.
        lufs = float(loud.group(1)) if loud and float(loud.group(1)) > -69.0 else None
        # -inf is a measured silence; None means ffmpeg printed no Peak line at all.
        dbtp = float(peak.group(1)) if peak else None
        return {"lufs": lufs, "lufs_measured": loud is not None, "true_peak": dbtp}
    return media.cached("loudness", make)


@check("audio.loudness", category="audio", summary="Loudness near -14 LUFS", needs=("audio",), weight=1.5)
def loudness(media):
    target = media.spec.get("audio.loudness", "target_lufs", -14.0)
    close = media.spec.get("audio.loudness", "pass_within", 2.0)
    far = media.spec.get("audio.loudness", "fail_beyond", 6.0)
    measured = measure(media)
    lufs = measured["lufs"]
    expected = f"{target:g} LUFS +/- {close:g}"
    if not measured["lufs_measured"]:
        # ffmpeg printed no loudness line: nothing was measured, so this is not a pass and not silence.
        return failed("no loudness was measured, so the level is unknown", expected=expected)
    if lufs is None:
        return failed("the audio track is silent", expected=expected)
    if abs(lufs - target) <= close:
        return passed(measured=lufs, expected=expected)
    result = failed if abs(lufs - target) > far else warned
    return result("too quiet" if lufs < target else "too loud", measured=lufs, expected=expected,
                  fixes=("audio.normalize",))


@check("audio.true_peak", category="audio", summary="Peaks leave headroom for re-encoding", needs=("audio",))
def true_peak(media):
    ceiling = media.spec.get("audio.true_peak", "max_dbtp", -1.0)
    peak = measure(media)["true_peak"]
    if peak is None:
        # ffmpeg printed no peak line: nothing was measured, so this is not a pass.
        return failed("no true peak was measured, so the peak level is unknown", expected=f"<= {ceiling:g} dBTP")
    if peak == float("-inf"):
        # Digital silence was measured; it cannot exceed the ceiling (audio.loudness reports the silence).
        return passed("the track is silent, so no peak exceeds the ceiling", expected=f"<= {ceiling:g} dBTP")
    if peak <= ceiling:
        return passed(measured=peak, expected=f"<= {ceiling:g} dBTP")
    result = failed if peak > 0 else warned
    return result("peaks may distort after upload", measured=peak, expected=f"<= {ceiling:g} dBTP",
                  fixes=("audio.normalize",))

"""The free test cases. Each takes the measures of a clip and what was expected of it, and returns
pass, warn, fail or skip with the reason and, where it helps, the seconds to look at.

The thresholds are starting points tuned on synthetic clips. A human verdict saved as a case
(see cases.py) is what shows when one of them is wrong.
"""
from __future__ import annotations

import difflib
import json
import math
import re
import shutil
import statistics
import subprocess
from pathlib import Path

from .measure import THUMB

PASS, WARN, FAIL, SKIP = "pass", "warn", "fail", "skip"
CATEGORIES = {
    "technical": "Technical defects",
    "speech": "Speech and captions",
    "hold": "Holds viewers",
    "looks": "Looks fake",
    "format": "Format for TikTok",
}
BROKEN = ("technical", "speech", "looks")      # something is wrong with the picture or sound itself
FORMAT_CHECKS = ("format", "bars", "loudness", "length")   # it only needs reshaping or a level change to post
CONDITION = {PASS: "no flaws found", WARN: "possible flaw", FAIL: "BROKEN"}
SHAPE = {PASS: "format ok", WARN: "small format issue", FAIL: "WRONG FORMAT"}
FIGHTFLOW = Path(__file__).resolve().parent.parent / "fightflow" / "bin" / "fightflow.cjs"

T = {
    "freeze_block": 2.0,        # biggest block change (0-255) below which two moments show the same picture
    "grain_times": 1.5, "grain_block_max": 9.0,  # ... raised when grain makes every block flicker about
    "bars_warn": 0.02, "bars_fail": 0.10,                           # share of one side that is always black
    "bars_dark": 32,            # nine tenths of the picture darker than this: bars cannot be told from the scene
    "color_same_picture": 0.9,  # how alike the first and last pictures' light and dark must be to compare color
    "color_shift": 8.0,         # change of average color (0-255) within the same picture that is worth a warning
    "av_warn_s": 0.25, "av_fail_s": 0.75,                           # sound and picture of different length
    "freeze_warn_s": 0.5, "freeze_fail_s": 1.0, "freeze_fail_share": 0.10,
    "blank_fail_s": 0.25,
    "blank_black": 24,          # 90th percentile below this: nine tenths of the picture is black
    "blank_lifted": 40,         # ... or below this while the average is below blank_black
    "blank_range": 40,          # darkest to brightest, in light and color (0-255), below which a frame shows nothing
    "flicker_step": 4.0, "flicker_warn": 3, "flicker_fail": 6,     # brightness reversals inside one second
    "cut_score": 14.0,          # ffmpeg scene-change score (0-100)
    "blur_warn": 1.4, "blur_fail": 1.8,                             # times the clip's own typical blur
    "dead_air_warn_s": 2.0, "dead_air_fail_s": 4.0,
    "true_peak_warn": 0.0, "true_peak_fail": 1.0,
    "lufs_low": -18.0, "lufs_high": -10.0, "lufs_silent": -40.0,
    "duration_slack_s": 0.75,
    "min_width": 704, "min_fps": 20.0, "aspect_slack": 0.03,         # many models render 1280x704
    "opening_motion_warn": 1.0, "opening_motion_fail": 0.4,
    "drift_block": 2.5,         # first against last picture (biggest block, 0-255): less than this and nothing moved
    "creep_times": 3.0, "creep_block": 0.4,   # a slow steady drift: this much more in half a second than in a moment
    "opening_changes": 3,       # this many sudden changes in the first second are movement; fewer are jumps
    "opening_wait": 0.75,       # and it has to start within this many seconds
    "first_sound_warn_s": 0.7, "first_sound_fail_s": 1.5,
    "loop_pass": 12.0, "loop_fail": 30.0,                           # mean difference of first and last frame
    "script_warn": 0.85, "script_fail": 0.6,
    "pace_low": 1.5, "pace_high": 3.6,                              # spoken words per second
    "sync_warn_s": 0.12, "sync_fail_s": 0.25,
    "caption_cps": 25.0, "caption_min_s": 0.25,
}


# What each check is called once it has found something. Its title says what should be true, which in a list
# of problems would read as the opposite ("broken: Picture never freezes").
PROBLEMS = {
    "format": "Size, shape or frame rate is off",
    "duration": "Length is not what was asked for",
    "decode": "File is damaged",
    "bars": "Black bars",
    "av_length": "Sound and picture differ in length",
    "frozen": "Picture freezes",
    "blank": "Blank frames",
    "flicker": "Flicker",
    "cuts": "A cut the plan did not ask for",
    "sharpness": "Picture turns soft",
    "audio": "Sound is missing",
    "dead_air": "Dead air",
    "clipping": "Audio clips",
    "loudness": "Volume is off for phones",
    "flow": "Fight cuts do not flow",
    "script": "Words differ from the script",
    "pace": "Speech is too fast or too slow",
    "ending": "Speech is cut off at the end",
    "lip_sync": "Voice and lips are out of step",
    "captions": "Captions are hard to read",
    "opening_motion": "Slow to get moving",
    "opening_sound": "Starts silent",
    "loop": "The loop point shows",
    "color": "Color shifts",
    "length": "Length is unusual for this kind of video",
    "looks_body": "Arms, legs or body look wrong",
    "looks_hands": "Hands look wrong",
    "looks_teeth": "Teeth or mouth look wrong",
    "looks_face": "Faces look wrong",
    "looks_identity": "The person or character changes",
    "looks_text": "Garbled text",
    "looks_morphing": "Something melts or morphs",
    "looks_objects": "Something appears, vanishes or is incomplete",
    "looks_blur": "A part turns soft or smeared",
    "looks_physics": "Contact or physics is wrong",
}


def result(check_id: str, category: str, title: str, status: str, detail: str, times: list | None = None) -> dict:
    return {
        "id": check_id, "category": category, "title": title, "status": status, "detail": detail,
        "times": [[round(a, 2), round(b, 2)] for a, b in (times or [])],
    }


def _spans(frames: list[dict], test, step: float) -> list[tuple[float, float]]:
    """Stretches of consecutive frames for which `test` holds, as (start, end) seconds."""
    spans, start = [], None
    for i, frame in enumerate(frames):
        if test(i, frame):
            if start is None:
                start = frame["t"]
        elif start is not None:
            spans.append((start, frame["t"]))
            start = None
    if start is not None:
        spans.append((start, frames[-1]["t"] + step))
    return spans


def _step(frames: list[dict]) -> float:
    return (frames[-1]["t"] - frames[0]["t"]) / (len(frames) - 1) if len(frames) > 1 else 1 / 24


def _inside(t: float, windows: list) -> bool:
    return any(a <= t <= b for a, b in windows)


def _listing(spans: list[tuple[float, float]], limit: int = 4) -> str:
    text = ", ".join(f"{a:.1f}-{b:.1f}s" for a, b in spans[:limit])
    return text + (f" and {len(spans) - limit} more" if len(spans) > limit else "")


# --------------------------------------------------------------------------- technical
def check_format(m: dict, spec: dict) -> dict:
    info = m["info"]
    bad, soft = [], []
    aspect = spec.get("aspect")
    if aspect and info["height"]:
        want_w, want_h = (float(x) for x in aspect.split(":"))
        if abs(info["width"] / info["height"] - want_w / want_h) / (want_w / want_h) > T["aspect_slack"]:
            bad.append(f"shape is {info['width']}x{info['height']}, not {aspect}")
    if min(info["width"], info["height"]) < T["min_width"]:
        bad.append(f"short side is {min(info['width'], info['height'])}px (want {T['min_width']} or more)")
    if info["fps"] and info["fps"] < T["min_fps"]:
        soft.append(f"only {info['fps']:g} frames a second")
    status = FAIL if bad else WARN if soft else PASS
    detail = "; ".join(bad + soft) or f"{info['width']}x{info['height']} at {info['fps']:g} fps"
    return result("format", "format", "Size and shape", status, detail)


def check_duration(m: dict, spec: dict) -> dict:
    got, want = m["info"]["duration"], spec.get("duration")
    if not want:
        return result("duration", "technical", "Length matches the request", SKIP, f"no expected length ({got:.1f}s)")
    status = PASS if abs(got - want) <= T["duration_slack_s"] else FAIL
    return result("duration", "technical", "Length matches the request", status, f"{got:.1f}s, expected {want:g}s")


def check_decode(m: dict, spec: dict) -> dict:
    lines = [ln for ln in m["decode_errors"].splitlines() if ln.strip()]
    status = PASS if not lines else WARN if len(lines) <= 5 else FAIL
    detail = "decodes cleanly" if not lines else f"{len(lines)} decoder message(s), first: {lines[0][:160]}"
    return result("decode", "technical", "File decodes cleanly", status, detail)


def check_bars(m: dict, spec: dict) -> dict:
    title = "No black bars"
    info, last = m["info"], m["frames"][-1]
    if not last["crop_w"] or not last["crop_h"] or last["crop_w"] <= 0 or last["crop_h"] <= 0:
        return result("bars", "format", title, SKIP, "the picture is too dark to tell")
    # Each direction on its own, and the worse of the two counts. Padding sits on both sides; a dark sky
    # sits on one, and must not borrow the "both sides" of a thin edge in the other direction.
    found = []                                  # (how bad, share of the frame, status, detail)
    for size, kept, offset, where in (("width", "crop_w", "crop_x", "left and right"),
                                      ("height", "crop_h", "crop_y", "top and bottom")):
        total = info[size]
        before = max(last[offset] or 0, 0)
        after = max(total - before - last[kept], 0)
        paired, either = min(before, after) * 2 / total, (before + after) / total
        if paired > T["bars_warn"] and either > T["bars_fail"]:
            found.append((2, either, FAIL, f"{either:.0%} of the frame is black bars ({where})"))
        elif paired > T["bars_warn"]:
            found.append((1, either, WARN, f"{either:.0%} of the frame is black bars ({where})"))
        elif either > T["bars_warn"]:
            found.append((1, either, WARN,
                          f"{either:.0%} of the frame along one edge is always black (a bar, or just a dark scene)"))
    if not found:
        return result("bars", "format", title, PASS, "the picture fills the frame")
    # In a picture that is nearly all black, the edge of what can be seen is not the edge of a bar.
    bright = [f["high"] for f in m["frames"] if f.get("high") is not None]
    if bright and statistics.median(bright) < T["bars_dark"]:
        return result("bars", "format", title, SKIP, "the picture is too dark to tell")
    _, _, status, detail = max(found)
    return result("bars", "format", title, status, detail)


def check_av_length(m: dict, spec: dict) -> dict:
    title = "Sound and picture are the same length"
    picture, sound = m["info"].get("video_seconds"), m["info"].get("audio_seconds")
    if picture is None or sound is None:
        return result("av_length", "technical", title, SKIP, "the file does not say how long each track is")
    gap = picture - sound
    status = FAIL if abs(gap) > T["av_fail_s"] else WARN if abs(gap) > T["av_warn_s"] else PASS
    detail = "they end together" if status == PASS else \
        f"the {'sound' if gap > 0 else 'picture'} ends {abs(gap):.1f}s early"
    start = max(min(picture, sound), 0.0)
    return result("av_length", "technical", title, status, detail,
                  [] if status == PASS else [(start, max(picture, sound))])


def _stretches(m: dict) -> tuple[list[tuple[float, float]], list[tuple[float, bool]]]:
    """(stretches in which the picture stands still, the moments it changed as (time, all at once)).

    A stretch lasts as long as the picture stays the same as at its start. Comparing only neighbors would
    call a slow zoom frozen, because each step of it is tiny. Comparing only with moments half a second away
    would miss a picture held in the middle of slow movement, which differs from both sides.
    """
    rate, start, moments = m["rate"], m["start"], m["moments"]
    spans, changes, anchor = [], [], 0
    for i in range(1, len(moments) + 1):
        if i < len(moments):
            floor, back = moments[i]
            limit = max(T["freeze_block"], min(T["grain_times"] * floor, T["grain_block_max"]))
            reach = min(i - anchor, len(back))              # back[] only goes half a second
            # in a longer stretch: the same as half a second ago and as a moment ago
            if back[reach - 1] < limit and (reach == i - anchor or back[0] < limit):
                continue
            changes.append((start + i / rate, back[0] >= limit))
        if i - anchor >= 2:                                 # the first showing of a picture is not a hold
            spans.append((start + (anchor + 1) / rate, start + i / rate))
        anchor = i
    return spans, changes


def _creeps(m: dict) -> bool:
    """Whether a picture that nowhere changes much in half a second still moves steadily, as in a very slow
    zoom. In a held picture the change over half a second is no more than from one moment to the next."""
    lags = len(m["moments"][0][1])
    step = statistics.median(back[0] for _, back in m["moments"][1:])
    over = [back[-1] for _, back in m["moments"][lags:]]
    return bool(over) and statistics.median(over) >= max(T["creep_times"] * step, T["creep_block"])


def _ends_differ(m: dict) -> bool:
    """Whether the last picture has moved from the first. A real drift has; a held picture whose keyframes
    are re-encoded every half second or so looks to be creeping, and has not."""
    first, last = m.get("first"), m.get("last")
    if not first or not last or len(first) != len(last):
        return False
    width, height = THUMB
    diff = [abs(a - b) for a, b in zip(first, last)]
    blocks = (sum(sum(diff[((y + dy) * width + x) * 3:((y + dy) * width + x + 4) * 3]) for dy in range(4)) / 48
              for y in range(0, height, 4) for x in range(0, width, 4))
    return max(blocks) >= T["drift_block"]


def check_frozen(m: dict, spec: dict) -> dict:
    length = m["info"]["duration"]
    end_hold = spec.get("end_hold", 0.0)
    spans = [(a, b) for a, b in _stretches(m)[0]
             if b - a >= T["freeze_warn_s"] - 1e-6 and not (end_hold and a >= length - end_hold)]
    if not spans:
        return result("frozen", "technical", "Picture never freezes", PASS, "no held frames")
    total = sum(b - a for a, b in spans)
    longest = max(b - a for a, b in spans)
    status = FAIL if longest >= T["freeze_fail_s"] or total >= T["freeze_fail_share"] * length else WARN
    detail = f"picture stands still for {total:.1f}s: {_listing(spans)}"
    # Never changes much, yet it is not a repeated frame, and it has got somewhere by the end.
    if longest >= 0.97 * length and _creeps(m) and _ends_differ(m):
        status, detail = WARN, "the picture barely moves from start to end (a very slow drift)"
    return result("frozen", "technical", "Picture never freezes", status, detail, spans)


def check_blank(m: dict, spec: dict) -> dict:
    spreads = [f["high"] - f["low"] for f in m["frames"] if f.get("high") is not None and f.get("low") is not None]
    usual = statistics.median(spreads) if spreads else 0.0

    # Black may still carry captions or a watermark, so it goes by nine tenths of the picture. The second rule is
    # for black that is not quite black, as many encoders and tape styles leave it.
    def is_black(f) -> bool:
        return f["high"] is not None and (f["high"] < T["blank_black"]
                                          or f["luma"] < T["blank_black"] and f["high"] < T["blank_lifted"])

    def blank(_, f):
        if f["luma"] is None:
            return False
        # White and flat go by the darkest against the brightest pixel: the 10th and 90th percentiles miss a subject
        # that fills less than a tenth of the picture (a figure on a white wall, a face in a dim room).
        # A picture can also be drawn in color alone, or be dim red on red: the colors must be flat too.
        empty = f.get("max") is not None and all(
            f.get(high) is None or f[high] - f[low] < T["blank_range"]
            for low, high in (("min", "max"), ("umin", "umax"), ("vmin", "vmax")))
        return is_black(f) or empty

    def washed(_, f):
        # One color in nine tenths of the picture, in a clip that is not normally like that. It may be a
        # dropout with a caption still on it, or a title card or a small figure on a plain wall.
        return f.get("high") is not None and f.get("low") is not None and f["high"] - f["low"] < 4 and usual >= 40

    step = _step(m["frames"])
    hard, every = ([(a, b) for a, b in _spans(m["frames"], test, step) if b - a >= 1.5 * step]
                   for test in (blank, lambda i, f: blank(i, f) or washed(i, f)))
    if not every:
        return result("blank", "technical", "No blank frames", PASS, "no black, white or flat frames")
    status = FAIL if any(b - a >= T["blank_fail_s"] for a, b in hard) else WARN
    detail = f"blank at {_listing(every)}" if hard else \
        f"nearly all one color at {_listing(every)}: a dropout, or a very plain picture"
    return result("blank", "technical", "No blank frames", status, detail, every)


def check_flicker(m: dict, spec: dict) -> dict:
    frames = m["frames"]
    reversals, previous = [], 0.0
    for before, after in zip(frames, frames[1:]):
        if before["luma"] is None or after["luma"] is None:
            continue
        step = after["luma"] - before["luma"]
        if abs(step) >= T["flicker_step"]:
            if previous * step < 0:
                reversals.append(after["t"])
            previous = step
        else:
            previous = 0.0
    worst, at = 0, 0.0
    for i, t in enumerate(reversals):
        count = sum(1 for u in reversals[i:] if u - t <= 1.0)
        if count > worst:
            worst, at = count, t
    status = FAIL if worst >= T["flicker_fail"] else WARN if worst >= T["flicker_warn"] else PASS
    detail = "brightness is steady" if status == PASS else f"brightness flickers {worst} times in a second from {at:.1f}s"
    return result("flicker", "technical", "No flicker", status, detail, [] if status == PASS else [(at, at + 1.0)])


def check_cuts(m: dict, spec: dict) -> dict:
    title = "No cut the plan did not ask for"
    found = [f["t"] for f in m["frames"][1:] if f["change"] >= T["cut_score"]]
    cuts: list[float] = []
    for t in found:
        if not cuts or t - cuts[-1] > 0.3:
            cuts.append(t)
    if not spec.get("single_take"):
        return result("cuts", "technical", title, SKIP, f"not expected to be one take ({len(cuts)} hard changes seen)")
    windows = spec.get("change_windows") or []
    extra = [t for t in cuts if not _inside(t, windows)]
    if not extra:
        note = f" ({len(cuts)} planned change(s) seen)" if cuts else ""
        return result("cuts", "technical", title, PASS, f"one continuous take{note}")
    spans = [(max(t - 0.2, 0.0), t + 0.2) for t in extra]
    return result("cuts", "technical", title, FAIL,
                  "the picture jumps at " + ", ".join(f"{t:.1f}s" for t in extra[:6]), spans)


def check_sharpness(m: dict, spec: dict) -> dict:
    title = "Picture stays sharp"
    samples: list[tuple[int, float, float]] = []                 # (shot, time, blur)
    shot = 0
    for index, frame in enumerate(m["frames"]):
        if index and frame["change"] >= T["cut_score"]:
            shot += 1
        if frame["blur"] is not None:
            samples.append((shot, frame["t"], frame["blur"]))
    if len(samples) < 12:
        return result("sharpness", "technical", title, SKIP, "not enough detail in the picture to measure")
    typical = statistics.median(value for _, _, value in samples)
    shots: dict[int, list[float]] = {}
    buckets: dict[tuple[int, int], list[float]] = {}
    for shot, t, value in samples:
        shots.setdefault(shot, []).append(value)
        buckets.setdefault((int(t * 2), shot), []).append(value)
    # A shot with a soft background is no fault: a stretch must be soft for its own shot as well as for the clip.
    sharp = {shot: sorted(values)[len(values) // 4] for shot, values in shots.items()}
    worst_ratio, soft = 1.0, []
    for (bucket, shot), values in sorted(buckets.items()):
        level, usual = statistics.median(values), max(typical, sharp[shot])
        ratio = level / usual if usual > 0 else 1.0
        if ratio >= T["blur_warn"] and level - usual >= 1.0:
            soft.append((bucket / 2, bucket / 2 + 0.5))
            worst_ratio = max(worst_ratio, ratio)
    merged: list[tuple[float, float]] = []
    for a, b in soft:
        if merged and a - merged[-1][1] < 0.01:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    if not merged:
        return result("sharpness", "technical", title, PASS, f"blur stays near {typical:.1f}")
    status = FAIL if worst_ratio >= T["blur_fail"] else WARN
    return result("sharpness", "technical", title, status,
                  f"turns soft ({worst_ratio:.1f}x the usual blur) at {_listing(merged)}", merged)


def check_audio(m: dict, spec: dict) -> dict:
    title = "Has sound"
    # One of our own renders without sound is broken. A silent clip from elsewhere only needs sound before posting.
    category = "technical" if spec.get("from_run") else "format"
    if m["audio"] is None:
        status = FAIL if spec.get("expect_audio", True) else SKIP
        return result("audio", category, title, status, "there is no audio track")
    if _mute(m):
        return result("audio", category, title, FAIL, "the audio track is silent")
    return result("audio", category, title, PASS, "audio is present")


def _mute(m: dict) -> bool:
    """There is a sound track, and nothing on it."""
    lufs = m["audio"]["lufs"]
    return lufs is None or lufs < T["lufs_silent"]


def check_dead_air(m: dict, spec: dict) -> dict:
    title = "No dead air"
    if m["audio"] is None:
        return result("dead_air", "technical", title, SKIP, "no audio track")
    if _mute(m) and not spec.get("from_run"):              # a silent clip from elsewhere: that is "Has sound"'s job
        return result("dead_air", "technical", title, SKIP, "the whole track is silent")
    spans = [(a, b) for a, b in m["audio"]["silences"] if b - a >= T["dead_air_warn_s"]]
    if not spans:
        return result("dead_air", "technical", title, PASS, "no long silences")
    status = FAIL if max(b - a for a, b in spans) >= T["dead_air_fail_s"] else WARN
    return result("dead_air", "technical", title, status, f"silent at {_listing(spans)}", spans)


def check_clipping(m: dict, spec: dict) -> dict:
    title = "Audio does not clip"
    peak = (m["audio"] or {}).get("true_peak_db")
    if peak is None:
        return result("clipping", "technical", title, SKIP, "no audio to measure")
    status = FAIL if peak > T["true_peak_fail"] else WARN if peak > T["true_peak_warn"] else PASS
    return result("clipping", "technical", title, status, f"true peak {peak:+.1f} dBFS")


def check_loudness(m: dict, spec: dict) -> dict:
    title = "Loud enough for phones"
    lufs = (m["audio"] or {}).get("lufs")
    if lufs is None:
        return result("loudness", "format", title, SKIP, "no audio to measure")
    status = PASS if T["lufs_low"] <= lufs <= T["lufs_high"] else WARN
    return result("loudness", "format", title, status, f"{lufs:.1f} LUFS (apps aim for about -14)")


def check_flow(m: dict, spec: dict) -> dict:
    title = "Fight cuts flow"
    if spec.get("profile") != "fight":
        return result("flow", "technical", title, SKIP, "only for multi-shot action clips")
    node = shutil.which("node")
    if not node or not spec.get("video_path"):
        return result("flow", "technical", title, SKIP, "Node is needed for the fight-flow check")
    args = [node, str(FIGHTFLOW), "check", spec["video_path"], "--json"]
    if spec.get("fight_plan"):
        args += ["--plan", spec["fight_plan"]]
    done = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600)
    try:
        report = json.loads(done.stdout)["report"]
    except (ValueError, KeyError):
        return result("flow", "technical", title, SKIP, f"fight-flow could not run: {done.stderr.strip()[:200]}")
    problems = [p["text"] for p in report["problems"]]
    notes = [w["text"] for w in report["warnings"]]
    status = FAIL if problems else WARN if notes else PASS
    spans = [(max(c["t"] - 0.3, 0), c["t"] + 0.3) for c in report["cuts"] if c["label"] == "cold"]
    detail = " ".join(problems or notes) or f"{len(report['shots'])} shots, cuts land on movement"
    return result("flow", "technical", title, status, detail[:500], spans)


# --------------------------------------------------------------------------- speech and captions
def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower().replace("’", "'"))


def check_script(m: dict, spec: dict) -> dict:
    title = "Says the script"
    script, heard = spec.get("script"), spec.get("heard")
    if not script:
        return result("script", "speech", title, SKIP, "no script to compare with")
    if not heard:
        return result("script", "speech", title, SKIP, "needs speech-to-text (paid, a few cents)")
    want, got = _words(script), _words(" ".join(w["word"] for w in heard))
    matched = sum(b.size for b in difflib.SequenceMatcher(a=want, b=got, autojunk=False).get_matching_blocks())
    share = matched / len(want) if want else 0.0
    status = PASS if share >= T["script_warn"] else WARN if share >= T["script_fail"] else FAIL
    how = "is in the voice as placed on this cut" if spec.get("heard_placed") else "was heard"
    return result("script", "speech", title, status, f"{share:.0%} of the script {how}")


def check_pace(m: dict, spec: dict) -> dict:
    title = "Speaks at a natural pace"
    heard = spec.get("heard")
    if not heard or len(heard) < 5:
        return result("pace", "speech", title, SKIP, "needs speech-to-text word timing")
    talking = 0.0
    for i, word in enumerate(heard):
        gap = heard[i + 1]["start"] - word["end"] if i + 1 < len(heard) else 0.0
        talking += word["end"] - word["start"] + min(max(gap, 0.0), 0.5)     # long pauses are not talking
    rate = len(heard) / talking if talking else 0.0
    status = PASS if T["pace_low"] <= rate <= T["pace_high"] else WARN
    return result("pace", "speech", title, status, f"{rate:.1f} words a second while speaking")


def check_ending(m: dict, spec: dict) -> dict:
    title = "The last word is not cut off"
    heard = spec.get("heard")
    if not heard:
        return result("ending", "speech", title, SKIP, "needs speech-to-text word timing")
    length, last = m["info"]["duration"], heard[-1]
    cut = last["end"] > length - 0.1
    detail = f'"{str(last["word"])[:30]}" ends at {last["end"]:.1f}s of {length:.1f}s'
    return result("ending", "speech", title, WARN if cut else PASS, detail,
                  [(max(length - 1.0, 0.0), length)] if cut else [])


def check_lip_sync(m: dict, spec: dict) -> dict:
    title = "Voice matches the lips"
    worst = spec.get("sync_worst_s")
    if worst is None:
        return result("lip_sync", "speech", title, SKIP, "no sync report for this cut")
    status = PASS if worst <= T["sync_warn_s"] else WARN if worst <= T["sync_fail_s"] else FAIL
    return result("lip_sync", "speech", title, status, f"voice is at most {worst:.2f}s off the video's own speech")


def _ass_seconds(stamp: str) -> float:
    hours, minutes, seconds = stamp.split(":")
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def check_captions(m: dict, spec: dict) -> dict:
    title = "Captions readable and clear of app buttons"
    path = spec.get("captions_ass")
    if not path or not Path(path).is_file():
        return result("captions", "speech", title, SKIP, "no caption file for this cut")
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    size = {key: int(value) for key, value in re.findall(r"^PlayRes([XY]):\s*(\d+)", text, re.M)}
    problems, spans = [], []
    for name, rest in re.findall(r"^Style:\s*(Cap|Punch),(.*)$", text, re.M):
        fields = rest.split(",")
        # fields after the style name: ... 18 MarginL, 19 MarginR, 20 MarginV
        right, bottom = int(fields[19]), int(fields[20])
        if size.get("Y") and bottom < 0.18 * size["Y"]:
            problems.append(f"{name} text sits under the app's own caption area")
        if size.get("X") and right < 0.10 * size["X"]:
            problems.append(f"{name} text reaches under the app's right-hand buttons")
    for line in re.findall(r"^Dialogue:\s*(.*)$", text, re.M):
        fields = line.split(",", 9)
        if len(fields) < 10 or fields[3] not in ("Cap", "Punch"):
            continue
        start, end = _ass_seconds(fields[1]), _ass_seconds(fields[2])
        words = re.sub(r"\{[^}]*\}", "", fields[9]).replace("\\N", " ").strip()
        shown = end - start
        if shown < T["caption_min_s"] or len(words) / max(shown, 0.01) > T["caption_cps"]:
            spans.append((start, end))
    if spans:
        problems.append(f"{len(spans)} caption(s) flash by too fast to read")
    status = WARN if problems else PASS
    return result("captions", "speech", title, status, "; ".join(dict.fromkeys(problems)) or "readable and in the safe area",
                  spans)


# --------------------------------------------------------------------------- holds viewers
def check_opening_motion(m: dict, spec: dict) -> dict:
    title = "Moves in the first second"
    if len(m["moments"]) < 2:
        return result("opening_motion", "hold", title, SKIP, "clip is too short")
    end = m["start"] + 1.0
    first = [f["motion"] for f in m["frames"][1:] if f["t"] < end]
    level = statistics.fmean(first) if first else 0.0       # no new frame at all in that second
    found = [(t, at_once) for t, at_once in _stretches(m)[1] if t < end]
    changes = [at_once for _, at_once in found]
    # Movement builds up bit by bit, or keeps coming. A talking head on a still background barely moves the
    # average over the frame, but it does this; a photo with one caption popping up, or one jump, does not.
    # Nor does it count when it only starts as the first second ends.
    waited = not found or found[0][0] - m["start"] > T["opening_wait"]
    if not waited and (not all(changes) or len(changes) >= T["opening_changes"]):
        detail = "something moves in the first second" if level < T["opening_motion_warn"] \
            else f"movement {level:.1f} in the first second"
        return result("opening_motion", "hold", title, PASS, detail)
    status = FAIL if level < T["opening_motion_fail"] else WARN
    detail = f"movement {level:.1f} in the first second (nearly still)" if level < T["opening_motion_warn"] \
        else f"the picture is still until {found[0][0]:.1f}s" if found and waited \
        else f"only {len(changes)} sudden change(s) in the first second, otherwise still"
    return result("opening_motion", "hold", title, status, detail, [(0.0, 1.0)])


def check_opening_sound(m: dict, spec: dict) -> dict:
    title = "Sound starts at once"
    if m["audio"] is None:
        return result("opening_sound", "hold", title, SKIP, "no audio track")
    if _mute(m) and not spec.get("from_run"):
        return result("opening_sound", "hold", title, SKIP, "the whole track is silent")
    silences = m["audio"]["silences"]
    first = silences[0][1] if silences and silences[0][0] <= 0.05 else 0.0
    status = FAIL if first > T["first_sound_fail_s"] else WARN if first > T["first_sound_warn_s"] else PASS
    return result("opening_sound", "hold", title, status, f"first sound at {first:.1f}s",
                  [] if status == PASS else [(0.0, first)])


def _light_and_color(a: int, b: int, c: int) -> tuple[float, float, float]:
    """A pixel (or a difference of two) as brightness, and its blueness and redness apart from brightness."""
    light = 0.299 * a + 0.587 * b + 0.114 * c
    return light, c - light, a - light


def _pixels(thumb) -> zip:
    return zip(*(iter(thumb),) * 3)


def _alike(a: list[float], b: list[float]) -> float:
    """How alike two pictures' light and dark are: 1 the same, 0 unrelated or plain."""
    # statistics.correlation would do, but Python 3.9 lacks it
    mean_a, mean_b = statistics.fmean(a), statistics.fmean(b)
    a, b = [x - mean_a for x in a], [y - mean_b for y in b]
    size = math.hypot(*a) * math.hypot(*b)
    return sum(x * y for x, y in zip(a, b)) / size if size else 0.0


def check_loop(m: dict, spec: dict) -> dict:
    title = "Ends where it began (loops)"
    first, last = m.get("first"), m.get("last")
    if not spec.get("loop"):
        return result("loop", "hold", title, SKIP, "this clip is not meant to loop")
    if not first or not last or len(first) != len(last):
        return result("loop", "hold", title, SKIP, "the first and last frames could not be read")
    # Brightness and color apart, and the worse of the two: equally bright pictures can differ in color alone.
    light = color = 0.0
    for pixel in _pixels([a - b for a, b in zip(first, last)]):
        brightness, blue, red = _light_and_color(*pixel)
        light += abs(brightness)
        color += max(abs(red), abs(blue))
    gap = max(light, color) * 3 / len(first)
    status = PASS if gap <= T["loop_pass"] else WARN if gap <= T["loop_fail"] else FAIL
    end = m["info"]["duration"]
    return result("loop", "hold", title, status, f"first and last frames differ by {gap:.0f} of 255",
                  [] if status == PASS else [(max(end - 1.0, 0.0), end)])


def check_color(m: dict, spec: dict) -> dict:
    """Long generations drift in color. Only the same picture from start to end can be compared: in any
    other clip the color changes with what is in it. Warns only."""
    title = "Color holds steady"
    first, last = m.get("first"), m.get("last")
    if spec.get("single_take") is False:
        return result("color", "technical", title, SKIP, "not one take, so the color may change on purpose")
    if not first or not last or len(first) != len(last):
        return result("color", "technical", title, SKIP, "the first and last frames could not be read")
    light = [[_light_and_color(*pixel)[0] for pixel in _pixels(thumb)] for thumb in (first, last)]
    if _alike(*light) < T["color_same_picture"]:
        return result("color", "technical", title, SKIP,
                      "the first and last pictures differ too much to compare their color")
    # The color of a typical pixel, not the average: something colorful coming into view is not a drift.
    shifts = [math.hypot(0.564 * blue, 0.713 * red) for _, blue, red in
              (_light_and_color(*pixel) for pixel in _pixels([a - b for a, b in zip(first, last)]))]
    if statistics.median(shifts) < T["color_shift"]:
        return result("color", "technical", title, PASS, "the same color at the start and the end")
    end = m["info"]["duration"]
    return result("color", "technical", title, WARN,
                  "the same picture ends in a different color than it began", [(max(end - 1.0, 0.0), end)])


def check_length(m: dict, spec: dict) -> dict:
    title = "Length suits the format"
    got, typical = m["info"]["duration"], spec.get("typical_seconds")
    if spec.get("probe"):
        return result("length", "format", title, SKIP, "a probe is only a short test")
    if typical:
        status = PASS if 0.6 * typical <= got <= 1.6 * typical else WARN
        return result("length", "format", title, status, f"{got:.0f}s; this theme usually runs about {typical}s")
    status = PASS if 5 <= got <= 60 else WARN
    return result("length", "format", title, status, f"{got:.0f}s")


FREE_CHECKS = [
    check_format, check_bars, check_duration, check_decode, check_av_length, check_frozen, check_blank, check_flicker, check_cuts,
    check_sharpness, check_audio, check_dead_air, check_clipping, check_loudness, check_flow,
    check_script, check_pace, check_ending, check_lip_sync, check_captions,
    check_opening_motion, check_opening_sound, check_loop, check_length, check_color,
]


def _worst(results: list[dict], categories: tuple) -> str:
    states = {r["status"] for r in results if r["category"] in categories}
    return FAIL if FAIL in states else WARN if WARN in states else PASS


def judged(results: list[dict]) -> dict:
    """Three separate answers: is it broken, does its format fit, and will it hold viewers."""
    return {"verdict": _worst(results, BROKEN), "format_verdict": _worst(results, ("format",)),
            "hook_verdict": _worst(results, ("hold",))}


def summary(report: dict) -> str:
    """The three answers in words."""
    condition = CONDITION[report["verdict"]]
    if report["verdict"] == PASS and "looks" in report.get("unchecked", []):
        condition = "passes free checks"                  # nobody has looked for anatomy or text flaws yet
    text = f"{condition}, {SHAPE[report['format_verdict']]}"
    return text + (", may lose viewers" if report["hook_verdict"] != PASS else "")


def unchecked(results: list[dict]) -> list[str]:
    """Categories in which nothing was actually checked. A clip is never "passing" these."""
    done = {r["category"] for r in results if r["status"] != SKIP}
    return [category for category in CATEGORIES if category not in done]


def run_free(measures: dict, spec: dict) -> list[dict]:
    return [check(measures, spec) for check in FREE_CHECKS]

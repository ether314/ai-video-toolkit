"""The free test cases. Each takes the measures of a clip and what was expected of it, and returns
pass, warn, fail or skip with the reason and, where it helps, the seconds to look at.

The thresholds are starting points tuned on synthetic clips. A human verdict saved as a case
(see cases.py) is what shows when one of them is wrong.
"""
from __future__ import annotations

import difflib
import json
import re
import shutil
import statistics
import subprocess
from pathlib import Path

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
    "freeze_block": 3.0,        # biggest block change (0-255) below which two frames are the same picture
    "bars_warn": 0.02, "bars_fail": 0.10,                           # share of one side that is always black
    "av_warn_s": 0.25, "av_fail_s": 0.75,                           # sound and picture of different length
    "freeze_warn_s": 0.5, "freeze_fail_s": 1.0, "freeze_fail_share": 0.10,
    "blank_fail_s": 0.25,
    "flicker_step": 4.0, "flicker_warn": 3, "flicker_fail": 6,     # brightness reversals inside one second
    "cut_score": 14.0,          # ffmpeg scene-change score (0-100)
    "blur_warn": 1.4, "blur_fail": 1.8,                             # times the clip's own typical blur
    "dead_air_warn_s": 2.0, "dead_air_fail_s": 4.0,
    "true_peak_warn": 0.0, "true_peak_fail": 1.0,
    "lufs_low": -18.0, "lufs_high": -10.0, "lufs_silent": -40.0,
    "duration_slack_s": 0.75,
    "min_width": 704, "min_fps": 20.0, "aspect_slack": 0.03,         # many models render 1280x704
    "opening_motion_warn": 1.0, "opening_motion_fail": 0.4,
    "first_sound_warn_s": 0.7, "first_sound_fail_s": 1.5,
    "loop_pass": 12.0, "loop_fail": 30.0,                           # mean difference of first and last frame
    "script_warn": 0.85, "script_fail": 0.6,
    "pace_low": 1.5, "pace_high": 3.6,                              # spoken words per second
    "sync_warn_s": 0.12, "sync_fail_s": 0.25,
    "caption_cps": 25.0, "caption_min_s": 0.25,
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
    # (share of each side, share of both together). Padding sits on both sides; a dark sky sits on one.
    axes = []
    for size, kept, offset in (("width", "crop_w", "crop_x"), ("height", "crop_h", "crop_y")):
        total = info[size]
        before = max(last[offset] or 0, 0)
        after = max(total - before - last[kept], 0)
        axes.append((min(before, after) * 2 / total, (before + after) / total))
    paired, either = max(a[0] for a in axes), max(a[1] for a in axes)
    where = "left and right" if axes[0][1] > axes[1][1] else "top and bottom"
    if paired > T["bars_warn"]:
        status = FAIL if either > T["bars_fail"] else WARN
        detail = f"{either:.0%} of the frame is black bars ({where})"
    elif either > T["bars_warn"]:
        status = WARN
        detail = f"{either:.0%} of the frame along one edge is always black (a bar, or just a dark scene)"
    else:
        status, detail = PASS, "the picture fills the frame"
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


def _held(frames: list[dict]) -> list[dict]:
    """Marks the frames of a picture that is really standing still.

    Frame-to-frame alone would call a slow zoom frozen, because each step of it is tiny. So inside each
    run of near-identical frames, frames half a second apart have to match as well.
    """
    limit = T["freeze_block"]
    still = [f["block"] is not None and f["block"] < limit for f in frames]
    gap = next((i for i, f in enumerate(frames) if f["drift"] is not None), 0)
    marked = [{"t": f["t"], "held": False} for f in frames]
    start = 0
    while start < len(frames):
        end = start
        while end < len(frames) and still[end]:
            end += 1
        for i in range(start, end):                 # frames start-1 .. end-1 each repeat the one before
            apart = []
            if gap and i - gap >= start - 1:
                apart.append(frames[i]["drift"])
            if gap and i + gap < end:
                apart.append(frames[i + gap]["drift"])
            marked[i]["held"] = not apart or any(d is not None and d < limit for d in apart)
        start = end + 1
    return marked


def check_frozen(m: dict, spec: dict) -> dict:
    frames, length = m["frames"], m["info"]["duration"]
    spans = _spans(_held(frames), lambda i, f: f["held"], _step(frames))
    end_hold = spec.get("end_hold", 0.0)
    spans = [(a, b) for a, b in spans if b - a >= T["freeze_warn_s"] and not (end_hold and a >= length - end_hold)]
    if not spans:
        return result("frozen", "technical", "Picture never freezes", PASS, "no held frames")
    total = sum(b - a for a, b in spans)
    longest = max(b - a for a, b in spans)
    status = FAIL if longest >= T["freeze_fail_s"] or total >= T["freeze_fail_share"] * length else WARN
    return result("frozen", "technical", "Picture never freezes", status,
                  f"picture stands still for {total:.1f}s: {_listing(spans)}", spans)


def check_blank(m: dict, spec: dict) -> dict:
    def blank(_, f):
        if f["luma"] is None:
            return False
        black = f["luma"] < 24 and (f["high"] or 0) < 40
        white = f["luma"] > 225 and (f["low"] or 0) > 200
        flat = f["high"] is not None and f["low"] is not None and f["high"] - f["low"] < 4
        return black or white or flat

    step = _step(m["frames"])
    spans = [(a, b) for a, b in _spans(m["frames"], blank, step) if b - a >= 1.5 * step]
    if not spans:
        return result("blank", "technical", "No blank frames", PASS, "no black, white or flat frames")
    status = FAIL if max(b - a for a, b in spans) >= T["blank_fail_s"] else WARN
    return result("blank", "technical", "No blank frames", status, f"blank at {_listing(spans)}", spans)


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
    samples = [(f["t"], f["blur"]) for f in m["frames"] if f["blur"] is not None]
    if len(samples) < 12:
        return result("sharpness", "technical", title, SKIP, "not enough detail in the picture to measure")
    typical = statistics.median(value for _, value in samples)
    buckets: dict[int, list[float]] = {}
    for t, value in samples:
        buckets.setdefault(int(t * 2), []).append(value)
    worst_ratio, soft = 1.0, []
    for bucket, values in sorted(buckets.items()):
        level = statistics.median(values)
        ratio = level / typical if typical > 0 else 1.0
        if ratio >= T["blur_warn"] and level - typical >= 1.0:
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
    return result("script", "speech", title, status, f"{share:.0%} of the script was heard")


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
    first = [f["motion"] for f in m["frames"][1:] if f["t"] < 1.0]
    if not first:
        return result("opening_motion", "hold", title, SKIP, "clip is too short")
    level = statistics.fmean(first)
    # A talking head on a still background barely moves the average, but one place in it moves plenty.
    local = [max(f["block"] or 0.0, f["drift"]) for f in m["frames"] if f["t"] < 1.0 and f["drift"] is not None]
    local = statistics.median(local) if local else 0.0
    status = FAIL if level < T["opening_motion_fail"] else WARN if level < T["opening_motion_warn"] else PASS
    if status != PASS and local >= T["freeze_block"]:
        return result("opening_motion", "hold", title, PASS, "something moves in the first second")
    detail = f"movement {level:.1f} in the first second" + ("" if status == PASS else " (nearly still)")
    return result("opening_motion", "hold", title, status, detail, [] if status == PASS else [(0.0, 1.0)])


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


def check_loop(m: dict, spec: dict) -> dict:
    title = "Ends where it began (loops)"
    first, last = m.get("first"), m.get("last")
    if not spec.get("loop"):
        return result("loop", "hold", title, SKIP, "this clip is not meant to loop")
    if not first or not last or len(first) != len(last):
        return result("loop", "hold", title, SKIP, "the first and last frames could not be read")
    gap = sum(abs(a - b) for a, b in zip(first, last)) / len(first)
    status = PASS if gap <= T["loop_pass"] else WARN if gap <= T["loop_fail"] else FAIL
    end = m["info"]["duration"]
    return result("loop", "hold", title, status, f"first and last frames differ by {gap:.0f} of 255",
                  [] if status == PASS else [(max(end - 1.0, 0.0), end)])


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
    check_opening_motion, check_opening_sound, check_loop, check_length,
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

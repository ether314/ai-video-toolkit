"""Test reports and test cases.

A report is what the checks said about one clip. A case is a report someone may have corrected:
"this pass should have been a fail". Re-running the cases shows when a check disagrees with what
a person saw, so every new video makes the tests better.
"""
from __future__ import annotations

import hashlib
import json
import re
import tempfile
import time
from datetime import datetime
from pathlib import Path

from vlogkit import align, media, playbook as pb

from . import checks, looks, measure

ROOT = Path(__file__).resolve().parent.parent
STATUSES = (checks.PASS, checks.WARN, checks.FAIL)


def cases_dir() -> Path:
    import os
    return Path(os.environ.get("VTEST_CASES_DIR") or ROOT / "testcases")


def reports_dir() -> Path:
    import os
    return Path(os.environ.get("VTEST_REPORTS_DIR") or ROOT / "data" / "reports")


def inbox_dir() -> Path:
    import os
    return Path(os.environ.get("VTEST_INBOX_DIR") or ROOT / "inbox")


_HASHES: dict[tuple, str] = {}


def file_hash(path: Path) -> str:
    """SHA-256 of a file, remembered until the file's size or time changes."""
    stat = Path(path).stat()
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    if key not in _HASHES:
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
        _HASHES[key] = digest.hexdigest()
    return _HASHES[key]


def relative(path: Path) -> str:
    path = Path(path).resolve()
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def resolve(stored: str) -> Path:
    path = Path(stored)
    return path if path.is_absolute() else ROOT / path


def _read(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))      # Notepad may add a byte-order mark
    except (OSError, ValueError):
        return None


def _write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for attempt in range(10):
        try:
            return temp.replace(path)
        except PermissionError:          # Windows will not replace a file that is being read this instant
            if attempt == 9:
                raise
            time.sleep(0.1)


# --------------------------------------------------------------------------- what was expected
def _caption_windows(ass: Path) -> list[list[float]]:
    """The split screen at the end of a finished cut is two planned changes; its labels mark them."""
    def seconds(stamp: str) -> float:
        h, m, s = stamp.split(":")
        return int(h) * 3600 + int(m) * 60 + float(s)

    windows = []
    for start, end in re.findall(r"^Dialogue: 3,([\d:.]+),([\d:.]+),Tag,", ass.read_text(encoding="utf-8"), re.M):
        windows += [[seconds(start) - 0.4, seconds(start) + 0.4], [seconds(end) - 0.4, seconds(end) + 0.4]]
    return windows


def _vlog_spec(video: Path, meta: dict, spec: dict) -> None:
    folder, name = video.parent, video.name
    plan, timings = _read(folder / "plan.json"), _read(folder / "timings.json")
    spec.update(profile="vlog", single_take=True, loop=True, duration=meta.get("duration"), aspect=meta.get("aspect"))
    if name == "probe.mp4":
        spec.update(duration=4, loop=False, probe=True)
        if plan and plan.get("lines"):
            spec["script"] = pb.spoken_text(plan["lines"][0]["text"])
        return
    # Footage carried over from an earlier run may have been trimmed there. That holds until it is rendered again.
    carried = meta.get("footage") or {}
    source = folder / "muse_raw.mp4"
    if not (carried and source.is_file() and file_hash(source) == carried.get("sha256")):
        carried = {}
    if carried.get("seconds"):
        spec["duration"] = carried["seconds"]
    if not plan:
        return
    spec["script"] = " ".join(pb.spoken_text(line["text"]) for line in plan["lines"])
    if (folder / "face.jpg").is_file():
        spec["reference"] = relative(folder / "face.jpg")
    windows = []
    for line, span in zip(plan["lines"], (timings or {}).get("spans", [])):
        if line.get("beat") in ("command", "reveal", "punch"):
            windows.append([max(span["start"] - 0.5, 0.0), span["end"] + float(line.get("pause_after", 0)) + 0.8])
    windows += [[join - 0.4, join + 0.4] for join in carried.get("joins", [])]
    spec["change_windows"] = windows
    spec["intended"] = pb.REVEALS.get(plan.get("reveal"), {}).get("summary", "")

    edit = next((e for e in reversed(_read(folder / "manifest.json") or []) if e.get("step") == "retouch"), None)
    cut_applies = name.startswith("muse_edit") or name.endswith("_edit.mp4")
    if cut_applies and edit and edit.get("frames_out") and edit.get("fps"):
        spec["duration"] = round(edit["frames_out"] / edit["fps"], 2)
        if edit.get("cut"):
            join = edit["cut"][0] / edit["fps"]
            spec["change_windows"] = windows + [[join - 0.4, join + 0.4]]

    final = re.fullmatch(r"final_(native|joe)(_.+)?\.mp4", name)
    if final:
        cut, tag = final.group(1), final.group(2) or ""
        ass = folder / f"captions_{cut}{tag}.ass"
        if ass.is_file():
            spec["captions_ass"] = relative(ass)
            spec["change_windows"] = spec["change_windows"] + _caption_windows(ass)
        if cut == "joe":
            sync = _read(folder / f"sync_report{tag}.json")
            if sync and sync.get("fitted"):
                spec["sync_worst_s"] = sync.get("worst_offset_s")
    heard = _heard_in(video, final)
    sync = folder / f"sync_report{final.group(2) or ''}.json" if final and final.group(1) == "joe" else None
    if sync and (_read(sync) or {}).get("fitted"):
        # The sound of a fitted cut is the voice track cut into phrases, each moved and stretched. The
        # transcript of the track itself would describe another sound.
        heard = _transcript_of(folder, video, "video")
        if not heard:
            heard = _placed_words(video, sync)
            if heard:
                spec["heard_placed"] = True
    if heard:
        spec["heard"] = heard


def _placed_words(video: Path, sync_file: Path) -> list | None:
    """The words of the voice track where `finish` put them in a fitted cut, worked out from the pieces
    it recorded. None if that record or the track is not from this cut."""
    folder, sync = video.parent, _read(sync_file) or {}
    source = folder / Path(sync.get("voice_source") or "voice.wav").name
    made = video.stat().st_mtime
    current = sync_file.stat().st_mtime >= made and source.is_file() and source.stat().st_mtime <= made
    if not current or not sync.get("pieces"):
        return None
    words = _transcript_of(folder, source, "paced" if source.name == "voice_paced.wav" else "track")
    if not words:
        return None
    try:
        words = align.snap_to_sound(words, *media.sound_levels(source))     # as `finish` did before cutting
        placed = []
        for word in words:
            # the piece that holds most of the word; a word in no piece was left out of the cut
            overlap, piece = max(((min(word["end"], p["src_end"]) - max(word["start"], p["src_start"]), p)
                                  for p in sync["pieces"]), key=lambda pair: pair[0])
            if overlap <= 0:
                continue
            start, end = (piece["at"] + (min(max(t, piece["src_start"]), piece["src_end"]) - piece["src_start"])
                          / piece["tempo"] for t in (word["start"], word["end"]))
            placed.append(dict(word, start=round(start, 3), end=round(end, 3)))
    except (KeyError, TypeError, ZeroDivisionError, RuntimeError, OSError):
        return None
    return sorted(placed, key=lambda word: word["start"]) or None


def _transcript_of(folder: Path, source: Path, label: str) -> list | None:
    """The transcript made from exactly this file's sound. vlog.py names it by a hash of that sound."""
    if not source.is_file():
        return None
    with tempfile.TemporaryDirectory() as tmp:
        try:
            sound = media.extract_audio(source, Path(tmp) / "sound.wav").read_bytes()
        except (OSError, RuntimeError):
            return None
    return _read(folder / f"heard_{label}_{hashlib.sha1(sound).hexdigest()[:10]}.json")


def _heard_in(video: Path, final: re.Match | None) -> list | None:
    """What was heard in this video's own sound, or None. Never an earlier render's transcript."""
    folder = video.parent
    if not final:
        return _transcript_of(folder, video, "video")
    if final.group(1) == "joe":                         # its sound is the recorded voice track (unless fitted)
        source, label = folder / "voice.wav", "track"
    else:
        made = next((e for e in reversed(_read(folder / "manifest.json") or [])
                     if e.get("step") == "finish" and video.name in e.get("outputs", [])), {})
        source, label = folder / Path(made.get("source") or "muse_raw.mp4").name, "video"
    if not source.is_file() or source.stat().st_mtime > video.stat().st_mtime:
        return None                                     # recorded or rendered again since this cut was made
    return _transcript_of(folder, source, label)


def spec_for(video: Path, overrides: dict | None = None) -> dict:
    """What a clip was supposed to be, read from the run folder it sits in."""
    video = Path(video).resolve()
    spec: dict = {"expect_audio": True, "aspect": "9:16"}
    meta = _read(video.parent / "run.json")
    if meta:
        spec["from_run"] = True
        if meta.get("kind") == "clip":
            spec.update(profile=meta.get("profile", "clip"), duration=meta.get("duration"), aspect=meta.get("aspect"),
                        single_take=meta.get("single_take", True), loop=meta.get("loop", True),
                        intended=meta.get("idea", ""))
        else:
            _vlog_spec(video, meta, spec)
        theme = meta.get("theme") or {}
        if theme.get("typical_seconds"):
            spec["typical_seconds"] = theme["typical_seconds"]
        if theme.get("ai_defects"):
            spec["known_defects"] = theme["ai_defects"]
    spec.update({k: v for k, v in (overrides or {}).items() if v is not None})
    return spec


# --------------------------------------------------------------------------- reports
def report_path(sha256: str) -> Path:
    return reports_dir() / f"{sha256[:20]}.json"


def report_for(sha256: str) -> dict | None:
    """The last report on the file with this checksum, if it has been tested."""
    report = _read(report_path(sha256))
    if report and "format_verdict" not in report:         # saved before format and broken were told apart
        ours = str(report.get("video", "")).startswith("runs/")
        mute = any(r["id"] == "audio" and r["detail"] == "the audio track is silent" for r in report["results"])
        for row in report["results"]:
            if row["id"] in checks.FORMAT_CHECKS or (row["id"] == "audio" and not ours):
                row["category"] = "format"
            if mute and not ours and row["id"] in ("dead_air", "opening_sound"):
                row.update(status=checks.SKIP, detail="the whole track is silent", spans=[])
    return _judge(report) if report else None


def _judge(report: dict) -> dict:
    """The answers for a video: what the checks said, overridden by what a person marked.

    "results" stay as the checks gave them. The answers, "unchecked" and "flagged" (what is worth a look) count
    the person's marks, including a flaw of their own that no check has a name for.
    """
    reviews = (case_for(report["sha256"]) or {}).get("reviews", {})
    rows = [dict(r, status=reviews[r["id"]]["should_be"], by_you=True) if r["id"] in reviews else r
            for r in report["results"]]
    unchecked = set(checks.unchecked(rows))
    # A look is Claude's review, or your own answer to every question it would have asked. One mark is not a look.
    asked = [r for r in report["results"] if r["category"] == "looks"]
    if not any(r["status"] != checks.SKIP for r in asked) and not (asked and all(r["id"] in reviews for r in asked)):
        unchecked.add("looks")
    else:
        unchecked.discard("looks")
    other = reviews.get("other")
    if other:
        rows.append({"id": "other", "category": "looks", "title": other.get("note") or "Something you saw",
                     "status": other["should_be"], "detail": "", "by_you": True})
    report.update(checks.judged(rows))
    report["unchecked"] = [category for category in checks.CATEGORIES if category in unchecked]
    report["flagged"] = [{"id": r["id"], "title": checks.PROBLEMS.get(r["id"], r["title"]),
                          "category": r["category"], "status": r["status"],
                          "by_you": bool(r.get("by_you"))}
                         for r in rows if r["status"] in (checks.WARN, checks.FAIL)]
    return report


def load_report(video: Path) -> dict | None:
    return report_for(file_hash(video))


def run_tests(video: Path, overrides: dict | None = None) -> dict:
    """The free checks on one clip. Paid results from an earlier look are kept."""
    video = Path(video).resolve()
    sha = file_hash(video)
    spec = spec_for(video, overrides)
    old = _read(report_path(sha)) or {}
    if not spec.get("from_run") and not overrides:
        # The same bytes copied out of a run are still that run's video, and a saved case says what was asked
        # of its file (one take, say). Keep it, or testing the file again would judge it differently.
        if (old.get("spec") or {}).get("from_run"):
            spec = old["spec"]
        else:
            spec.update((case_for(sha) or {}).get("spec") or {})
    live = dict(spec, video_path=str(video))
    if live.get("captions_ass"):
        live["captions_ass"] = str(resolve(live["captions_ass"]))
    measures = measure.measure(video)
    results = checks.run_free(measures, live)
    old = _read(report_path(sha)) or old                # a paid look may have been written while measuring
    results += [r for r in old.get("results", []) if r["category"] == "looks"]
    have = {r["id"] for r in results}
    results += [r for r in looks.placeholders() if r["id"] not in have]
    report = {
        "video": relative(video), "sha256": sha, "info": measures["info"], "spec": spec, "results": results,
        "looks_summary": old.get("looks_summary", ""),
        "measured_at": datetime.now().isoformat(timespec="seconds"),
    }
    _write(report_path(sha), _judge(report))
    return report


def add_looks(report: dict, results: list[dict], summary: str) -> dict:
    report["results"] = [r for r in report["results"] if r["category"] != "looks"] + results
    report["looks_summary"] = summary
    _write(report_path(report["sha256"]), _judge(report))
    if case_for(report["sha256"]):
        save_case(report)
    return report


# --------------------------------------------------------------------------- cases
def case_file(case_id: str) -> Path:
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,90}", case_id):
        raise ValueError(f"not a case id: {case_id!r}")
    return cases_dir() / f"{case_id}.json"


def load_cases() -> list[dict]:
    found = [_read(path) for path in sorted(cases_dir().glob("*.json"))]
    return [case for case in found if case and "sha256" in case]


def case_for(sha256: str) -> dict | None:
    # a case's file name ends in the start of its video's checksum, so only those need reading
    found = (_read(path) for path in sorted(cases_dir().glob(f"*-{sha256[:8]}.json")))
    return next((case for case in found if case and case.get("sha256") == sha256), None)


def save_case(report: dict, *, note: str | None = None) -> dict:
    """Keep this report as a case, or refresh the one for the same file. Corrections are kept."""
    video = Path(report["video"])
    case = case_for(report["sha256"])
    if case is None:
        stem = re.sub(r"[^a-z0-9]+", "-", f"{video.parent.name}-{video.stem}".lower()).strip("-")[-60:].strip("-")
        case = {"id": f"{stem or 'clip'}-{report['sha256'][:8]}", "sha256": report["sha256"], "reviews": {},
                "added": datetime.now().date().isoformat(), "note": ""}
    case.update(video=report["video"], spec=report["spec"],
                results={r["id"]: r["status"] for r in report["results"]})
    if note is not None:
        case["note"] = note[:1000]
    _write(case_file(case["id"]), case)
    return case


def review(report: dict, check_id: str, should_be: str, note: str = "") -> dict:
    """Record what a person says one check's answer should have been. An empty answer takes a mark back."""
    if should_be and should_be not in STATUSES:
        raise ValueError(f"should_be must be one of {', '.join(STATUSES)}")
    if not re.fullmatch(r"[a-z_]{2,40}", check_id):
        raise ValueError(f"not a check id: {check_id!r}")
    said = next((r["status"] for r in report["results"] if r["id"] == check_id), None)
    if said is None and check_id != "other":
        raise ValueError(f"this report has no check called {check_id!r}")
    case = save_case(report)
    if should_be:
        case["reviews"][check_id] = {"should_be": should_be, "said": said, "note": note[:500]}
    else:
        case["reviews"].pop(check_id, None)
    _write(case_file(case["id"]), case)
    return case


def expected(case: dict) -> dict:
    """The statuses the checks should give: what they said, overridden by what a person said."""
    wanted = dict(case.get("results", {}))
    for check_id, entry in case.get("reviews", {}).items():
        if check_id != "other":
            wanted[check_id] = entry["should_be"]
    return wanted


def rerun_case(case: dict) -> dict:
    """{"case", "state": ok | changed | missing, "mismatches": [(check, wanted, got)]}."""
    video = resolve(case["video"])
    if not video.is_file() or file_hash(video) != case["sha256"]:
        return {"case": case["id"], "state": "missing", "mismatches": []}
    report = run_tests(video, case.get("spec"))
    got = {r["id"]: r["status"] for r in report["results"]}
    mismatches = [
        (check_id, wanted, got[check_id]) for check_id, wanted in expected(case).items()
        if check_id in got and wanted in STATUSES and got[check_id] in STATUSES and got[check_id] != wanted
    ]
    return {"case": case["id"], "state": "changed" if mismatches else "ok", "mismatches": mismatches}


def score(cases: list[dict] | None = None) -> list[dict]:
    """How often each check agreed with the people who looked."""
    table: dict[str, dict] = {}
    for case in cases if cases is not None else load_cases():
        for check_id, entry in case.get("reviews", {}).items():
            row = table.setdefault(check_id, {"check": check_id, "reviewed": 0, "agreed": 0,
                                              "false_alarms": 0, "missed": 0})
            said = case.get("results", {}).get(check_id, entry.get("said"))
            if said not in STATUSES:
                continue                        # nothing has answered yet, so there is nothing to score
            row["reviewed"] += 1
            if said == entry["should_be"]:
                row["agreed"] += 1
            elif entry["should_be"] == checks.PASS:
                row["false_alarms"] += 1
            elif said == checks.PASS:
                row["missed"] += 1
    return sorted((r for r in table.values() if r["reviewed"]),
                  key=lambda r: (r["agreed"] - r["reviewed"], r["check"]))


def videos_to_test(runs_dir: Path | None = None) -> list[Path]:
    """Every clip a run or the inbox holds that is worth testing."""
    from vlogkit.config import RUNS_DIR

    wanted = re.compile(r"(muse_raw|muse_edit|probe|clip|final_(native|joe)(_.+)?)\.mp4")
    found = [p for p in sorted((runs_dir or RUNS_DIR).glob("*/*.mp4")) if wanted.fullmatch(p.name)]
    if inbox_dir().is_dir():
        found += sorted(p for p in inbox_dir().iterdir() if p.suffix.lower() in measure.VIDEO_SUFFIXES)
    return found


def sweep(runs_dir: Path | None = None, say=print) -> list[dict]:
    """Test every clip that has no case yet and keep each as an unreviewed one."""
    known = {case["sha256"] for case in load_cases()}
    added = []
    for video in videos_to_test(runs_dir):
        sha = file_hash(video)
        if sha in known:
            continue
        try:
            report = run_tests(video)
        except measure.MeasureError as err:
            say(f"  skipped {relative(video)}: {err}")
            continue
        added.append(save_case(report))
        known.add(sha)
        say(f"  {relative(video)}: {checks.summary(report)}")
    return added

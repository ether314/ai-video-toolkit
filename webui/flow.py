"""Where each video is in its flow, worked out from the files in its run folder.

The folder is the truth, so runs made from the command line show up the same way. A stage is out
of date when something it was made from has changed since. Stage states: done, ready, blocked,
stale, running, failed, optional.

File times cannot say everything, so saving from the page notes two things in studio.json: when the
spoken and the filmed parts of the script last changed (a caption card is neither), and that a
prompt was read again and kept. Without that note every change counts.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from videotests import cases
from vlogkit import config, playbook as pb

RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,90}")
TEXT_EDITABLE = ("plan.json", "video_prompt.txt", "retouch.json")
FINALS = re.compile(r"final_(native|joe)(_[A-Za-z0-9-]+)?\.mp4")
VIDEOS = re.compile(r"(muse_raw|muse_edit|probe|clip|final_(native|joe)(_[A-Za-z0-9-]+)?)\.mp4")

# which earlier stages each stage is made from, in the order the stages run
MADE_FROM = {"voice": ("plan",), "direct": ("voice",), "probe": ("voice",), "video": ("direct", "voice", "prompt"),
             "retouch": ("video",), "finish": ("video", "voice")}
STAGE_OF_JOB = {"critique": "video"}            # a job that has no stage of its own shows on this one
NOTES = "studio.json"
# why a stage is out of date when what it is made from directly has changed
SINCE = {
    "voice": "The script changed after this was recorded. Record it again.",
    "direct": "The script or the voice changed after this prompt was written. Write it again, or if it is "
              "still right, press Save under it.",
    "probe": "The voice changed after this test render.",
    "video": "The voice or the prompt changed after this render. Rendering again buys a new one.",
    "retouch": "The render or the retouch settings changed after this repair. Apply it again (free).",
    "finish": "The script, its captions or the picture changed after these cuts were made. Make them again.",
}
RETOUCH_TEMPLATE = {
    "zones": [],
    "cut": {"from": 240, "to": 264, "fade": 0.12},
}


def runs_dir() -> Path:
    return config.RUNS_DIR


def run_path(run_id: str) -> Path:
    """The folder of a run, refusing anything that is not a plain folder name with a run.json."""
    if not RUN_ID.fullmatch(run_id or "") or ".." in run_id:
        raise ValueError("not a run id")
    path = runs_dir() / run_id
    if path.resolve().parent != runs_dir().resolve() or not (path / "run.json").is_file():
        raise ValueError(f"no run called {run_id}")
    return path


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))      # Notepad may add a byte-order mark
    except (OSError, ValueError):
        return None


def list_runs() -> list[dict]:
    found = []
    base = runs_dir()
    if base.is_dir():
        for folder in base.iterdir():
            meta = read_json(folder / "run.json")
            if not meta or not RUN_ID.fullmatch(folder.name):
                continue
            plan = read_json(folder / "plan.json")
            plan = plan if isinstance(plan, dict) else {}          # a hand edit must not take the whole list down
            clip = meta.get("kind") == "clip"
            rendered = folder / ("clip.mp4" if clip else "muse_raw.mp4")
            found.append({
                "id": folder.name, "kind": "clip" if clip else "vlog",
                "title": str((meta.get("name") if clip else plan.get("title")) or folder.name)[:120],
                "theme": (meta.get("theme") or {}).get("name", ""), "duration": meta.get("duration"),
                "rendered": rendered.is_file(), "reused": bool(meta.get("reused_from")),
                "finished": any(FINALS.fullmatch(p.name) for p in folder.glob("final_*.mp4")),
                "modified": folder.stat().st_mtime,
            })
    return sorted(found, key=lambda r: r["id"], reverse=True)


def _mtime(path: Path) -> float:
    return path.stat().st_mtime if path.is_file() else 0.0


def _stamp(path: Path) -> int:
    return path.stat().st_mtime_ns if path.is_file() else 0


# --------------------------------------------------------------------------- what file times cannot say
def _notes(folder: Path) -> dict:
    found = read_json(folder / NOTES)
    return found if isinstance(found, dict) else {}


def _note(folder: Path, name: str, value: dict) -> None:
    (folder / NOTES).write_text(json.dumps({**_notes(folder), name: value}, indent=2) + "\n", encoding="utf-8")


def _parts(path: Path) -> dict | None:
    """The parts of the script in plan.json that the voice, and the prompt, are made from."""
    try:
        plan = pb.validate_plan(json.loads(path.read_text(encoding="utf-8-sig")))[0]
        return {
            "voice": [(pb.tts_text(l["text"]), l["emotion"], l["speed"], l["pause_after"]) for l in plan["lines"]],
            "direct": [plan.get(k) for k in ("cast_lock", "setting", "sfx", "reveal")]
                      + [(l["visual"], pb.muse_dialogue(l["text"])) for l in plan["lines"]],
        }
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def _plan_times(folder: Path) -> dict:
    """{"voice": time, "direct": time}: when what each is made from last changed."""
    path = folder / "plan.json"
    note = _notes(folder).get("plan") or {}
    if note.get("mtime_ns") == _stamp(path):
        return {"voice": note["voice"], "direct": note["direct"]}
    return dict.fromkeys(("voice", "direct"), _mtime(path))     # changed some other way since it was noted


def write_plan(folder: Path, text: str) -> None:
    """Save a script from the page, noting which of the paid steps it leaves as they were."""
    path = folder / "plan.json"
    before, times = _parts(path), _plan_times(folder)
    path.write_text(text, encoding="utf-8")
    after = _parts(path)
    if before and after:
        now = _mtime(path)
        _note(folder, "plan", {"mtime_ns": _stamp(path),
                               **{k: now if before[k] != after[k] else times[k] for k in after}})


def _prompt_key(folder: Path) -> dict:
    """A prompt, and what it is written from, as they are now."""
    path = folder / "video_prompt.txt"
    return {"sha256": hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "",
            "plan": _plan_times(folder)["direct"], "timings": _stamp(folder / "timings.json")}


def _words(text: str) -> str:
    plain = re.sub(r"['\u2019]", "", text)
    return " " + " ".join(re.sub(r"[\W_]+", " ", plain).casefold().split()) + " "


def lines_not_in_prompt(folder: Path) -> list[int]:
    """Numbers of the script lines that the prompt does not quote, so the video may not say them."""
    path = folder / "video_prompt.txt"
    try:
        lines = [pb.spoken_text(line["text"]) for line in read_json(folder / "plan.json")["lines"]]
        prompt = path.read_text(encoding="utf-8", errors="replace")
    except (OSError, KeyError, TypeError, AttributeError):
        return []
    # A sound like "(a short laugh)" may sit in the middle of a line, so look with and without those.
    heard = [_words(prompt), _words(re.sub(r"\([^()]*\)", " ", prompt))]
    return [n for n, line in enumerate(lines, 1) if not any(_words(line) in text for text in heard)]


def _starts(prompt: str) -> list[float]:
    """When each row of a prompt's timeline begins."""
    return [float(t) for t in re.findall(r"^\s*(\d+(?:\.\d+)?)\s*[-\u2013]\s*\d+(?:\.\d+)?s\b", prompt, re.M)]


def _timeline_moved(folder: Path) -> bool:
    """The voice was recorded again after the prompt was written, and its lines now start elsewhere."""
    path = folder / "video_prompt.txt"
    if _mtime(folder / "timings.json") <= _mtime(path):
        return False
    try:
        meta = read_json(folder / "run.json")
        now = pb.fallback_video_prompt(read_json(folder / "plan.json"), read_json(folder / "timings.json")["spans"],
                                       duration=meta["duration"], aspect=meta["aspect"])
        had, want = _starts(path.read_text(encoding="utf-8", errors="replace")), _starts(now)
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return True                                  # it cannot be told, so it is not vouched for
    return len(had) != len(want) or any(abs(a - b) > 0.25 for a, b in zip(had, want))


def keep_prompt(run_id: str) -> str:
    """The person saved an out-of-date prompt without changing it. Returns what to tell them."""
    folder = run_path(run_id)
    states = {s["id"]: s["state"] for s in describe(run_id)["stages"]}
    if states.get("direct") != "stale":
        return "nothing changed"
    if states["voice"] == "stale":
        return "nothing changed; record the voice again first"
    missing = lines_not_in_prompt(folder)
    if missing:
        return f"nothing changed; the prompt does not have line {missing[0]} as the script has it now"
    if _timeline_moved(folder):
        return "nothing changed; the voice now starts its lines at other times. Write the prompt again, or set its times"
    _note(folder, "prompt", _prompt_key(folder))
    return "kept as it is, and marked as checked against the script and the voice"


def _says_other_words(folder: Path, plan: dict | None) -> bool:
    """The voice was recorded from other words than the script has now."""
    try:
        spoken = [pb.tts_text(span["text"]) for span in read_json(folder / "timings.json")["spans"]]
        return spoken != [pb.tts_text(line["text"]) for line in plan["lines"]]
    except (KeyError, TypeError, AttributeError):
        return False


# --------------------------------------------------------------------------- stages
def _made_since(folder: Path, item: dict, when: float) -> bool:
    """Whether a stage has been made again since `when`, say from a terminal. Files left from before, or
    the first of two cuts made by a job that then failed, do not count."""
    return item["state"] == "done" and any(_mtime(folder / f["name"]) > when for f in item["files"])


def _state(output: list[Path], inputs: list, needs: list[Path], optional: bool = False) -> str:
    """done / stale / ready / blocked / optional, from which files exist and which are newer. An input
    is a file, or the time it last changed in a way that matters."""
    made = [p for p in output if p.is_file()]
    if made:
        newest_input = max((_mtime(p) if isinstance(p, Path) else p for p in inputs), default=0.0)
        return "stale" if newest_input > min(_mtime(p) for p in made) + 1e-6 else "done"
    if any(not p.is_file() for p in needs):
        return "blocked"
    return "optional" if optional else "ready"


def _file(folder: Path, name: str) -> dict | None:
    path = folder / name
    if not path.is_file():
        return None
    suffix = path.suffix.lower()
    kind = {".mp4": "video", ".mov": "video", ".webm": "video", ".mp3": "audio", ".wav": "audio",
            ".jpg": "image", ".png": "image"}.get(suffix, "text")
    return {"name": name, "kind": kind, "url": f"/files/runs/{folder.name}/{name}?v={int(_mtime(path) * 1000)}",
            "bytes": path.stat().st_size}


def _files(folder: Path, *names: str) -> list[dict]:
    return [f for f in (_file(folder, n) for n in names) if f]


def _critique(folder: Path) -> dict | None:
    """What Claude said about the keyframes, if it was ever asked."""
    def text(name: str) -> str:
        path = folder / name
        return path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""

    found = read_json(folder / "critique.json")
    try:
        revised = text("video_prompt.revised.txt")
        applied = bool(revised) and revised == text("video_prompt.txt")
        return {
            "scores": {str(k): v for k, v in found["scores"].items()}, "verdict": str(found["verdict"]),
            "problems": [str(x) for x in found["problems"]], "fixes": [str(x) for x in found["prompt_fixes"]],
            "revised": revised, "applied": applied,
            # the revised prompt was made from the one before, so using it now would undo what changed since
            "overtaken": not applied and _mtime(folder / "video_prompt.txt") > _mtime(folder / "critique.json"),
            "old": _mtime(folder / "muse_raw.mp4") > _mtime(folder / "critique.json"),
        }
    except (KeyError, TypeError, AttributeError):
        return None


def _explain(stages: list[dict], made_from: dict, clip: bool) -> None:
    """Say under a stage why it is out of date, or why making it now would use something old."""
    by_id = {item["id"]: item for item in stages}

    def behind(stage_id: str) -> set[str]:
        found = {n for n in made_from.get(stage_id, ()) if n in by_id and by_id[n]["state"] == "stale"}
        return found.union(*(behind(n) for n in found))

    for item in stages:
        first = ", ".join(s["title"] for s in stages if s["id"] in behind(item["id"]))
        if first and item["state"] == "stale":
            item["why"] = f"Made from something out of date. First redo: {first}."
        elif first and item["id"] in ("direct", "probe", "video", "finish") and item["state"] in ("ready", "optional"):
            item["why"] = f"First redo: {first}, or this is made from something out of date."
        elif item["state"] == "stale":
            item["why"] = ("The prompt changed after this render. Rendering again buys a new one."
                           if clip else SINCE[item["id"]])


def _video_tests(folder: Path, names: list[str]) -> list[dict]:
    rows = []
    for name in names:
        report = cases.load_report(folder / name)
        row = {"video": f"runs/{folder.name}/{name}", "name": name, "verdict": None, "format_verdict": None,
               "hook_verdict": None, "problems": 0, "unchecked": []}
        if report:
            row.update(verdict=report["verdict"], format_verdict=report["format_verdict"],
                       hook_verdict=report["hook_verdict"], unchecked=report.get("unchecked", []),
                       problems=sum(r["category"] != "format" for r in report["flagged"]))
        rows.append(row)
    return rows


def describe(run_id: str, jobs: list[dict] | None = None) -> dict:
    """Everything the flow view shows about one run. `jobs` are this run's jobs, newest last."""
    folder = run_path(run_id)
    meta = read_json(folder / "run.json") or {}
    plan = read_json(folder / "plan.json")
    plan = plan if isinstance(plan, dict) else None
    theme = meta.get("theme") or None
    clip = meta.get("kind") == "clip"
    cut_from = "muse_raw.mp4"                      # the picture the newest finished cuts were made from
    p = folder.joinpath
    jobs = jobs or []
    running = [j for j in jobs if j["state"] == "running"]
    # What a running command has touched may be half written, so it is neither played nor tested yet.
    since = min((j["started"] for j in running if not j.get("written")), default=None)
    writing = {f.name for f in folder.glob("*.mp4") if since and _mtime(f) >= since}

    stages = [{
        "id": "trend", "title": "Trend", "state": "done" if theme else "optional",
        "summary": theme["name"] if theme else "made without a trend theme", "files": [],
    }]

    def stage(stage_id, title, state, summary, files=(), **extra):
        stages.append({"id": stage_id, "title": title, "state": state, "summary": summary,
                       "files": list(files), **extra})

    videos = sorted(f.name for f in folder.glob("*.mp4") if VIDEOS.fullmatch(f.name) and f.name not in writing)
    # a job file left behind by a run that stopped; while its own job runs it is only a render in progress
    in_progress = {j["step"] for j in running}
    pending = {label: p(f"{label}.job.json").is_file() and label not in in_progress for label in ("probe", "video")}
    critique = None if clip else _critique(folder)

    def files_of(*names):
        return _files(folder, *(n for n in names if n not in writing))

    if clip:
        stage("prompt", "Prompt", _state([p("video_prompt.txt")], [], []), "edit before rendering",
              _files(folder, "face.jpg"), editable="video_prompt.txt")
        stage("video", "Render", _state([p("clip.mp4")], [p("video_prompt.txt")], [p("video_prompt.txt")]),
              "paid render collected later" if pending["video"] else f"{meta.get('duration')}s with Muse",
              files_of("clip.mp4"))
    else:
        lines = (plan or {}).get("lines") or []
        stage("plan", "Script", _state([p("plan.json")], [], []),
              f"{len(lines)} lines" if lines else "no script", _files(folder, "face.jpg"), editable="plan.json")
        timings = read_json(p("timings.json"))
        changed = _plan_times(folder)
        voice = _state([p("voice.mp3"), p("timings.json")], [changed["voice"]], [p("plan.json")])
        if voice == "done" and _says_other_words(folder, plan):
            voice = "stale"
        stage("voice", "Voice", voice,
              f"speech ends at {timings['speech_end']}s of {meta.get('duration')}s" if timings else "text to speech",
              _files(folder, "voice.mp3"))
        direct = _state([p("video_prompt.txt")], [changed["direct"], p("timings.json")], [p("timings.json")])
        if direct == "stale" and _notes(folder).get("prompt") == _prompt_key(folder):
            direct = "done"
        stage("direct", "Prompt", direct, "timecoded directions for Muse", [], editable="video_prompt.txt")
        stage("probe", "Probe", _state([p("probe.mp4")], [p("voice.wav")], [p("voice.wav")], optional=True),
              "paid render collected later" if pending["probe"] else "4-second test render",
              files_of("probe.mp4"))
        stage("video", "Render", _state([p("muse_raw.mp4")], [p("video_prompt.txt"), p("voice.mp3")],
                                        [p("video_prompt.txt"), p("voice.mp3")]),
              "paid render collected later" if pending["video"] else f"{meta.get('duration')}s with Muse",
              files_of("muse_raw.mp4") + (_files(folder, "critique.json", "video_prompt.revised.txt") if critique else []),
              critique=critique)
        stage("retouch", "Retouch", _state([p("muse_edit.mp4")], [p("muse_raw.mp4"), p("retouch.json")],
                                           [p("muse_raw.mp4")], optional=True),
              "repair teeth, snow, cut dead air", files_of("muse_edit.mp4"), editable="retouch.json")
        finals = sorted(f.name for f in folder.glob("final_*.mp4") if FINALS.fullmatch(f.name))
        # Cuts made from different pictures sit side by side, so only the newest set says where this stands.
        sets: dict[str, list[str]] = {}
        for name in finals:
            sets.setdefault(FINALS.fullmatch(name).group(2) or "", []).append(name)
        tag, newest = max(sets.items(), key=lambda s: max(_mtime(p(n)) for n in s[1]), default=("", []))
        cut_from = "muse_edit.mp4" if tag == "_edit" else "muse_raw.mp4"
        stage("finish", "Finish",
              _state([p(n) for n in newest] or [p("final_native.mp4")], [p(cut_from), p("plan.json")],
                     [p("muse_raw.mp4"), p("voice.wav")]),
              "captions, loudness, phone size", files_of(*finals))

    tested = _video_tests(folder, videos)
    untested = [t for t in tested if t["verdict"] is None]
    worst = "fail" if any(t["verdict"] == "fail" for t in tested) else \
        "warn" if any(t["verdict"] == "warn" for t in tested) else "pass"
    broken = sum(t["verdict"] == "fail" for t in tested)
    misshapen = sum(t["format_verdict"] == "fail" for t in tested)
    looked = not any("looks" in t["unchecked"] for t in tested)
    said = f"{broken} broken" if broken else "possible flaws" if worst == "warn" \
        else "no flaws found" if looked else "passes free checks"
    said += f", {misshapen} wrong format" if misshapen else ""
    stage("tests", "Tests", "blocked" if not tested else "ready" if untested else "done",
          "no video yet" if not tested else f"{len(untested)} not tested" if untested else said,
          videos=tested, verdict=None if not tested or untested else worst)

    # Something made from an out-of-date step is out of date too, even if its own inputs look older.
    states = {item["id"]: item["state"] for item in stages}
    sources = dict(MADE_FROM)
    if cut_from == "muse_edit.mp4":
        sources["finish"] += ("retouch",)
    for item in stages:
        behind = [n for n in sources.get(item["id"], ()) if states.get(n) == "stale"]
        if behind and item["state"] == "done":
            item["state"] = states[item["id"]] = "stale"
    _explain(stages, sources, clip)

    # A running job wins; a failed one shows until that stage is made again.
    latest: dict[str, dict] = {}
    for job in jobs:
        latest[STAGE_OF_JOB.get(job["step"], job["step"])] = job
    for item in stages:
        job = latest.get(item["id"])
        if not job:
            continue
        item["job"] = job["id"]
        if job["state"] == "running":
            item["state"] = "running"
            item.pop("why", None)
        elif job["state"] == "failed" and job["step"] not in STAGE_OF_JOB and not _made_since(folder, item, job["ended"]):
            item["state"] = "failed"          # a review that failed says nothing about the render

    return {
        "id": run_id, "kind": "clip" if clip else "vlog",
        "title": str((meta.get("name") if clip else (plan or {}).get("title")) or run_id)[:120],
        "duration": meta.get("duration"), "aspect": meta.get("aspect"), "theme": theme,
        "stages": stages, "pending": pending,
        "cost_usd": round(sum(float(e.get("cost_usd") or 0) for e in read_json(folder / "manifest.json") or []), 2),
    }


def editable_text(run_id: str, name: str) -> str:
    """The current text of one of the files the page can edit."""
    if name not in TEXT_EDITABLE:
        raise ValueError("that file cannot be edited here")
    path = run_path(run_id) / name
    if path.is_file():
        return path.read_text(encoding="utf-8-sig", errors="replace")
    return json.dumps(RETOUCH_TEMPLATE, indent=2) + "\n" if name == "retouch.json" else ""

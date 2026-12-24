"""Where each video is in its flow, worked out from the files in its run folder.

Nothing is stored about the flow itself: the folder is the truth, so runs made from the command
line show up the same way. A stage is out of date when something it was made from has changed
since. Stage states: done, ready, blocked, stale, running, failed, optional.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from videotests import cases
from vlogkit import config

RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,90}")
TEXT_EDITABLE = ("plan.json", "video_prompt.txt", "retouch.json")
FINALS = re.compile(r"final_(native|joe)(_[A-Za-z0-9-]+)?\.mp4")
VIDEOS = re.compile(r"(muse_raw|muse_edit|probe|clip|final_(native|joe)(_[A-Za-z0-9-]+)?)\.mp4")

# which earlier stages each stage is made from, in the order the stages run
MADE_FROM = {"voice": ("plan",), "direct": ("voice",), "probe": ("voice",), "video": ("direct", "voice", "prompt"),
             "retouch": ("video",), "finish": ("video", "voice")}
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
        return json.loads(path.read_text(encoding="utf-8"))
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
            plan = read_json(folder / "plan.json") or {}
            clip = meta.get("kind") == "clip"
            rendered = folder / ("clip.mp4" if clip else "muse_raw.mp4")
            found.append({
                "id": folder.name, "kind": "clip" if clip else "vlog",
                "title": str((meta.get("name") if clip else plan.get("title")) or folder.name)[:120],
                "theme": (meta.get("theme") or {}).get("name", ""), "duration": meta.get("duration"),
                "rendered": rendered.is_file(),
                "finished": any(FINALS.fullmatch(p.name) for p in folder.glob("final_*.mp4")),
                "modified": folder.stat().st_mtime,
            })
    return sorted(found, key=lambda r: r["id"], reverse=True)


def _mtime(path: Path) -> float:
    return path.stat().st_mtime if path.is_file() else 0.0


def _state(output: list[Path], inputs: list[Path], needs: list[Path], optional: bool = False) -> str:
    """done / stale / ready / blocked / optional, from which files exist and which are newer."""
    made = [p for p in output if p.is_file()]
    if made:
        newest_input = max((_mtime(p) for p in inputs), default=0.0)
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
    theme = meta.get("theme") or None
    clip = meta.get("kind") == "clip"
    cut_from = "muse_raw.mp4"                      # the picture the newest finished cuts were made from
    p = folder.joinpath

    stages = [{
        "id": "trend", "title": "Trend", "state": "done" if theme else "optional",
        "summary": theme["name"] if theme else "made without a trend theme", "files": [],
    }]

    def stage(stage_id, title, state, summary, files=(), **extra):
        stages.append({"id": stage_id, "title": title, "state": state, "summary": summary,
                       "files": list(files), **extra})

    videos = sorted(f.name for f in folder.glob("*.mp4") if VIDEOS.fullmatch(f.name))
    pending = {label: p(f"{label}.job.json").is_file() for label in ("probe", "video")}

    if clip:
        stage("prompt", "Prompt", _state([p("video_prompt.txt")], [], []), "edit before rendering",
              _files(folder, "face.jpg"), editable="video_prompt.txt")
        stage("video", "Render", _state([p("clip.mp4")], [p("video_prompt.txt")], [p("video_prompt.txt")]),
              "paid render collected later" if pending["video"] else f"{meta.get('duration')}s with Muse",
              _files(folder, "clip.mp4"))
    else:
        lines = (plan or {}).get("lines") or []
        stage("plan", "Script", _state([p("plan.json")], [], []),
              f"{len(lines)} lines" if lines else "no script", _files(folder, "face.jpg"), editable="plan.json")
        timings = read_json(p("timings.json"))
        stage("voice", "Voice", _state([p("voice.mp3"), p("timings.json")], [p("plan.json")], [p("plan.json")]),
              f"speech ends at {timings['speech_end']}s of {meta.get('duration')}s" if timings else "text to speech",
              _files(folder, "voice.mp3"))
        stage("direct", "Prompt", _state([p("video_prompt.txt")], [p("plan.json"), p("timings.json")],
                                         [p("timings.json")]),
              "timecoded directions for Muse", [], editable="video_prompt.txt")
        stage("probe", "Probe", _state([p("probe.mp4")], [p("voice.wav")], [p("voice.wav")], optional=True),
              "paid render collected later" if pending["probe"] else "4-second test render",
              _files(folder, "probe.mp4"))
        stage("video", "Render", _state([p("muse_raw.mp4")], [p("video_prompt.txt"), p("voice.mp3")],
                                        [p("video_prompt.txt"), p("voice.mp3")]),
              "paid render collected later" if pending["video"] else f"{meta.get('duration')}s with Muse",
              _files(folder, "muse_raw.mp4"))
        stage("retouch", "Retouch", _state([p("muse_edit.mp4")], [p("muse_raw.mp4"), p("retouch.json")],
                                           [p("muse_raw.mp4")], optional=True),
              "repair teeth, snow, cut dead air", _files(folder, "muse_edit.mp4"), editable="retouch.json")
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
              "captions, loudness, phone size", _files(folder, *finals))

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
    for item in stages:
        made_from = MADE_FROM.get(item["id"], ())
        if item["id"] == "finish" and cut_from == "muse_edit.mp4":
            made_from += ("retouch",)
        behind = [n for n in made_from if states.get(n) == "stale"]
        if behind and item["state"] == "done":
            item["state"] = states[item["id"]] = "stale"

    # A running job wins; a failed one shows until that stage is made again.
    latest: dict[str, dict] = {}
    for job in jobs or []:
        latest[job["step"]] = job
    for item in stages:
        job = latest.get(item["id"])
        if not job:
            continue
        item["job"] = job["id"]
        if job["state"] == "running":
            item["state"] = "running"
        elif job["state"] == "failed" and item["state"] != "done":
            item["state"] = "failed"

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
        return path.read_text(encoding="utf-8", errors="replace")
    return json.dumps(RETOUCH_TEMPLATE, indent=2) + "\n" if name == "retouch.json" else ""

"""The asset library: every video the toolkit made, kept so that it can be found and used again.

A later render writes over muse_raw.mp4, so each file is copied here under its checksum, together with what
made it: prompt, script, trend theme, face photo and voice. The copies and a SQLite database live in library/
next to runs/ (or in ASSETS_DIR). Test results are not copied; they are read from the reports when asked for,
so they are never out of date. Nothing here goes online, and nothing here is ever deleted.
"""
from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import sqlite3
import subprocess
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from videotests import cases, measure
from vlogkit import config

VIDEO = tuple(measure.VIDEO_SUFFIXES)
KINDS = {**{s: "video" for s in VIDEO}, ".mp3": "audio", ".wav": "audio",
         ".jpg": "image", ".jpeg": "image", ".png": "image", ".webp": "image"}
# file name in a run folder -> what it is, in the order they are recorded (ingredients first)
ROLES = (("face", r"face\.jpg"), ("voice", r"voice\.(mp3|wav)"), ("render", r"muse_raw\.mp4|clip\.mp4"),
         ("probe", r"probe\.mp4"), ("retouched", r"muse_edit\.mp4"), ("final", r"final_(native|joe)(_.+)?\.mp4"))
SCHEMA = """
CREATE TABLE IF NOT EXISTS assets (
    sha256 TEXT PRIMARY KEY, kind TEXT NOT NULL, role TEXT NOT NULL, name TEXT NOT NULL, path TEXT NOT NULL,
    bytes INTEGER NOT NULL, duration REAL, width INTEGER, height INTEGER, made TEXT NOT NULL, added TEXT NOT NULL,
    run_id TEXT NOT NULL DEFAULT '', title TEXT NOT NULL DEFAULT '', prompt TEXT NOT NULL DEFAULT '',
    script TEXT NOT NULL DEFAULT '', theme TEXT NOT NULL DEFAULT '', recipe TEXT NOT NULL DEFAULT '{}',
    tags TEXT NOT NULL DEFAULT '', note TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS uses (sha256 TEXT NOT NULL, run_id TEXT NOT NULL, how TEXT NOT NULL, at TEXT NOT NULL);
"""
SEARCHED = ("name", "title", "prompt", "script", "theme", "tags", "note", "run_id")


def runs_dir() -> Path:
    return Path(os.environ.get("VLOG_RUNS_DIR") or config.RUNS_DIR)


def root() -> Path:
    return Path(os.environ["ASSETS_DIR"]) if os.environ.get("ASSETS_DIR") else runs_dir().parent / "library"


@contextmanager
def _db():
    root().mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(root() / "assets.db", timeout=30)
    db.row_factory = sqlite3.Row
    try:
        db.executescript(SCHEMA)
        with db:                      # commits, or rolls back on an error
            yield db
    finally:
        db.close()


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def file_of(asset: dict) -> Path:
    return root() / asset["path"]


def thumb_of(asset: dict) -> Path:
    return file_of(asset).with_suffix(".thumb.jpg")


# --------------------------------------------------------------------------- adding
def _copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(f"{target.name}.{secrets.token_hex(4)}.part")
    shutil.copyfile(source, temp)
    os.replace(temp, target)


def _thumbnail(video: Path, target: Path, duration: float) -> None:
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-protocol_whitelist", "file,pipe",
         "-ss", f"{duration / 3:.2f}", "-i", str(video.resolve()), "-frames:v", "1", "-vf", "scale=270:-2", str(target)],
        capture_output=True, check=False,
    )


def add(path: Path, role: str, **known) -> str:
    """Keep one file. `known` may hold run_id, title, prompt, script, theme and recipe (a dict).

    Adding the same file again only fills in what was not known before: what was recorded when the file
    was made is more trustworthy than what its folder says later.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in KINDS:
        raise ValueError(f"{path.name}: not a video, sound or picture file")
    sha = cases.file_hash(path)
    words = {key: str(known.get(key) or "") for key in ("run_id", "title", "prompt", "script", "theme")}
    recipe = known.get("recipe") or {}
    with _db() as db:
        row = db.execute("SELECT * FROM assets WHERE sha256=?", (sha,)).fetchone()
        if row:
            if not (root() / row["path"]).is_file():
                _copy(path, root() / row["path"])
            fill = {key: value for key, value in words.items() if value and not row[key]}
            old = json.loads(row["recipe"])
            merged = {**{k: v for k, v in recipe.items() if v}, **{k: v for k, v in old.items() if v}}
            if merged != old:
                fill["recipe"] = json.dumps(merged, ensure_ascii=False)
            if fill:
                db.execute(f"UPDATE assets SET {', '.join(f'{k}=?' for k in fill)} WHERE sha256=?", (*fill.values(), sha))
            return sha

    kind = KINDS[suffix]
    duration = width = height = None
    if kind == "video":
        meta = measure.info(path)                    # refuses anything that is not really a video
        duration, width, height = meta["duration"], meta["width"], meta["height"]
    relative = f"files/{sha[:2]}/{sha}{suffix}"
    _copy(path, root() / relative)
    if kind == "video":
        _thumbnail(root() / relative, (root() / relative).with_suffix(".thumb.jpg"), duration or 0.0)
    with _db() as db:
        db.execute(
            "INSERT OR IGNORE INTO assets (sha256, kind, role, name, path, bytes, duration, width, height, made, added,"
            " run_id, title, prompt, script, theme, recipe) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (sha, kind, role, path.name, relative, path.stat().st_size, duration, width, height,
             datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds"), _now(), words["run_id"],
             words["title"], words["prompt"], words["script"], words["theme"], json.dumps(recipe, ensure_ascii=False)),
        )
    return sha


# --------------------------------------------------------------------------- run folders
def _still_true(source: Path, made: Path) -> bool:
    """A file written after the video cannot be what made it."""
    return source.is_file() and source.stat().st_mtime <= made.stat().st_mtime + 0.01


def _recipe_for(folder: Path, made: Path, meta: dict, ingredients: dict) -> tuple[dict, str, str]:
    """(recipe, prompt, script) as far as the run folder can still vouch for them."""
    used = {key: sha for key, (sha, path) in ingredients.items() if _still_true(path, made)}
    clip = meta.get("kind") == "clip"
    label = "probe" if made.name == "probe.mp4" else "video"
    plan = _read_json(folder / "plan.json") if _still_true(folder / "plan.json", made) else None
    timings = _read_json(folder / "timings.json") if _still_true(folder / "timings.json", made) else None
    request = folder / f"{label}.request.json"
    sent = (_read_json(request) or {}).get("prompt", "") if _still_true(request, made) else ""
    if not sent and _still_true(folder / "video_prompt.txt", made):
        sent = (folder / "video_prompt.txt").read_text(encoding="utf-8")
    script = "" if clip or not plan else " ".join(str(line.get("text", "")) for line in plan.get("lines", []))
    frame_checks = folder / "frame_checks.json"
    footage = _trim_of(folder, made, meta)
    recipe = {**({"footage": footage} if footage else {}), "meta": meta, "plan": plan, "timings": timings, "prompt": sent,
              "checks": _read_json(frame_checks) if _still_true(frame_checks, made) else None, **used}
    return recipe, sent, script


def _trim_of(folder: Path, made: Path, meta: dict) -> dict | None:
    """{"seconds", "joins"} when this file was deliberately cut shorter, so that later runs expect that length."""
    log = _read_json(folder / "manifest.json") or []
    edit = next((e for e in reversed(log) if isinstance(e, dict) and e.get("step") == "retouch"
                 and e.get("out") == made.name), None)
    if edit and edit.get("cut") and edit.get("frames_out") and edit.get("fps"):
        return {"seconds": round(edit["frames_out"] / edit["fps"], 2), "joins": [edit["cut"][0] / edit["fps"]]}
    carried = meta.get("footage") or {}
    if made.name == "muse_raw.mp4" and carried and cases.file_hash(made) == carried.get("sha256"):
        return {key: carried[key] for key in ("seconds", "joins") if key in carried}
    return None


def record_run(folder: Path) -> list[str]:
    """Keep everything a run folder holds. Returns the checksums of what it holds now."""
    folder = Path(folder)
    meta = _read_json(folder / "run.json")
    if not meta:
        return []
    theme = (meta.get("theme") or {}).get("name", "")
    plan = _read_json(folder / "plan.json") or {}
    title = str((meta.get("name") if meta.get("kind") == "clip" else plan.get("title")) or theme or folder.name)
    common = {"run_id": folder.name, "title": title, "theme": theme}
    found: list[str] = []
    ingredients: dict = {}
    for role, pattern in ROLES:
        for path in sorted(folder.iterdir()):
            if not (path.is_file() and re.fullmatch(pattern, path.name) and path.stat().st_size):
                continue
            if role in ("face", "voice"):
                script = " ".join(str(l.get("text", "")) for l in plan.get("lines", [])) if role == "voice" else ""
                sha = add(path, role, script=script, **common)
                ingredients["face" if role == "face" else f"voice_{path.suffix[1:]}"] = (sha, path)
            else:
                if role == "final":
                    edited = path.stem.endswith("_edit") or "_edit_" in path.stem
                    source = folder / ("muse_edit.mp4" if edited else "muse_raw.mp4")
                    base = source if _still_true(source, path) else path
                else:
                    base = path
                recipe, prompt, script = _recipe_for(folder, base, meta, ingredients)
                if role == "final" and base != path:
                    recipe["source"] = cases.file_hash(base)
                sha = add(path, role, recipe=recipe, prompt=prompt, script=script, **common)
            found.append(sha)
    # Renders set aside before they were paid for again. Their words are gone, unless recorded when made.
    for path in sorted((folder / "previous").glob("*.mp4")) if (folder / "previous").is_dir() else []:
        role = "probe" if path.name.endswith("probe.mp4") else "render"
        used = {key: sha for key, (sha, source) in ingredients.items() if _still_true(source, path)}
        found.append(add(path, role, recipe={"meta": meta, **used}, **common))
    return found


def _sample_hashes() -> set[str]:
    from videotests import samples
    return {item["sha256"] for item in samples.listing()}


def index(say=print) -> int:
    """Keep everything in runs/ and inbox/. Returns how many files are new. Safe to run again."""
    runs = runs_dir()
    before = count()
    for folder in sorted(runs.iterdir()) if runs.is_dir() else []:
        if folder.is_dir():
            try:
                record_run(folder)
            except (OSError, ValueError, measure.MeasureError) as err:
                say(f"  skipped {folder.name}: {err}")
    skip = _sample_hashes()                 # the downloaded test samples are not your own work
    inbox = cases.inbox_dir()
    for path in sorted(inbox.iterdir()) if inbox.is_dir() else []:
        if path.suffix.lower() in VIDEO and cases.file_hash(path) not in skip:
            try:
                add(path, "imported", title=path.stem)
            except (OSError, ValueError, measure.MeasureError) as err:
                say(f"  skipped {path.name}: {err}")
    return count() - before


# --------------------------------------------------------------------------- finding
def can_start_from(asset: dict) -> tuple[bool, bool]:
    """(can be made again, its footage can be carried over)."""
    again = bool(asset["recipe"].get("meta"))
    return again, again and (asset["role"] in ("render", "retouched") or bool(asset["recipe"].get("source")))


def _public(row: sqlite3.Row) -> dict:
    asset = dict(row)
    asset["recipe"] = json.loads(asset["recipe"])
    report = cases.report_for(asset["sha256"]) if asset["kind"] == "video" else None
    for key in ("verdict", "format_verdict", "hook_verdict"):
        asset[key] = report[key] if report else None
    asset["unchecked"] = report.get("unchecked", []) if report else []
    flagged = report["flagged"] if report else []
    asset["problems"] = [r["title"] for r in flagged if r["category"] != "format"]
    asset["format_problems"] = [r["title"] for r in flagged if r["category"] == "format"]
    return asset


def count() -> int:
    with _db() as db:
        return db.execute("SELECT COUNT(*) FROM assets").fetchone()[0]


def search(text: str = "", *, role: str = "", verdict: str = "", format_verdict: str = "",
           limit: int = 200) -> list[dict]:
    """Newest first. Every word must appear somewhere in the name, title, prompt, script, theme, tags or note."""
    where, values = [], []
    if role:
        where.append("role=?")
        values.append(role)
    else:
        where.append("kind='video'")
    for word in text.split():
        where.append("(" + " OR ".join(f"{column} LIKE ? ESCAPE '\\'" for column in SEARCHED) + ")")
        pattern = "%" + word.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
        values += [pattern] * len(SEARCHED)
    with _db() as db:
        rows = db.execute(f"SELECT * FROM assets WHERE {' AND '.join(where)} ORDER BY made DESC, added DESC", values).fetchall()
    found = []
    for row in rows:
        asset = _public(row)
        if (not verdict or asset["verdict"] == verdict) and \
                (not format_verdict or asset["format_verdict"] == format_verdict):
            found.append(asset)
        if len(found) >= limit:
            break
    return found


def get(sha: str) -> dict:
    """One asset, by its checksum or the first 8 or more characters of it."""
    if not re.fullmatch(r"[0-9a-f]{8,64}", sha or ""):
        raise ValueError("give at least 8 characters of the asset's id")
    with _db() as db:
        rows = db.execute("SELECT * FROM assets WHERE sha256 LIKE ? LIMIT 2", (sha + "%",)).fetchall()
        if len(rows) != 1:
            raise KeyError(f"{'no' if not rows else 'more than one'} asset starts with {sha}")
        uses = db.execute("SELECT run_id, how, at FROM uses WHERE sha256=? ORDER BY at DESC",
                          (rows[0]["sha256"],)).fetchall()
    return {**_public(rows[0]), "uses": [dict(u) for u in uses]}


def update(sha: str, *, tags: str | None = None, note: str | None = None) -> dict:
    asset = get(sha)
    with _db() as db:
        if tags is not None:
            clean = sorted({t.strip().lstrip("#")[:40] for t in re.split(r"[,\s]+", tags) if t.strip()})
            db.execute("UPDATE assets SET tags=? WHERE sha256=?", (" ".join(clean), asset["sha256"]))
        if note is not None:
            db.execute("UPDATE assets SET note=? WHERE sha256=?", (note[:2000], asset["sha256"]))
    return get(asset["sha256"])


# --------------------------------------------------------------------------- using again
def footage_of(asset: dict) -> dict | None:
    """The clean video behind an asset: a render or repaired render itself, or what a finished cut was made from."""
    if asset["role"] in ("render", "retouched"):
        return asset
    if asset["role"] == "final" and asset["recipe"].get("source"):
        try:
            return get(asset["recipe"]["source"])
        except KeyError:
            return None
    return None


def reuse(sha: str, *, footage: bool = False) -> Path:
    """Start a new run from an asset. Returns its folder.

    Without `footage` the new run has the same script, prompt, face and voice, ready to render again. With
    it, the video itself is carried over too, so that it can be captioned or repaired again without paying
    for a render. The voice is carried over either way, so it is not bought twice.
    """
    from vlogkit.pipeline import Run

    asset = get(sha)
    recipe = asset["recipe"]
    if not recipe.get("meta"):
        raise ValueError("this one was imported, so there is nothing to make it from. Export the file instead.")
    source = footage_of(asset) if footage else None
    if footage and source is None:
        raise ValueError("there is no clean footage here: a probe is only a test, and a cut has captions burned in")
    meta = {**recipe["meta"], "reused_from": asset["sha256"]}
    meta.pop("footage", None)
    if source and source["recipe"].get("footage"):
        meta["footage"] = {**source["recipe"]["footage"], "sha256": source["sha256"]}
    clip = meta.get("kind") == "clip"

    def kept(key: str) -> Path | None:
        try:
            path = file_of(get(recipe[key])) if recipe.get(key) else None
        except KeyError:
            return None
        return path if path and path.is_file() else None

    base = f"again-{asset['title'] or 'asset'}"[:22]
    for attempt in range(100):
        try:
            run = Run.create(base if not attempt else f"{base}-{attempt}", runs_dir())
            break
        except FileExistsError:
            continue
    else:
        raise OSError("could not make a new run folder")

    # Written in the order the steps would make them, so that nothing looks out of date.
    run.write_json("run.json", meta)
    if kept("face"):
        shutil.copyfile(kept("face"), run.p("face.jpg"))
    if recipe.get("plan") and not clip:
        run.write_json("plan.json", recipe["plan"])
    if recipe.get("timings") and kept("voice_mp3") and kept("voice_wav"):
        run.write_json("timings.json", recipe["timings"])
        shutil.copyfile(kept("voice_mp3"), run.p("voice.mp3"))
        shutil.copyfile(kept("voice_wav"), run.p("voice.wav"))
    if recipe.get("prompt"):
        run.p("video_prompt.txt").write_text(recipe["prompt"], encoding="utf-8")
    if recipe.get("checks"):
        run.write_json("frame_checks.json", recipe["checks"])
    if source:
        shutil.copyfile(file_of(source), run.p("clip.mp4" if clip else "muse_raw.mp4"))
    with _db() as db:
        db.execute("INSERT INTO uses VALUES (?,?,?,?)",
                   (asset["sha256"], run.dir.name, "footage" if footage else "recipe", _now()))
    return run.dir


def export(sha: str, dest: Path) -> Path:
    """Copy an asset out of the library. Never writes over a file that is already there."""
    asset = get(sha)
    dest = Path(dest)
    target = dest / f"{Path(asset['name']).stem}-{asset['sha256'][:8]}{Path(asset['path']).suffix}" \
        if dest.is_dir() else dest
    if target.exists():
        raise ValueError(f"{target} is already there")
    _copy(file_of(asset), target)
    return target

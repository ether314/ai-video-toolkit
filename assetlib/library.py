"""The asset library: every video the toolkit made, kept so that it can be found and used again.

A later render writes over muse_raw.mp4, so each file is copied here under its checksum, together with what
made it: prompt, script, trend theme, face photo and voice. The copies and a SQLite database live in library/
next to runs/ (or in ASSETS_DIR). Test results are not copied; they are read from the reports when asked for,
so they are never out of date. Nothing here goes online, and nothing here is ever deleted.
"""
from __future__ import annotations

import hashlib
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
# file name in a run folder -> what it is, in the order they are recorded (ingredients first, then each
# video before the ones made from it)
ROLES = (("face", r"face\.jpg"), ("voice", r"voice\.(mp3|wav)"), ("render", r"muse_raw\.mp4|clip\.mp4"),
         ("probe", r"probe\.mp4"), ("retouched", r"muse_edit([_-][A-Za-z0-9_-]+)?\.mp4"),
         ("final", r"final_(native|joe)(_.+)?\.mp4"))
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
    return config.RUNS_DIR      # where vlog.py and the studio write: .env is read too late to move it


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
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None


def _as_dict(found) -> dict:
    return found if isinstance(found, dict) else {}


def _object(path: Path) -> dict:
    """The JSON object in a file; {} if it is missing, unreadable or something else."""
    return _as_dict(_read_json(path))


def _texts(rows) -> list[str]:
    """The words of each line of a script, or span of a voice track. A hand-edited file may hold anything."""
    if not isinstance(rows, list):
        return []
    return [" ".join(str(row.get("text", "")).split()) for row in rows if isinstance(row, dict)]


def file_of(asset: dict) -> Path:
    return root() / asset["path"]


def thumb_of(asset: dict) -> Path:
    return file_of(asset).with_suffix(".thumb.jpg")


# --------------------------------------------------------------------------- adding
def _copy(source: Path, target: Path, sha: str = "") -> None:
    """Copy by way of a .part file. With `sha`, only a copy with that checksum takes the name."""
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(f"{target.name}.{secrets.token_hex(4)}.part")
    try:
        shutil.copyfile(source, temp)
        if sha and cases.file_hash(temp) != sha:
            raise OSError(f"{source.name} changed while it was being copied; try again when it is finished")
        os.replace(temp, target)
    finally:
        temp.unlink(missing_ok=True)


def _thumbnail(video: Path, target: Path, duration: float) -> None:
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-protocol_whitelist", "file,pipe",
         "-ss", f"{duration / 3:.2f}", "-i", str(video.resolve()), "-frames:v", "1", "-vf", "scale=270:-2", str(target)],
        capture_output=True, check=False,
    )


def _printable(text: str) -> str:
    """Text the database takes. A file name that is not UTF-8 would fail only after its file was copied."""
    return text.encode("utf-8", "replace").decode("utf-8")


def _merge(new: dict, old: dict) -> dict:
    """Two recipes for one video. `old` was recorded nearer the time it was made, so it wins and `new` only
    fills gaps. A voice known as spare (Muse spoke for itself) is not filled in again as the video's voice."""
    old = {k: v for k, v in old.items() if v}
    return {**{k: v for k, v in new.items() if v and f"spare_{k}" not in old}, **old}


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
    stat = path.stat()
    words = {key: _printable(str(known.get(key) or "")) for key in ("run_id", "title", "prompt", "script", "theme")}
    recipe = known.get("recipe") or {}
    with _db() as db:
        row = db.execute("SELECT * FROM assets WHERE sha256=?", (sha,)).fetchone()
        if row:
            stored = root() / row["path"]
            if not stored.is_file() or stored.stat().st_size != stat.st_size:
                _copy(path, stored, sha)
            fill = {key: value for key, value in words.items() if value and not row[key]}
            if row["role"] == "imported" and role != "imported":    # added by hand before its run was looked at
                fill.update(role=role, **({"title": words["title"]} if words["title"] else {}))
            old = json.loads(row["recipe"])
            merged = _merge(recipe, old)
            if merged != old:
                fill["recipe"] = _printable(json.dumps(merged, ensure_ascii=False))
            if fill:
                db.execute(f"UPDATE assets SET {', '.join(f'{k}=?' for k in fill)} WHERE sha256=?", (*fill.values(), sha))
            return sha

    kind = KINDS[suffix]
    duration = width = height = None
    if kind == "video":
        meta = measure.info(path)                    # refuses anything that is not really a video
        duration, width, height = meta["duration"], meta["width"], meta["height"]
    relative = f"files/{sha[:2]}/{sha}{suffix}"
    _copy(path, root() / relative, sha)
    if kind == "video":
        _thumbnail(root() / relative, (root() / relative).with_suffix(".thumb.jpg"), duration or 0.0)
    with _db() as db:
        db.execute(
            "INSERT OR IGNORE INTO assets (sha256, kind, role, name, path, bytes, duration, width, height, made, added,"
            " run_id, title, prompt, script, theme, recipe) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (sha, kind, role, _printable(path.name), relative, stat.st_size, duration, width, height,
             datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds"), _now(), words["run_id"],
             words["title"], words["prompt"], words["script"], words["theme"],
             _printable(json.dumps(recipe, ensure_ascii=False))),
        )
    return sha


# --------------------------------------------------------------------------- run folders
def _still_true(source: Path, made: Path) -> bool:
    """A file written after the video cannot be what made it."""
    return source.is_file() and source.stat().st_mtime <= made.stat().st_mtime + 0.01


def _step_log(folder: Path) -> tuple[dict[str, str], set[str], set[str]]:
    """From manifest.json: what each repair or finished cut was made from, which files are repairs, and
    which renders Muse voiced itself."""
    def here(name) -> str:          # a file in this folder, not one that a step reached by a path elsewhere
        path = Path(str(name or ""))
        return path.name if path.parent == Path(".") else ""

    sources: dict[str, str] = {}
    repairs: set[str] = set()
    native: set[str] = set()
    log = _read_json(folder / "manifest.json")
    for entry in log if isinstance(log, list) else []:
        entry = _as_dict(entry)
        step = entry.get("step")
        if step == "retouch":
            repairs.add(here(entry.get("out")))
            sources[here(entry.get("out"))] = here(entry.get("source"))
        elif step == "finish" and isinstance(entry.get("outputs"), list):
            sources.update({here(name): here(entry.get("source")) for name in entry["outputs"]})
        elif step in ("video", "probe"):
            native.discard(here(entry.get("file")))
            if entry.get("voice_reference") == "none":
                native.add(here(entry.get("file")))
    return sources, repairs, native


def _is_a(role: str, name: str, repairs: set[str]) -> bool:
    patterns = dict(ROLES)
    if role == "retouched" and name in repairs and name.lower().endswith(".mp4"):    # `retouch --out` any name
        return not any(re.fullmatch(patterns[other], name) for other in patterns if other != role)
    return bool(re.fullmatch(patterns[role], name))


def _traced(folder: Path, path: Path, sources: dict[str, str]) -> tuple[Path | None, Path]:
    """For a repair or a finished cut: the video it was made from, and the render behind that. A file written
    after the one made from it is not what that one was made from, so the trail stops there."""
    picture, made, seen = None, path, {path.name}
    while True:
        edited = made.name.startswith("final_") and (made.stem.endswith("_edit") or "_edit_" in made.stem)
        name = sources.get(made.name, "muse_edit.mp4" if edited else "muse_raw.mp4")
        if not name or name in seen or not _still_true(folder / name, made):
            return picture, made
        made = folder / name
        picture = picture or made
        seen.add(name)


def _stored(sha: str) -> dict | None:
    """The recipe kept for a file, or None if the library does not have it."""
    with _db() as db:
        row = db.execute("SELECT recipe FROM assets WHERE sha256=?", (sha,)).fetchone()
    return json.loads(row["recipe"]) if row else None


def _recipe_for(folder: Path, made: Path, meta: dict, ingredients: dict, native: bool) -> dict:
    """What made a video, as far as the run folder can still vouch for it."""
    label = "probe" if made.name == "probe.mp4" else "video"
    # For a render itself, what was noted when its job was submitted stands in for files edited since.
    asked = folder / f"{label}.inputs.json"
    render = made.name in ("muse_raw.mp4", "clip.mp4", "probe.mp4")
    then = _object(asked) if render and _still_true(asked, made) else {}
    used = {key: sha for key, (sha, path) in ingredients.items() if _still_true(path, made)}
    for key in ("face", "voice_mp3", "voice_wav"):
        if key not in used and then.get(key):
            used[key] = then[key]
    if native:          # Muse spoke for itself: the recorded track only serves the captions and the second cut
        used = {(f"spare_{key}" if key.startswith("voice_") else key): sha for key, sha in used.items()}
    plan = _object(folder / "plan.json") if _still_true(folder / "plan.json", made) else _as_dict(then.get("plan"))
    timings = _object(folder / "timings.json") if _still_true(folder / "timings.json", made) \
        else _as_dict(then.get("timings"))
    request = folder / f"{label}.request.json"
    sent = str(_object(request).get("prompt") or "") if _still_true(request, made) else ""
    draft = folder / "video_prompt.txt"
    written = draft.read_text(encoding="utf-8", errors="replace") if _still_true(draft, made) else ""
    checks = folder / "frame_checks.json"
    recipe = {"meta": meta, "plan": plan or None, "timings": timings or None, "prompt": sent or written,
              "checks": _read_json(checks) if _still_true(checks, made) else None, **used}
    if label == "probe" and written and _still_true(folder / "timings.json", draft) \
            and _still_true(folder / "plan.json", draft):
        recipe["full_prompt"] = written     # a probe is sent the first line only; a full render takes this
    return recipe


def _trim_of(folder: Path, made: Path, meta: dict) -> dict | None:
    """{"seconds", "joins"} when this file was deliberately cut shorter, so that later runs expect that length."""
    log = _read_json(folder / "manifest.json")
    name, seconds = made.name, None
    # Back through the repairs that led to this file: any one of them may have cut a piece out.
    for entry in reversed(log if isinstance(log, list) else []):
        entry = _as_dict(entry)
        if entry.get("step") == "retouch" and entry.get("out") == name:
            if entry.get("frames_out") and entry.get("fps"):
                seconds = seconds or round(entry["frames_out"] / entry["fps"], 2)
                if entry.get("cut"):
                    return {"seconds": seconds, "joins": [entry["cut"][0] / entry["fps"]]}
            name = str(entry.get("source"))
    carried, render = _as_dict(meta.get("footage")), folder / "muse_raw.mp4"
    if name == render.name and carried and render.is_file() and cases.file_hash(render) == carried.get("sha256"):
        return {key: carried[key] for key in ("seconds", "joins") if key in carried}
    return None


def _other_take(had, now) -> bool:
    """Whether two voice tracks differ enough that a prompt written for one does not fit the other."""
    def rows(spans) -> list:
        return [(str(s.get("text")), float(s.get("start") or 0)) for s in spans or [] if isinstance(s, dict)]

    try:
        a, b = rows(had), rows(now)
    except (TypeError, ValueError):
        return True
    return len(a) != len(b) or any(x[0] != y[0] or abs(x[1] - y[1]) > 0.25 for x, y in zip(a, b))


def _script(recipe: dict) -> str:
    """The words said in the video: the voice track's, or the plan's when there is none or Muse spoke."""
    if _as_dict(recipe.get("meta")).get("kind") == "clip":
        return ""
    voiced = _texts(_as_dict(recipe.get("timings")).get("spans"))
    written = _texts(_as_dict(recipe.get("plan")).get("lines"))
    return " ".join(written or voiced if "spare_voice_mp3" in recipe else voiced or written)


def record_run(folder: Path, say=print) -> list[str]:
    """Keep everything a run folder holds. Returns the checksums of what it holds now.

    A file that cannot be kept (a repair cut off while writing, say) is reported and the rest still are.
    """
    folder = Path(folder)
    meta = _object(folder / "run.json")
    if not meta:
        return []
    theme = str(_as_dict(meta.get("theme")).get("name") or "")
    plan = _object(folder / "plan.json")
    title = str((meta.get("name") if meta.get("kind") == "clip" else plan.get("title")) or theme or folder.name)
    common = {"run_id": folder.name, "title": title, "theme": theme}
    sources, repairs, native = _step_log(folder)
    found: list[str] = []
    ingredients: dict = {}
    failed = (OSError, ValueError, sqlite3.Error, measure.MeasureError)

    def skipped(path: Path, err: Exception) -> None:
        say(f"  not added to the asset library: {folder.name}/{path.relative_to(folder).as_posix()} ({err})")

    for role, _ in ROLES:
        for path in sorted(folder.iterdir()):
            if not (_is_a(role, path.name, repairs) and path.is_file() and path.stat().st_size):
                continue
            try:
                if role == "voice":     # timings.json is written with each take, so it has what this one says
                    spoken = _texts(_object(folder / "timings.json").get("spans")) or \
                        (_texts(plan.get("lines")) if _still_true(folder / "plan.json", path) else [])
                    sha = add(path, role, script=" ".join(spoken), **common)
                    ingredients[f"voice_{path.suffix[1:]}"] = (sha, path)
                elif role == "face":
                    sha = add(path, role, **common)
                    ingredients["face"] = (sha, path)
                else:
                    picture, made = _traced(folder, path, sources) if role in ("retouched", "final") else (None, path)
                    recipe = _recipe_for(folder, made, meta, ingredients, made.name in native)
                    if made != path:    # what was recorded when that video was made beats what the folder says now
                        stored = _stored(cases.file_hash(made)) or {}
                        skip = ("meta", "source", "footage")    # these describe the render's file, not this one
                        recipe = _merge(recipe, {k: v for k, v in stored.items() if k not in skip})
                    if role == "final" and path.name.startswith("final_joe"):     # carries the voice and captions of today
                        now = _recipe_for(folder, path, meta, ingredients, False)
                        keys = ("plan", "timings", "voice_mp3", "voice_wav")
                        had = _as_dict(recipe.get("timings")).get("spans")
                        recipe.update({k: now[k] for k in keys if now.get(k)})
                        if _other_take(had, _as_dict(recipe.get("timings")).get("spans")):
                            recipe["revoiced"] = True       # the render's prompt was written for another take
                    # The length is that of the picture itself: the repair, or what a cut was finished from.
                    trimmed = _trim_of(folder, picture if role == "final" and picture else path, meta)
                    if trimmed:
                        recipe["footage"] = trimmed
                    if role == "final":
                        if not recipe.get("plan") and _still_true(folder / "plan.json", path):
                            recipe["plan"] = plan or None       # what the captions were made from
                        if picture and _stored(cases.file_hash(picture)) is not None:
                            recipe["source"] = cases.file_hash(picture)
                    heard = recipe
                    if path.name.startswith("final_joe"):      # that cut plays the recorded track, whoever spoke first
                        heard = {k: v for k, v in recipe.items() if k != "spare_voice_mp3"}
                    sha = add(path, role, recipe=recipe, prompt=recipe.get("prompt"), script=_script(heard), **common)
                found.append(sha)
            except failed as err:
                skipped(path, err)
    # Renders set aside before they were paid for again. Their words are gone, unless recorded when made, and
    # a copy's time says nothing about which of the folder's files were there when it was rendered.
    for path in sorted((*folder.glob("previous/*.mp4"), *folder.glob("replaced/*.mp4"))):
        if path.name.startswith("."):
            continue
        role = "probe" if path.name.endswith("probe.mp4") else "final" if "-final_" in path.name \
            else "retouched" if "-muse_edit" in path.name else "render"
        try:
            found.append(add(path, role, recipe={"meta": meta}, **common))
        except failed as err:
            skipped(path, err)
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
                record_run(folder, say=say)
            except Exception as err:            # noqa: BLE001  whatever one folder holds, keep the others
                say(f"  skipped {folder.name}: {err}")
    skip = _sample_hashes()                 # the downloaded test samples are not your own work
    inbox = cases.inbox_dir()
    for path in sorted(inbox.iterdir()) if inbox.is_dir() else []:
        if path.suffix.lower() in VIDEO and not path.name.startswith("."):      # a dot: an upload still arriving
            try:
                if cases.file_hash(path) not in skip:
                    add(path, "imported", title=path.stem)
            except (OSError, ValueError, sqlite3.Error, measure.MeasureError) as err:
                say(f"  skipped {path.name}: {err}")
    return count() - before


# --------------------------------------------------------------------------- finding
def why_not(asset: dict) -> str:
    """Why no new run can be started from this asset, or "" if one can. A run without its script (a clip:
    its prompt) would offer a paid render and then fail to finish, so none is started."""
    recipe, role = asset["recipe"], asset["role"]
    if role in ("voice", "face"):
        what = "voice track" if role == "voice" else "face photo"
        return f"this is a {what}, one part of a video: start from a video that was made with it"
    if not recipe.get("meta"):
        return "this one was imported, so there is nothing to make it from. Export the file instead."
    clip = recipe["meta"].get("kind") == "clip"
    if recipe.get("prompt") if clip else _texts(_as_dict(recipe.get("plan")).get("lines")):
        return ""
    return (f"its {'prompt' if clip else 'script'} was not recorded, so a run made from it could not be finished. "
            "Export the file instead.")


def can_start_from(asset: dict) -> tuple[bool, bool]:
    """(can be made again, its footage can be carried over)."""
    again = not why_not(asset)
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
    for word in filter(None, (word.lstrip("#") for word in text.split())):      # "#hook" finds the tag hook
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
            named: dict[str, str] = {}
            for tag in re.split(r"[,\s]+", tags):
                tag = tag.strip().lstrip("#")[:40]
                if tag:
                    named.setdefault(tag.casefold(), tag)       # Best and BEST are one tag
            clean = " ".join(named[key] for key in sorted(named))
            db.execute("UPDATE assets SET tags=? WHERE sha256=?", (clean, asset["sha256"]))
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


def _as_voiced(plan: dict, timings: dict) -> dict | None:
    """The plan with the words the voice track says, or None if its lines are not the track's lines."""
    try:
        lines, spans = plan["lines"], timings["spans"]
        if [line["id"] for line in lines] != [span["id"] for span in spans]:
            return None
        return {**plan, "lines": [{**line, "text": span["text"]} for line, span in zip(lines, spans)]}
    except (KeyError, TypeError):
        return None


def reuse(sha: str, *, footage: bool = False) -> Path:
    """Start a new run from an asset. Returns its folder.

    Without `footage` the new run has the same script, prompt, face and voice, ready to render again. With
    it, the video itself is carried over too, so that it can be captioned or repaired again without paying
    for a render. The voice is carried over either way, so it is not bought twice. Where the library cannot
    give a voice that says the script (it was changed after recording, say), a new render gets no prompt
    either: the `voice` and `direct` steps come first. Refuses, and makes nothing, if why_not() says so.
    """
    from vlogkit.pipeline import Run

    asset = get(sha)
    recipe = asset["recipe"]
    refused = why_not(asset)
    if refused:
        raise ValueError(refused)
    source = footage_of(asset) if footage else None
    if footage and (source is None or not file_of(source).is_file()):
        reason = {"probe": "a probe is only a test", "final": "this cut has captions burned in, and the video "
                  "behind it is not in the library"}.get(asset["role"], "its file is no longer in the library")
        raise ValueError(f"there is no clean footage here: {reason}")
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

    if not (clip or footage or kept("face")):
        raise ValueError("its face photo is not in the library, so it could not be rendered again")
    voice = {kind: kept(f"voice_{kind}") or kept(f"spare_voice_{kind}") for kind in ("mp3", "wav")}
    plan, timings = recipe.get("plan"), recipe.get("timings")
    prompt = recipe.get("full_prompt" if asset["role"] == "probe" else "prompt")   # never a probe's short one
    if recipe.get("revoiced") and prompt:
        if footage:     # it made this picture, so it stays; rendering it again is warned about
            meta["prompt_for_other_take"] = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        else:
            prompt = None
    spoken = _texts(_as_dict(timings).get("spans"))
    if not clip and spoken and spoken != _texts(plan.get("lines")):
        # The script was changed after the voice was recorded. Footage says what was voiced, so its captions
        # must too. A new render takes the new words, and needs a new voice and prompt for them first.
        voiced = _as_voiced(plan, timings) if footage and "spare_voice_mp3" not in recipe else None
        plan, timings, prompt = (voiced, timings, prompt) if voiced else (plan, None, None)
    if not (clip or footage or timings and all(voice.values())):
        prompt = None       # it was timed to a voice track that is not here, so it must not be rendered as it is

    base = f"again-{asset['title'] or 'asset'}"[:22]
    for attempt in range(100):
        try:
            run = Run.create(base if not attempt else f"{base}-{attempt}", runs_dir())
            break
        except FileExistsError:
            continue
    else:
        raise OSError("could not make a new run folder")

    try:
        # Written in the order the steps would make them, so that nothing looks out of date.
        run.write_json("run.json", meta)
        if kept("face"):
            shutil.copyfile(kept("face"), run.p("face.jpg"))
        if plan and not clip:
            run.write_json("plan.json", plan)
        if timings and all(voice.values()):
            run.write_json("timings.json", timings)
            shutil.copyfile(voice["mp3"], run.p("voice.mp3"))
            shutil.copyfile(voice["wav"], run.p("voice.wav"))
        if prompt:
            run.p("video_prompt.txt").write_text(prompt, encoding="utf-8")
        if recipe.get("checks"):
            run.write_json("frame_checks.json", recipe["checks"])
        if source:
            _copy(file_of(source), run.p("clip.mp4" if clip else "muse_raw.mp4"))
    except BaseException:
        shutil.rmtree(run.dir, ignore_errors=True)
        raise
    with _db() as db:
        db.execute("INSERT INTO uses VALUES (?,?,?,?)",
                   (asset["sha256"], run.dir.name, "footage" if footage else "recipe", _now()))
    return run.dir


def export(sha: str, dest: Path | str) -> Path:
    """Copy an asset out of the library. Never writes over a file that is already there. A destination that
    ends in a slash, or does not exist and has no extension, is a folder to put it in."""
    asset = get(sha)
    slash = str(dest).endswith(("/", os.sep))
    dest = Path(dest)
    folder = dest.is_dir() or (not dest.exists() and (slash or not dest.suffix))
    target = dest / f"{Path(asset['name']).stem}-{asset['sha256'][:8]}{Path(asset['path']).suffix}" \
        if folder else dest
    if target.exists():
        raise ValueError(f"{target} is already there")
    _copy(file_of(asset), target)
    return target

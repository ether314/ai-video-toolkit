"""Files the page sends in, and the names it may ask for. Nothing is trusted by its name: a file is
kept only if its first bytes are those of a picture or a video, and every lookup stays inside the
folder it belongs to.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

from videotests import cases, measure

from . import flow

MAX_FACE = 15_000_000
MAX_VIDEO = 300_000_000
SERVED = {
    ".mp4": "video/mp4", ".m4v": "video/mp4", ".mov": "video/quicktime", ".webm": "video/webm",
    ".mkv": "video/x-matroska", ".mp3": "audio/mpeg", ".wav": "audio/wav", ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png", ".webp": "image/webp", ".json": "text/plain; charset=utf-8",
    ".txt": "text/plain; charset=utf-8", ".ass": "text/plain; charset=utf-8", ".log": "text/plain; charset=utf-8",
}


def uploads_dir() -> Path:
    return Path(os.environ.get("STUDIO_UPLOADS_DIR") or cases.ROOT / "data" / "uploads")


def inside(folder: Path, name: str) -> Path:
    """`folder/name`, only if `name` is a plain file name of a kind that may be shown."""
    if (not name or len(name) > 200 or name.startswith(".") or "/" in name or "\\" in name or "\0" in name
            or Path(name).suffix.lower() not in SERVED):
        raise ValueError("not an allowed file name")
    path = folder / name
    if not path.is_file() or path.resolve().parent != folder.resolve():
        raise FileNotFoundError(name)
    return path


def video_path(ref: str) -> Path:
    """'runs/<run>/<name>' or 'inbox/<name>' -> the video file."""
    parts = str(ref).split("/")
    if len(parts) == 3 and parts[0] == "runs":
        path = inside(flow.run_path(parts[1]), parts[2])
    elif len(parts) == 2 and parts[0] == "inbox":
        path = inside(cases.inbox_dir(), parts[1])
    else:
        raise ValueError("not a video reference")
    if path.suffix.lower() not in measure.VIDEO_SUFFIXES:
        raise ValueError("that is not a video")
    return path


def video_ref(path: Path) -> str | None:
    path = Path(path).resolve()
    if path.parent == cases.inbox_dir().resolve():
        return f"inbox/{path.name}"
    if path.parent.parent == flow.runs_dir().resolve():
        return f"runs/{path.parent.name}/{path.name}"
    return None


def _picture_suffix(head: bytes) -> str | None:
    if head.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return ".webp"
    return None


def _is_video(head: bytes) -> bool:
    return head[4:8] == b"ftyp" or head.startswith(b"\x1a\x45\xdf\xa3")


def _stem(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "-", Path(name).stem).strip("-")[:60] or "upload"


def save_face(data: bytes, name: str) -> str:
    suffix = _picture_suffix(data[:16])
    if not suffix:
        raise ValueError("the face photo must be a JPEG, PNG or WebP picture")
    final = f"{_stem(name)}-{hashlib.sha256(data).hexdigest()[:8]}{suffix}"
    uploads_dir().mkdir(parents=True, exist_ok=True)
    (uploads_dir() / final).write_bytes(data)
    return final


def save_video(stream, length: int, name: str) -> str:
    """Put an uploaded clip in the inbox. Read in pieces, so a large file is not held in memory."""
    suffix = Path(name).suffix.lower()
    if suffix not in measure.VIDEO_SUFFIXES:
        raise ValueError(f"videos must be {', '.join(measure.VIDEO_SUFFIXES)}")
    folder = cases.inbox_dir()
    folder.mkdir(parents=True, exist_ok=True)
    temp = folder / f".upload-{os.urandom(8).hex()}{suffix}"
    digest, left, head = hashlib.sha256(), length, b""
    try:
        with open(temp, "wb") as handle:
            while left > 0:
                block = stream.read(min(left, 1 << 20))
                if not block:
                    raise ValueError("the upload was cut off")
                head = head or block[:16]
                if not _is_video(head):
                    raise ValueError("that file is not an MP4, MOV or WebM video")
                handle.write(block)
                digest.update(block)
                left -= len(block)
        measure.info(temp)
        final = f"{_stem(name)}-{digest.hexdigest()[:8]}{suffix}"
        temp.replace(folder / final)
        return final
    finally:
        temp.unlink(missing_ok=True)


def faces() -> list[dict]:
    """Pictures a new run can use: what was uploaded, then the photo of each earlier run."""
    found = []
    if uploads_dir().is_dir():
        found = [{"ref": p.name, "label": p.name} for p in sorted(uploads_dir().iterdir())
                 if p.suffix.lower() in (".jpg", ".png", ".webp")]
    for run in flow.list_runs():
        if (flow.runs_dir() / run["id"] / "face.jpg").is_file():
            found.append({"ref": f"run:{run['id']}", "label": f"photo from {run['id']}"})
    return found[:30]


def face_path(ref: str) -> Path:
    if not ref:
        raise ValueError("pick a face photo (or upload one)")
    if ref.startswith("run:"):
        return inside(flow.run_path(ref[4:]), "face.jpg").resolve()
    return inside(uploads_dir(), ref).resolve()


def save_plan(text: str) -> Path:
    if len(text) > 200_000:
        raise ValueError("the plan is too large")
    try:
        json.loads(text)
    except ValueError as err:
        raise ValueError(f"the plan is not valid JSON: {err}") from None
    uploads_dir().mkdir(parents=True, exist_ok=True)
    path = uploads_dir() / f"plan-{hashlib.sha256(text.encode()).hexdigest()[:10]}.json"
    path.write_text(text, encoding="utf-8")
    return path.resolve()

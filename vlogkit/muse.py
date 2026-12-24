"""Meta Muse Video 2 through OpenRouter's asynchronous video API (submit, poll, download)."""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Callable

from . import http, media
from .config import Settings

TERMINAL = {"completed", "failed", "cancelled", "expired"}
PUBLISHED_PRICE = 0.08      # $ per second at 720p, for when the live list cannot be read


def audio_ref_type() -> str:
    """The docs do not name the audio reference type for Muse; "audio_url" mirrors image_url/video_url.

    Read at call time (after .env is loaded). If the probe shows a 400 about it, set
    MUSE_AUDIO_REF_TYPE in .env.
    """
    return os.environ.get("MUSE_AUDIO_REF_TYPE", "audio_url")


class AudioRefRejected(http.ApiError):
    """OpenRouter or the provider refused the audio reference (type, size or data-URL form)."""


def _headers(st: Settings) -> dict:
    return {"Authorization": f"Bearer {st.openrouter()}", "Content-Type": "application/json"}


def live_price(st: Settings) -> float | None:
    """Price per second from the public video-models list, or None when it cannot be read."""
    try:
        reply = http.call(
            "OpenRouter", "GET", f"{st.openrouter_origin}/api/v1/videos/models", headers={}, tries=2, timeout=30
        )
        for model in reply.json().get("data", []):
            if model.get("id") == st.muse_model:
                price = float((model.get("pricing_skus") or {}).get("video_output_seconds_720p") or 0)
                return price or None
    except (http.ApiError, ValueError, KeyError):
        pass
    return None


def price_per_second(st: Settings) -> float:
    """Live price; falls back to the published $0.08/s."""
    return live_price(st) or PUBLISHED_PRICE


def build_payload(
    st: Settings,
    *,
    prompt: str,
    duration: int,
    aspect: str,
    face_data_url: str | None,
    audio_ref_url: str | None,
) -> dict:
    refs: list[dict] = []
    if face_data_url:
        refs.append({"type": "image_url", "image_url": {"url": face_data_url}})
    if audio_ref_url:
        kind = audio_ref_type()
        refs.append({"type": kind, kind: {"url": audio_ref_url}})
    payload = {
        "model": st.muse_model,
        "prompt": prompt,
        "duration": int(duration),
        "resolution": "720p",
        "aspect_ratio": aspect,
        "generate_audio": True,
    }
    if refs:
        payload["input_references"] = refs
    return payload


def submit(st: Settings, payload: dict) -> dict:
    url = f"{st.openrouter_origin}/api/v1/videos"
    try:
        # Sent once, never retried: a second POST after a lost reply could buy the same video twice.
        reply = http.call("OpenRouter (Muse)", "POST", url, headers=_headers(st), json=payload, timeout=180, tries=1)
    except http.ApiError as err:
        has_audio = any(r.get("type") == audio_ref_type() for r in payload.get("input_references", []))
        if has_audio and err.status in (400, 422) and "audio" in err.detail.lower():
            raise AudioRefRejected(err.service, err.status, err.detail) from None
        raise
    job = reply.json()
    if not job.get("polling_url"):
        raise http.ApiError("OpenRouter (Muse)", reply.status_code, f"no polling_url in {job}")
    return job


def unanswered(folder: Path, label: str) -> str:
    """A warning to show before paying, when the last submit for this step never got an answer."""
    if not (folder / f"{label}.unanswered.json").is_file() or (folder / f"{label}.job.json").is_file():
        return ""
    return ("The last time this was submitted no answer came back, so it may have been accepted and billed. "
            "Check your OpenRouter activity before paying again.")


def hold(path: Path):
    """Take the lock that says this process is waiting for a job. The system drops it when the process ends,
    however it ends, so a closed window leaves nothing behind that still counts. None if another has it."""
    handle = open(path, "a+b")
    try:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        return None
    return handle


def held(path: Path) -> bool:
    """Whether some process holds the lock on `path` now."""
    if not path.is_file():
        return False
    handle = hold(path)
    if handle is None:
        return True
    handle.close()
    return False


def _same_origin_video_url(st: Settings, link: str) -> str:
    prefix = f"{st.openrouter_origin}/api/v1/videos/"
    if not link.startswith(prefix):
        raise http.ApiError("OpenRouter (Muse)", 0, f"refusing to send credentials to unexpected URL {link!r}")
    return link


def wait(
    st: Settings,
    polling_url: str,
    *,
    timeout_s: float = 1500,
    on_tick: Callable[[str, float], None] | None = None,
) -> dict:
    url = _same_origin_video_url(st, polling_url)
    started = time.monotonic()
    while True:
        job = http.call("OpenRouter (Muse)", "GET", url, headers=_headers(st), timeout=60).json()
        status = job.get("status", "unknown")
        elapsed = time.monotonic() - started
        if on_tick:
            on_tick(status, elapsed)
        if status in TERMINAL:
            return job
        if elapsed > timeout_s:
            raise http.ApiError("OpenRouter (Muse)", 0, f"timed out after {int(elapsed)}s (job still {status})")
        time.sleep(st.poll_interval)


def download(st: Settings, job: dict, dest: Path) -> Path:
    urls = job.get("unsigned_urls") or []
    if not urls:
        raise http.ApiError("OpenRouter (Muse)", 0, "completed job has no unsigned_urls")
    url = _same_origin_video_url(st, urls[0])
    reply = http.call("OpenRouter (Muse)", "GET", url, headers=_headers(st), timeout=600)
    if reply.content[4:8] != b"ftyp":      # keep the job file, so that it can be collected again
        raise http.ApiError("OpenRouter (Muse)", reply.status_code, "the download is not a video; collect it again")
    with media.whole_file(dest) as part:
        part.write_bytes(reply.content)
    return dest

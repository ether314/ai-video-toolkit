"""Meta Muse Video 2 through OpenRouter's asynchronous video API (submit, poll, download)."""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Callable

from . import http
from .config import Settings

TERMINAL = {"completed", "failed", "cancelled", "expired"}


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


def price_per_second(st: Settings) -> float:
    """Live price from the public video-models list; falls back to the published $0.08/s."""
    try:
        reply = http.call(
            "OpenRouter", "GET", f"{st.openrouter_origin}/api/v1/videos/models", headers={}, tries=2, timeout=30
        )
        for model in reply.json().get("data", []):
            if model.get("id") == st.muse_model:
                skus = model.get("pricing_skus") or {}
                return float(skus.get("video_output_seconds_720p") or 0.08)
    except (http.ApiError, ValueError, KeyError):
        pass
    return 0.08


def build_payload(
    st: Settings,
    *,
    prompt: str,
    duration: int,
    aspect: str,
    face_data_url: str,
    audio_ref_url: str | None,
) -> dict:
    refs: list[dict] = [{"type": "image_url", "image_url": {"url": face_data_url}}]
    if audio_ref_url:
        kind = audio_ref_type()
        refs.append({"type": kind, kind: {"url": audio_ref_url}})
    return {
        "model": st.muse_model,
        "prompt": prompt,
        "duration": int(duration),
        "resolution": "720p",
        "aspect_ratio": aspect,
        "generate_audio": True,
        "input_references": refs,
    }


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
    try:
        job = reply.json()
        if job.get("id") and job.get("polling_url"):
            return job
    except (ValueError, AttributeError):    # not JSON, or not an object
        job = reply.text
    # Accepted, but the job cannot be followed: the 2xx status tells the caller it may have been bought.
    raise http.ApiError("OpenRouter (Muse)", reply.status_code, f"no job id and polling_url in {str(job)[:300]!r}")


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


def backup_path(dest: Path) -> Path:
    """The first free numbered name beside `dest`: muse_raw.mp4 -> muse_raw.1.mp4, muse_raw.2.mp4, ..."""
    number = 1
    while (path := dest.with_name(f"{dest.stem}.{number}{dest.suffix}")).exists():
        number += 1
    return path


def download(st: Settings, job: dict, dest: Path) -> Path | None:
    """Save the finished video as `dest`. A render already there was paid for too, so it is renamed
    to a numbered backup, never overwritten. Returns the backup's path, or None if there was none."""
    urls = job.get("unsigned_urls") or []
    if not urls:
        raise http.ApiError("OpenRouter (Muse)", 0, "completed job has no unsigned_urls")
    url = _same_origin_video_url(st, urls[0])
    reply = http.call("OpenRouter (Muse)", "GET", url, headers=_headers(st), timeout=600)
    part = dest.with_name(f"{dest.name}.part")     # a half-written file never takes the real name
    part.write_bytes(reply.content)
    kept = backup_path(dest) if dest.exists() else None
    if kept:
        os.replace(dest, kept)
    os.replace(part, dest)
    return kept

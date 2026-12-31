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
    except ValueError:
        raise http.ApiError("OpenRouter (Muse)", reply.status_code, "the reply is not JSON") from None
    if not (isinstance(job, dict) and job.get("id") and job.get("polling_url")):
        raise http.ApiError("OpenRouter (Muse)", reply.status_code, f"no id or polling_url in {str(job)[:300]}")
    return job


def refused(err: http.ApiError) -> bool:
    """True only when a failed submit certainly bought nothing: the request was turned down (4xx).

    No reply, a timeout (also HTTP 408), a 5xx or a reply that cannot be read can all follow an accepted job.
    """
    return 400 <= err.status < 500 and err.status != 408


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
    dest.write_bytes(reply.content)
    return dest

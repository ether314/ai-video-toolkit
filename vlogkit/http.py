"""Shared HTTP helper: retries, readable errors, never follows redirects with credentials."""
from __future__ import annotations

import time

import requests

RETRYABLE = {429, 500, 502, 503, 504}


class ApiError(RuntimeError):
    def __init__(self, service: str, status: int, detail: str):
        super().__init__(f"{service} returned HTTP {status}: {detail}")
        self.service = service
        self.status = status
        self.detail = detail
        self.never_sent = False       # True: the connection was never made, so the service saw nothing


def _detail(response: requests.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return response.text[:400]
    if isinstance(body, dict):
        err = body.get("error", body)
        if isinstance(err, dict):
            return str(err.get("message") or err.get("title") or err)[:600]
        return str(err)[:600]
    return str(body)[:400]


def call(
    service: str,
    method: str,
    url: str,
    *,
    headers: dict,
    tries: int = 3,
    timeout: float = 120,
    **kwargs,
) -> requests.Response:
    """One HTTP call with retry on rate limits / transient 5xx. Raises ApiError on failure."""
    for attempt in range(tries):
        last = attempt == tries - 1
        try:
            response = requests.request(
                method, url, headers=headers, timeout=timeout, allow_redirects=False, **kwargs
            )
        except requests.RequestException as exc:
            if last:
                error = ApiError(service, 0, f"network error ({exc.__class__.__name__})")
                why = type(getattr(exc.args[0] if exc.args else None, "reason", None)).__name__
                error.never_sent = isinstance(exc, requests.ConnectTimeout) or why in (
                    "NewConnectionError", "NameResolutionError")
                raise error from None
            time.sleep(2 ** attempt * 2)
            continue
        if response.status_code in RETRYABLE and not last:
            time.sleep(2 ** attempt * 2)
            continue
        if response.status_code >= 300:
            raise ApiError(service, response.status_code, _detail(response))
        return response
    raise ApiError(service, 0, "unreachable")

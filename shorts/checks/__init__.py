"""The library of quality checks. One module per family in this folder; each check is one function.

    from shorts.checks import check, passed, warned, failed, skipped

    @check("audio.clipping", category="audio", summary="No clipped samples", needs=("audio",))
    def clipping(media):
        limit = media.spec.get("audio.clipping", "max_share", 0.001)     # platforms.json may override
        share = ...
        if share > limit:
            return failed(f"{share:.2%} of samples are clipped", measured=share, expected=f"<= {limit:.2%}",
                          fixes=("audio.limit",))
        return passed(measured=share)

Categories: delivery, audio, picture, text, hook, pacing, loop, compliance, content.
`needs` names the streams a check cannot work without ("video", "audio"); it is skipped when one is missing.
`formats` limits a check to videos whose meta says they are of those formats; empty means every video.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from shorts.registry import Registry

registry = Registry("shorts.checks", "check")

CATEGORIES = ("delivery", "audio", "picture", "text", "hook", "pacing", "loop", "compliance", "content")


@dataclass(frozen=True)
class Result:
    status: str                  # "pass", "warn", "fail", "skip" or "error"
    message: str = ""
    measured: Any = None         # JSON-safe
    expected: str = ""
    fixes: tuple = ()            # ids of fixes that may help


@dataclass(frozen=True)
class Check:
    id: str
    category: str
    summary: str
    run: Callable
    needs: tuple = ("video",)
    formats: tuple = ()
    weight: float = 1.0


def check(ident: str, *, category: str, summary: str, needs: tuple = ("video",), formats: tuple = (),
          weight: float = 1.0):
    if category not in CATEGORIES:
        raise ValueError(f"{ident}: category must be one of {', '.join(CATEGORIES)}")

    def add(function):
        registry.add(ident, Check(ident, category, summary, function, tuple(needs), tuple(formats), weight))
        return function
    return add


def passed(message: str = "", *, measured=None, expected: str = "") -> Result:
    return Result("pass", message, measured, expected)


def warned(message: str, *, measured=None, expected: str = "", fixes: tuple = ()) -> Result:
    return Result("warn", message, measured, expected, tuple(fixes))


def failed(message: str, *, measured=None, expected: str = "", fixes: tuple = ()) -> Result:
    return Result("fail", message, measured, expected, tuple(fixes))


def skipped(message: str) -> Result:
    return Result("skip", message)

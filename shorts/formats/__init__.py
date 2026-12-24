"""Video formats: recipes that turn assets into a Timeline. One module per format.

    from shorts.formats import video_format

    @video_format("photo_slideshow", summary="Photos in motion, cut to music", needs=("image",))
    def build(assets, options):         # assets: [Asset]; options: dict (title, text, seed, seconds, ...)
        return Timeline(...)            # no rendering here

`needs` lists the asset kinds that must be present. A format is deterministic for the same assets, options and
seed, puts a hook text or a moving picture in its first second, and sets timeline.meta["format"] to its id.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from shorts.registry import Registry

registry = Registry("shorts.formats", "format")


@dataclass(frozen=True)
class Format:
    id: str
    summary: str
    build: Callable
    needs: tuple = ()


def video_format(ident: str, *, summary: str, needs: tuple = ()):
    def add(function):
        registry.add(ident, Format(ident, summary, function, tuple(needs)))
        return function
    return add


def make(ident: str, assets: list, options: dict | None = None):
    item = registry.get(ident)
    missing = [kind for kind in item.needs if not any(a.kind == kind for a in assets)]
    if missing:
        raise ValueError(f"{ident} needs at least one {' and one '.join(missing)} asset")
    return item.build(assets, dict(options or {}))

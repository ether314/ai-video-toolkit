"""Video formats: recipes that turn assets into a Timeline. One module per format.

    from shorts.formats import video_format

    @video_format("photo_slideshow", summary="Photos in motion, cut to music", needs=("image",))
    def build(assets, options):         # assets: [Asset]; options: dict (title, text, seed, seconds, ...)
        return Timeline(...)            # no rendering here

`needs` lists the asset kinds that must be present. A format is deterministic for the same assets, options and
seed, puts a hook text or a moving picture in its first second, and sets timeline.meta["format"] to its id.

make() then adds to timeline.meta what the compliance checks read, so a format does not have to: "assets", one
record (Asset.to_dict) per given asset that a clip or track draws or plays, with "path" as the timeline spells it;
and "ai_generated" true when anything used is AI-made. A format that draws a file of its own (a card it painted, or
a file derived from an asset) adds that file's record to meta["assets"] itself, AI flag included; make() keeps it.

make() never sets "ai_disclosure": it says that the post will be labeled as AI-made, which only whoever posts can
promise. Until it is set, compliance.ai_disclosure fails a video that uses AI-made material.
"""
from __future__ import annotations

import os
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


def _record_assets(timeline, assets: list) -> None:
    """Add to timeline.meta the records of the assets used, and the AI flag that follows from them."""
    by_file: dict[str, list] = {}
    for asset in assets:
        by_file.setdefault(os.path.realpath(asset.path), []).append(asset)
    meta = timeline.meta
    records = list(meta.get("assets") or [])
    for src in dict.fromkeys(os.path.normpath(item.src) for item in (*timeline.clips, *timeline.tracks)):
        for asset in by_file.get(os.path.realpath(src), ()):
            record = {**asset.to_dict(), "path": src}      # the checks match a record to the timeline by its path
            if record not in records:
                records.append(record)
    if records:
        meta["assets"] = records
    marked = [*records, *(c for c in meta.get("credits") or () if isinstance(c, dict))]
    if (meta.get("ai_generated") is True or meta.get("ai_persona") is True
            or any(record.get("ai_generated") is True for record in marked)):
        meta["ai_generated"] = True


def make(ident: str, assets: list, options: dict | None = None):
    item = registry.get(ident)
    missing = [kind for kind in item.needs if not any(a.kind == kind for a in assets)]
    if missing:
        raise ValueError(f"{ident} needs at least one {' and one '.join(missing)} asset")
    given = list(assets)                                   # build may sort or empty the list it is handed
    timeline = item.build(assets, dict(options or {}))
    _record_assets(timeline, given)
    return timeline

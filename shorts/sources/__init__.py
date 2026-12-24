"""Where raw material comes from. One module per source.

    from shorts.sources import source

    @source("folder", summary="Videos, photos and songs from a folder")
    def collect(query, into, **options):     # returns [Asset]; `query` is a path, a search or a URL list
        ...

A source that downloads uses the provider's official API or feed, records license, credit and url on every
asset, and stays within the provider's terms. It never scrapes a site that forbids it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from shorts.registry import Registry

registry = Registry("shorts.sources", "source")


@dataclass(frozen=True)
class Source:
    id: str
    summary: str
    collect: Callable


def source(ident: str, *, summary: str):
    def add(function):
        registry.add(ident, Source(ident, summary, function))
        return function
    return add

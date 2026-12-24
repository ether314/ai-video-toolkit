"""Finds plugins by importing every module of a package, so adding a plugin means adding one file.

Plugin modules import optional or heavy packages (onnxruntime, models) inside their functions, not at the top,
so that listing plugins never needs them. A module that fails to import is recorded in `broken`, not fatal.
"""
from __future__ import annotations

import importlib
import pkgutil


class Registry:
    def __init__(self, package: str, kind: str):
        self.package = package
        self.kind = kind
        self.broken: dict[str, str] = {}
        self._items: dict[str, object] = {}
        self._loaded = False

    def add(self, ident: str, item):
        if ident in self._items:
            raise ValueError(f"two {self.kind} plugins are called {ident!r}")
        self._items[ident] = item
        return item

    def load(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        package = importlib.import_module(self.package)
        for module in pkgutil.iter_modules(package.__path__):
            if module.name.startswith("_"):
                continue
            name = f"{self.package}.{module.name}"
            try:
                importlib.import_module(name)
            except Exception as error:      # one bad plugin must not take the others down
                self.broken[name] = f"{type(error).__name__}: {error}"

    def all(self) -> dict:
        self.load()
        return dict(sorted(self._items.items()))

    def get(self, ident: str):
        items = self.all()
        if ident not in items:
            raise KeyError(f"no {self.kind} called {ident!r}; there are: {', '.join(items) or 'none'}")
        return items[ident]

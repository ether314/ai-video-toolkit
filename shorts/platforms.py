"""What each platform expects. The numbers live in data/platforms.json; a platform only lists what differs
from "default". A check reads `spec.get("its.check_id", "key", fallback)`, so a new check keeps its own default
in its module and needs an entry here only where platforms differ."""
from __future__ import annotations

import json
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data" / "platforms.json"


class PlatformSpec:
    def __init__(self, name: str, values: dict):
        self.name = name
        self.values = values

    def get(self, group: str, key: str, fallback=None):
        return self.values.get(group, {}).get(key, fallback)


def names() -> list[str]:
    return sorted(json.loads(DATA.read_text(encoding="utf-8"))["platforms"])


def load(name: str = "default") -> PlatformSpec:
    data = json.loads(DATA.read_text(encoding="utf-8"))["platforms"]
    if name not in data:
        raise KeyError(f"unknown platform {name!r}; there are: {', '.join(sorted(data))}")
    merged = {group: dict(values) for group, values in data["default"].items()}
    for group, values in data[name].items():
        merged.setdefault(group, {}).update(values)
    return PlatformSpec(name, merged)

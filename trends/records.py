"""The two shapes everything else uses.

A Signal is one observation: "on this day, this source showed this hashtag with these numbers".
A theme is something you could make a video about. Signals pile up over time; themes are chosen.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass, fields
from datetime import date
from urllib.parse import urlsplit

KINDS = ("hashtag", "sound", "format", "headline")
# How the data was obtained, shown next to it so it is never mistaken for an official ranking.
AUTHORIZATION = ("manual", "public_feed", "official_api", "third_party")


@dataclass
class Signal:
    kind: str
    name: str
    source: str
    authorization: str
    observed_at: str                 # YYYY-MM-DD
    source_url: str = ""
    region: str = ""
    window: str = ""                 # e.g. "7d"
    rank: int | None = None
    posts: int | None = None         # missing numbers stay empty; nothing is estimated
    views: int | None = None
    note: str = ""

    def __post_init__(self):
        self.name = " ".join(str(self.name).split()).lstrip("#") if self.kind == "hashtag" else " ".join(str(self.name).split())
        if self.kind not in KINDS:
            raise ValueError(f"unknown kind {self.kind!r} (use one of {', '.join(KINDS)})")
        if self.authorization not in AUTHORIZATION:
            raise ValueError(f"unknown authorization {self.authorization!r}")
        if not self.name:
            raise ValueError("a signal needs a name")
        date.fromisoformat(self.observed_at)
        if self.source_url and not web_url(self.source_url):
            raise ValueError("source_url must start with http:// or https://")

    @property
    def key(self) -> str:
        return f"{self.kind}:{self.name.casefold()}:{self.region.upper()}"

    def as_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(data: dict) -> "Signal":
        known = {f.name for f in fields(Signal)}
        kept = {k: v for k, v in data.items() if k in known}
        if not web_url(kept.get("source_url")):
            kept["source_url"] = ""      # a stored link that cannot be opened must not lose the whole snapshot
        return Signal(**kept)


def web_url(url: str) -> bool:
    """An http or https address with a host, and a port that is a number if it names one."""
    if not isinstance(url, str) or not re.match(r"^https?://[^\s<>\"']+$", url):
        return False
    try:
        parts = urlsplit(url)
        parts.port                       # raises for a port that is not a number
    except ValueError:
        return False
    return bool(parts.hostname)


def slug(text: str) -> str:
    """A short ASCII id. Names that a-z cannot spell get a few characters of their hash, so that two never collide."""
    folded = text.casefold()
    plain = re.sub(r"[^a-z0-9]+", "-", folded).strip("-")[:60]
    if plain and not any(c.isalnum() and not c.isascii() for c in folded):
        return plain
    return f"{plain[:50].strip('-') or 'theme'}-{hashlib.sha1(folded.encode('utf-8')).hexdigest()[:8]}"


_SUFFIX = {"": 1, "k": 1_000, "m": 1_000_000, "b": 1_000_000_000}


def count(text) -> int | None:
    """'12.3K', '4M', '1,204' -> a number. None for anything else."""
    if text is None or isinstance(text, bool):
        return None
    if isinstance(text, (int, float)):
        return int(text) if text >= 0 else None
    match = re.fullmatch(r"\s*([\d][\d,]*(?:\.\d+)?)\s*([kKmMbB]?)\+?\s*", str(text))
    if not match:
        return None
    return int(round(float(match.group(1).replace(",", "")) * _SUFFIX[match.group(2).lower()]))


def theme(data: dict) -> dict:
    """A theme with every field present, ready to store or show. Raises ValueError without a name."""
    name = " ".join(str(data.get("name", "")).split())
    if not name:
        raise ValueError("a theme needs a name")
    sources = []
    for item in data.get("sources") or []:
        url = item.get("url", "") if isinstance(item, dict) else str(item)
        if web_url(url):
            sources.append({"url": url, "date": (item.get("date") or "") if isinstance(item, dict) else ""})
    try:
        seconds = int(data.get("typical_seconds") or 0)
    except (TypeError, ValueError):
        seconds = 0
    return {
        "id": slug(str(data.get("id") or name)),
        "name": name[:120],
        "category": str(data.get("category") or "ai-video format")[:60],
        "description": str(data.get("description") or "")[:2000],
        "hashtags": [str(h).strip().lstrip("#")[:80] for h in (data.get("hashtags") or []) if str(h).strip()][:20],
        "hook": str(data.get("hook") or "")[:600],
        "typical_seconds": max(0, min(seconds, 600)),
        "length_is_estimate": bool(data.get("length_is_estimate")),
        "ai_defects": [str(d)[:200] for d in (data.get("ai_defects") or data.get("ai_defects_to_watch") or [])][:12],
        "sources": sources[:10],
        "added": str(data.get("added") or date.today().isoformat()),
        "status": "ignored" if data.get("status") == "ignored" else "active",
        "verified": bool(data.get("verified")),
    }

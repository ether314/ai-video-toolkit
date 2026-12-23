"""The history on disk. Signals are written once, as dated snapshots, and never edited; momentum
and theme scores are worked out from them when asked.

  <data>/snapshots/2026-12-23T101500-paste.json
  <data>/themes.json          your themes, and your changes to the built-in ones
"""
from __future__ import annotations

import json
import math
import os
import secrets
from datetime import date, datetime
from pathlib import Path

from .records import Signal, theme

ROOT = Path(__file__).resolve().parent.parent
SEED = Path(__file__).with_name("seed_themes.json")
HALF_LIFE_DAYS = 21.0
CURRENT_DAYS = 14            # a sighting older than this says nothing about what is rising now


def data_dir() -> Path:
    return Path(os.environ.get("TRENDS_DATA_DIR") or ROOT / "data" / "trends")


def _write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(path)


def _numbered(signal: Signal) -> bool:
    return (signal.views, signal.posts, signal.rank) != (None, None, None)


def _recent(day: str, today: date) -> bool:
    try:
        return (today - date.fromisoformat(day)).days <= CURRENT_DAYS
    except ValueError:
        return False


class Store:
    def __init__(self, path: Path | None = None, seed: Path | None = SEED):
        self.dir = Path(path) if path else data_dir()
        self.seed = seed

    # ----------------------------------------------------------------- signals
    def add(self, signals: list[Signal], label: str) -> Path | None:
        if not signals:
            return None
        stamp = datetime.now().strftime("%Y-%m-%dT%H%M%S%f")[:-3]
        # the random part keeps two snapshots made in the same instant from replacing each other
        path = self.dir / "snapshots" / f"{stamp}-{label}-{secrets.token_hex(3)}.json"
        _write(path, [s.as_dict() for s in signals])
        return path

    def signals(self) -> list[Signal]:
        found: list[Signal] = []
        for path in sorted((self.dir / "snapshots").glob("*.json")):
            try:
                rows = json.loads(path.read_text(encoding="utf-8"))
                found += [Signal.from_dict(row) for row in rows]
            except (ValueError, TypeError, KeyError, AttributeError):
                print(f"  note: {path.name} is damaged and was skipped")
        return found

    def momentum(self) -> list[dict]:
        """One row per hashtag or sound: its latest numbers and how they changed since the previous
        day that has numbers for the same time window. `change` is None until there is such a day.

        A mention without numbers (a public feed) counts as a sighting but never hides numbers."""
        by_key: dict[str, dict[tuple[str, str], Signal]] = {}
        for signal in self.signals():
            if signal.kind != "headline":
                entries = by_key.setdefault(signal.key, {})
                older = entries.get((signal.observed_at, signal.window))
                if older is None or _numbered(signal):
                    entries[(signal.observed_at, signal.window)] = signal
        rows = []
        for entries in by_key.values():
            ordered = [entries[k] for k in sorted(entries)]
            dates = sorted({s.observed_at for s in ordered})
            pool = [s for s in ordered if _numbered(s)] or ordered
            latest = max(reversed(pool), key=lambda s: s.observed_at)
            earlier = [s for s in pool if s.observed_at < latest.observed_at and s.window == latest.window]
            previous = earlier[-1] if earlier else None
            change, basis = None, ""
            if previous:
                for field in ("views", "posts"):
                    now, then = getattr(latest, field), getattr(previous, field)
                    if now is not None and then:
                        change, basis = (now - then) / then, field
                        break
                if change is None and latest.rank and previous.rank:
                    # divided by the larger of the two, so that a fall reads as -99% and not -8900%
                    change, basis = (previous.rank - latest.rank) / max(previous.rank, latest.rank), "rank"
            rows.append({
                **latest.as_dict(), "first_seen": dates[0], "last_seen": dates[-1], "days_seen": len(dates),
                "change": None if change is None else round(change, 3), "change_basis": basis,
            })
        rows.sort(key=lambda r: (r["last_seen"], r["change"] or 0, r["views"] or r["posts"] or 0), reverse=True)
        return rows

    def headlines(self, limit: int = 60) -> list[dict]:
        latest: dict[str, Signal] = {}
        for signal in self.signals():
            if signal.kind == "headline":
                latest[signal.source_url or signal.name] = signal
        ordered = sorted(latest.values(), key=lambda s: s.observed_at, reverse=True)
        return [s.as_dict() for s in ordered[:limit]]

    # ----------------------------------------------------------------- themes
    def _own(self) -> dict[str, dict]:
        path = self.dir / "themes.json"
        if not path.is_file():
            return {}
        return {t["id"]: t for t in json.loads(path.read_text(encoding="utf-8"))}

    def _seeded(self) -> dict[str, dict]:
        if not self.seed or not Path(self.seed).is_file():
            return {}
        data = json.loads(Path(self.seed).read_text(encoding="utf-8"))
        return {t["id"]: t for t in (theme(row) for row in data["themes"])}

    def save_theme(self, data: dict) -> dict:
        own = self._own()
        clean = theme(data)
        own[clean["id"]] = clean
        _write(self.dir / "themes.json", list(own.values()))
        return clean

    def set_status(self, theme_id: str, status: str) -> dict:
        current = self.theme(theme_id)
        return self.save_theme({**current, "status": status})

    def theme(self, theme_id: str) -> dict:
        found = {**self._seeded(), **self._own()}.get(theme_id)
        if not found:
            raise KeyError(f"no theme called {theme_id!r}")
        return found

    def themes(self, *, include_ignored: bool = False, today: date | None = None) -> list[dict]:
        """Themes, best first. score = freshness of the newest source x how many sources, plus a bonus
        for each of its hashtags that is new or rising in your own recent snapshots."""
        today = today or date.today()
        rising: dict[str, dict] = {}
        for row in self.momentum():                      # the best region's row for each hashtag
            if row["kind"] != "hashtag" or not _recent(row["last_seen"], today):
                continue
            if row["change"] is not None and row["change"] <= 0:
                continue
            name = row["name"].casefold()
            if name not in rising or (row["change"] or 0) > (rising[name]["change"] or 0):
                rising[name] = row
        ranked = []
        for item in {**self._seeded(), **self._own()}.values():
            if item["status"] == "ignored" and not include_ignored:
                continue
            dates = [s["date"] for s in item["sources"] if s.get("date")] or [item["added"]]
            try:
                newest = max(date.fromisoformat(d if len(d) > 7 else d + "-01") for d in dates)
                age = max((today - newest).days, 0)
            except ValueError:
                age = 90
            freshness = math.pow(0.5, age / HALF_LIFE_DAYS)
            backing = 1 + math.log2(max(len(item["sources"]), 1))
            matches = [rising[h.casefold()] for h in item["hashtags"] if h.casefold() in rising]
            bonus = sum(0.5 + min(m["change"] or 0.0, 1.0) for m in matches)
            ranked.append({**item, "score": round(freshness * backing + bonus, 2), "age_days": age,
                           "seen_in_your_data": [m["name"] for m in matches]})
        ranked.sort(key=lambda t: t["score"], reverse=True)
        return ranked

"""Automatic repairs, and the loop that applies them.

One module per family in this folder:

    from shorts.fixes import fix

    @fix("audio.normalize", summary="Bring loudness to the target", addresses=("audio.loudness",), order=80)
    def normalize(media, out):        # write the repaired video to `out`; return False if there is nothing to do
        ...
        return True

`order` sets the turn: structure first (trim, reframe: 10-39), then picture (40-59), text (60-69), sound (70-89),
packaging (90-99).

A fix is only kept when the report gets better and no check that was not failing before fails after it.
A check that gave an answer before (pass, warn or fail) and is skipped or missing after the fix counts as a refusal:
a check that could not measure anything is not a pass or an improvement.
"""
from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from shorts.media import Media
from shorts.registry import Registry
from shorts.report import Report, run_checks

registry = Registry("shorts.fixes", "fix")


@dataclass(frozen=True)
class Fix:
    id: str
    summary: str
    apply: Callable
    addresses: tuple             # check ids this fix can help with
    order: int = 50


def fix(ident: str, *, summary: str, addresses: tuple, order: int = 50):
    def add(function):
        registry.add(ident, Fix(ident, summary, function, tuple(addresses), order))
        return function
    return add


@dataclass
class Outcome:
    path: Path                   # the best version
    before: Report
    after: Report
    applied: list = field(default_factory=list)
    rejected: list = field(default_factory=list)     # (fix id, why)


def _bad(report: Report) -> set:
    return set(report.ids("fail", "error"))


def _dropped(new: Report, old: Report) -> list:
    """Checks that gave an answer before the fix (pass, warn or fail) and did not run after it (skip or missing)."""
    return sorted(ident for ident, result in old.results.items()
                  if result.status in ("pass", "warn", "fail")
                  and (ident not in new.results or new.results[ident].status == "skip"))


def _better(new: Report, old: Report) -> bool:
    if _dropped(new, old) or _bad(new) - _bad(old):
        return False
    return (len(_bad(new)), -new.score) < (len(_bad(old)), -old.score)


def improve(path: Path, work: Path, *, platform: str = "default", rounds: int = 3, meta: dict | None = None) -> Outcome:
    """Try the fixes that answer what is wrong, keeping each only when it helps. `path` is never changed."""
    work.mkdir(parents=True, exist_ok=True)
    current = Path(path).resolve()
    meta = Media(current, platform, meta).meta          # kept for every later version of the video
    before = report = run_checks(Media(current, platform, meta))
    outcome = Outcome(current, before, before)
    for turn in range(rounds):
        kept = False
        for item in sorted(registry.all().values(), key=lambda f: (f.order, f.id)):
            troubled = set(report.ids("fail", "warn"))
            if not troubled.intersection(item.addresses):
                continue
            trial = work / f"{turn}-{item.id.replace('.', '-')}.mp4"
            try:
                if not item.apply(Media(current, platform, meta), trial):
                    continue
                candidate = run_checks(Media(trial, platform, meta))
            except Exception as error:
                outcome.rejected.append((item.id, f"{type(error).__name__}: {error}"))
                continue
            dropped = _dropped(candidate, report)
            if dropped:
                outcome.rejected.append((item.id, f"checks no longer ran: {', '.join(dropped)}"))
            elif _better(candidate, report):
                current, report, kept = trial, candidate, True
                outcome.applied.append(item.id)
            else:
                outcome.rejected.append((item.id, "did not improve the report"))
        if not kept:
            break
    outcome.path, outcome.after = current, report
    return outcome


def keep(outcome: Outcome, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(outcome.path, dest)
    return dest

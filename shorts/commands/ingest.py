"""python shorts.py ingest <files or folders> [--source NAME] [--library DIR] [--tag TAG] [--ai | --not-ai]

Adds them to <library>/catalog.json (see shorts/library.py): each asset once, with its credits. --source, --license,
--credit, --url, --tag and --ai fill in what a file's own <name>.meta.json or credits.json does not say.
One ingest at a time writes a library; a second one is refused.
Exits 1 when any file was rejected.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

from shorts.library import locked


def register(sub):
    p = sub.add_parser("ingest", help="add footage, photos and songs to the library")
    p.add_argument("paths", nargs="+", type=Path, help="files or folders")
    p.add_argument("--library", type=Path, default=Path("library"), help="the folder that holds catalog.json")
    p.add_argument("--source", default="", help="where these came from")
    p.add_argument("--license", default="", help="their license, as the provider states it")
    p.add_argument("--credit", default="", help="who to credit")
    p.add_argument("--url", default="", help="where they can be looked up again")
    p.add_argument("--tag", action="append", default=[], help="a tag for all of them (repeat for more)")
    ai = p.add_mutually_exclusive_group()
    ai.add_argument("--ai", dest="ai_generated", action="store_true", default=None, help="they are AI-generated")
    ai.add_argument("--not-ai", dest="ai_generated", action="store_false", help="they are not AI-generated")
    p.set_defaults(run=run)


def run(args) -> int:
    with locked(args.library) as library:
        try:
            outcomes = library.ingest(args.paths, source=args.source, license=args.license, credit=args.credit,
                                      url=args.url, ai_generated=args.ai_generated, tags=args.tag)
        finally:
            library.save()                  # an interrupted run keeps what it has measured
    for outcome in outcomes:
        more = (f" of {outcome.of}" if outcome.of else "") + (f": {outcome.reason}" if outcome.reason else "")
        print(f"  {outcome.status:14} {outcome.path}{more}")
    counts = Counter(outcome.status for outcome in outcomes)
    summary = ", ".join(f"{count} {status}" for status, count in counts.items()) or "nothing to ingest"
    held = sum(1 for entry in library.assets if entry.path)
    parked = len(library.assets) - held
    waiting = f", and {parked} without a file, kept for credits or an AI flag" if parked else ""
    print(f"{summary}; {library.path} holds {held} assets{waiting}")
    return 1 if counts["rejected"] else 0

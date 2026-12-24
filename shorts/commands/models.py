"""python shorts.py models [--fetch]: the local models, and downloading them ahead of time."""
from __future__ import annotations

from shorts import models


def register(sub):
    p = sub.add_parser("models", help="list the local models, or download them")
    p.add_argument("--fetch", action="store_true", help="download every model now")
    p.set_defaults(run=run)


def run(args) -> int:
    failed = 0
    for name, model in models.CATALOG.items():
        if args.fetch:
            try:
                models.fetch(name)
            except models.ModelUnavailable as error:
                print(f"  !! {error}")
                failed += 1
        state = "here" if models.have(name) else "not downloaded"
        print(f"  {name:12} {model.bytes / 1e6:6.1f} MB  {model.license:22} {state:15} {model.does}")
    return 1 if failed else 0

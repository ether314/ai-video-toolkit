"""python shorts.py models [--fetch]: the local models, and downloading them ahead of time."""
from __future__ import annotations

from shorts import models


def register(sub):
    p = sub.add_parser("models", help="list the local models, or download them")
    p.add_argument("--fetch", action="store_true", help="download every model now")
    p.set_defaults(run=run)


def run(args) -> int:
    failed = 0
    rows = [(name, model, models.fetch, models.have) for name, model in models.CATALOG.items()]
    rows += [(name, model, models.fetch_folder, models.have_folder) for name, model in models.FOLDERS.items()]
    for name, model, fetch, have in rows:
        if args.fetch:
            try:
                fetch(name)
            except models.ModelUnavailable as error:
                print(f"  !! {error}")
                failed += 1
        state = "here" if have(name) else "not downloaded"
        print(f"  {name:16} {model.bytes / 1e6:6.1f} MB  {model.license:22} {state:15} {model.does}")
    return 1 if failed else 0

"""python shorts.py list [checks|fixes|formats|sources]"""
from __future__ import annotations

from shorts.checks import registry as checks
from shorts.fixes import registry as fixes
from shorts.formats import registry as formats
from shorts.sources import registry as sources

KINDS = {"checks": checks, "fixes": fixes, "formats": formats, "sources": sources}


def register(sub):
    p = sub.add_parser("list", help="what the pipeline can check, fix, make and ingest")
    p.add_argument("kind", nargs="?", choices=sorted(KINDS))
    p.set_defaults(run=run)


def run(args) -> int:
    for name, registry in KINDS.items():
        if args.kind and name != args.kind:
            continue
        items = registry.all()
        print(f"{name} ({len(items)}):")
        for ident, item in items.items():
            print(f"  {ident:32} {item.summary}")
        for module, why in registry.broken.items():
            print(f"  !! {module}: {why}")
    return 0

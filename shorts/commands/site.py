"""python shorts.py site -o folder: one HTML page listing what the pipeline can check, fix, make and ingest."""
from __future__ import annotations

import html
from pathlib import Path

from shorts.checks import registry as checks
from shorts.fixes import registry as fixes
from shorts.formats import registry as formats
from shorts.sources import registry as sources

STYLE = ("body{font:15px/1.5 system-ui,sans-serif;margin:0;padding:32px;background:#0f1115;color:#e8eaf0}"
         "h1{margin:0 0 4px}p{color:#9aa3b2;margin:0 0 24px}h2{margin:28px 0 8px;font-size:18px}"
         ".grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:10px}"
         ".card{background:#1a1e27;border:1px solid #2a303d;border-radius:10px;padding:10px 14px}"
         ".card b{display:block;font-family:ui-monospace,monospace;font-size:13px;color:#7cc4ff}")


def register(sub):
    p = sub.add_parser("site", help="write an overview page of the plugins")
    p.add_argument("-o", "--out", type=Path, default=Path("shorts-out/site"))
    p.set_defaults(run=run)


def page() -> str:
    sections = []
    for title, registry in (("Quality checks", checks), ("Fixes", fixes), ("Formats", formats), ("Sources", sources)):
        items = registry.all()
        cards = "".join(f'<div class="card"><b>{html.escape(i)}</b>{html.escape(item.summary)}</div>'
                        for i, item in items.items())
        sections.append(f"<h2>{title} ({len(items)})</h2><div class=\"grid\">{cards or '<p>none yet</p>'}</div>")
    total = len(checks.all())
    return (f"<!doctype html><meta charset=\"utf-8\"><title>Shorts pipeline</title><style>{STYLE}</style>"
            f"<h1>Shorts pipeline</h1><p>{total} quality checks and growing. Local and free.</p>{''.join(sections)}")


def run(args) -> int:
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "index.html").write_text(page(), encoding="utf-8")
    print(args.out / "index.html")
    return 0

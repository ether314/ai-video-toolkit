#!/usr/bin/env python3
"""TikTok trend themes: collect, keep a history, pick one to make.

  python trendscout.py collect                    read the public feeds (headlines and hashtags)
  python trendscout.py paste rows.txt             add rows you copied from TikTok's trend pages (- reads stdin)
  python trendscout.py import numbers.csv         add a CSV or JSON file
  python trendscout.py momentum                   what is rising in your own snapshots
  python trendscout.py themes                     themes worth making, best first
  python trendscout.py show <theme-id>            one theme, with its sources and a starting brief
  python trendscout.py add "Name" --hook "..."    add your own theme
  python trendscout.py ignore <theme-id>          stop showing a theme
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from trends import brief, sources
from trends.store import Store


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="trendscout.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("collect", help="read the public feeds")
    p = sub.add_parser("paste", help="add rows copied from a trends page")
    p.add_argument("file", help="text file, or - for stdin")
    p.add_argument("--region", default="")
    p.add_argument("--window", default="", help="e.g. 7d")
    p.add_argument("--url", default="", help="the page you copied from")
    p = sub.add_parser("import", help="add a CSV or JSON file")
    p.add_argument("file", type=Path)
    p.add_argument("--region", default="")
    p = sub.add_parser("momentum", help="rising hashtags and sounds")
    p.add_argument("--limit", type=int, default=25)
    p = sub.add_parser("themes", help="themes, best first")
    p.add_argument("--all", action="store_true", help="include ignored themes")
    sub.add_parser("show", help="one theme").add_argument("theme")
    sub.add_parser("ignore", help="hide a theme").add_argument("theme")
    p = sub.add_parser("add", help="add your own theme")
    p.add_argument("name")
    p.add_argument("--description", default="")
    p.add_argument("--hook", default="")
    p.add_argument("--seconds", type=int, default=0)
    p.add_argument("--hashtags", default="", help="space or comma separated")
    p.add_argument("--url", default="", help="where you saw it")
    return ap


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parser().parse_args(argv)
    store = Store()
    try:
        if args.cmd == "collect":
            signals, problems = sources.collect_feeds()
            store.add(signals, "feeds")
            headlines = sum(s.kind == "headline" for s in signals)
            print(f"{headlines} headline(s) and {len(signals) - headlines} hashtag mention(s) added.")
            for problem in problems:
                print(f"  note: {problem}")
            return 1 if problems and not signals else 0
        if args.cmd == "paste":
            text = sys.stdin.read() if args.file == "-" else Path(args.file).read_text(encoding="utf-8", errors="replace")
            signals = sources.parse_paste(text, region=args.region, window=args.window, source_url=args.url)
            if not signals:
                print("No hashtags found. Copy rows that contain #names.")
                return 1
            store.add(signals, "paste")
            print(f"{len(signals)} hashtag(s) added.")
        elif args.cmd == "import":
            signals = sources.parse_file(args.file.read_text(encoding="utf-8", errors="replace"),
                                         name=args.file.name, region=args.region)
            store.add(signals, "file")
            print(f"{len(signals)} signal(s) added.")
        elif args.cmd == "momentum":
            rows = store.momentum()[: args.limit]
            if not rows:
                print("No numbers yet. Use `paste` or `import` (feeds only give hashtag mentions).")
            for row in rows:
                span = f" ({row['window']})" if row["window"] else ""
                change = "new" if row["change"] is None else f"{row['change']:+.0%} {row['change_basis']}{span}"
                print(f"{row['last_seen']}  {row['kind']:7} {row['name'][:40]:40} {change:18} "
                      f"views={row['views'] or '-'} posts={row['posts'] or '-'} [{row['authorization']}]")
        elif args.cmd == "themes":
            for item in store.themes(include_ignored=args.all):
                print(f"{item['score']:5.2f}  {item['id']:45} {item['name']}")
        elif args.cmd == "show":
            item = store.theme(args.theme)
            print(f"{item['name']}  [{item['category']}]\n{item['description']}\nHook: {item['hook']}")
            print("Hashtags: " + " ".join("#" + h for h in item["hashtags"]))
            for source in item["sources"]:
                print(f"  {source['date']}  {source['url']}")
            print(f"\nVlog brief:\n{brief.vlog_brief(item)}\n\nClip prompt:\n{brief.clip_prompt(item)}")
        elif args.cmd == "ignore":
            store.set_status(args.theme, "ignored")
            print(f"{args.theme} will not be shown.")
        elif args.cmd == "add":
            item = store.save_theme({
                "name": args.name, "description": args.description, "hook": args.hook,
                "typical_seconds": args.seconds, "hashtags": args.hashtags.replace(",", " ").split(),
                "sources": [{"url": args.url, "date": ""}] if args.url else [],
            })
            print(f"Added {item['id']}.")
    except (sources.SourceError, KeyError, ValueError, OSError) as err:
        print(err.args[0] if isinstance(err, KeyError) else err, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

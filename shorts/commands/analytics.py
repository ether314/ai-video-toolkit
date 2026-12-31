"""python shorts.py analytics export.csv [...] [--kits outbox] [--json] [-o report.md]

Ranks the posts in the CSV exports you downloaded from YouTube Studio, TikTok Studio or Meta Business Suite by
retention and shares, and says which post kit each came from. shorts/analytics.py says which columns are read, how
posts are joined to kits and how they are ranked. Everything stays on this computer.

--kits        the folder of post kits (default ./outbox); videos recorded with `delivered add` are looked at too
--platform    the platform of every file, when the headers and links do not tell
--min-posts   posts needed for a percentile; --min-views: views a post needs to be judged
--json        print the whole report as JSON; -o writes what is printed to a file as well

Exit 0: ranked, and everything was read. 1: something was not read or nothing could be ranked (the report says
which). 2: no export could be read, or the request was wrong.
"""
from __future__ import annotations

import json
from pathlib import Path

from shorts import analytics


def register(sub):
    p = sub.add_parser("analytics", help="rank your posts from the analytics CSV files you downloaded")
    p.add_argument("exports", nargs="+", type=Path, help="CSV exports")
    p.add_argument("--kits", type=Path, help="the folder of post kits (default: ./outbox)")
    p.add_argument("--platform", choices=analytics.PLATFORMS, help="every file is from this platform")
    p.add_argument("--min-posts", type=int, default=analytics.MIN_POSTS)
    p.add_argument("--min-views", type=int, default=analytics.MIN_VIEWS)
    p.add_argument("--json", action="store_true", help="print the report as JSON")
    p.add_argument("-o", "--out", type=Path, help="also write the report to this file")
    p.set_defaults(run=run)


def run(args) -> int:
    if args.min_posts < 2 or args.min_views < 0:
        raise ValueError("--min-posts must be at least 2 and --min-views at least 0")
    if args.kits and not args.kits.is_dir():
        raise ValueError(f"no folder of kits at {args.kits}")
    if args.out and args.out.resolve() in [path.resolve() for path in args.exports]:
        raise ValueError("--out would write over one of the exports")
    report = analytics.analyze(args.exports, args.kits or Path("outbox"), args.platform, args.min_posts,
                               args.min_views)
    if not report["exports"]:
        for problem in report["problems"]:
            print(f"error: {problem}")
        return 2
    text = json.dumps(report, indent=1, ensure_ascii=False) + "\n" if args.json else analytics.to_markdown(report)
    print(text, end="")
    if args.out:
        try:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(text, encoding="utf-8")
        except OSError as error:
            raise ValueError(f"the report could not be written: {error}") from error
    ranked = any(group[key] for group in report["platforms"]
                 for key in ("ranked", "retention_only", "shares_only"))
    return 1 if report["problems"] or not ranked else 0

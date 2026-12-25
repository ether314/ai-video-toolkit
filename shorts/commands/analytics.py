"""python shorts.py analytics export.csv [...] [--kits outbox] [-o folder]

Reads the CSV exports you downloaded from TikTok Studio, YouTube Studio or Meta Business Suite, joins each video to
the post kit it came from, and ranks your videos by retention and shares against your own numbers. How it reads,
joins and ranks: shorts/analytics.py.

    --platform tiktok|shorts|reels   which platform every file is from, when the columns do not tell
    --column "Header=field"          what a column the program does not know holds (may be repeated)
    --link ID_OR_LINK=KIT_FOLDER     which kit a video came from, when the words do not tell (may be repeated)
    --min-views, --min-videos        how much is needed before a number is compared
    -o folder                        also write analytics-<date>.md and .json there

Exit 0: videos were ranked. 1: the files were read, but nothing could be ranked. 2: a file or the request is wrong.
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from shorts import analytics


def register(sub):
    p = sub.add_parser("analytics", help="rank your posted videos from the platforms' CSV exports")
    p.add_argument("exports", nargs="+", type=Path, help="CSV files; when two hold a video, the later one wins")
    p.add_argument("--kits", action="append", type=Path, metavar="FOLDER",
                   help="where the post kits are (may be repeated), default ./outbox")
    p.add_argument("--platform", choices=analytics.PLATFORMS)
    p.add_argument("--column", action="append", default=[], metavar="HEADER=FIELD",
                   help="fields: " + ", ".join(analytics.FIELDS))
    p.add_argument("--link", action="append", default=[], metavar="ID_OR_LINK=KIT")
    p.add_argument("--min-views", type=int, default=analytics.MIN_VIEWS)
    p.add_argument("--min-videos", type=int, default=analytics.MIN_VIDEOS)
    p.add_argument("-o", "--out", type=Path, help="folder to write the report into")
    p.set_defaults(run=run)


def _pairs(items: list[str], option: str) -> dict:
    pairs = {}
    for item in items:
        key, sign, value = item.rpartition("=")            # a link may hold "=" itself
        if not sign or not key.strip() or not value.strip():
            raise ValueError(f"{option} takes NAME=VALUE, not {item!r}")
        pairs[key.strip()] = value.strip()
    return pairs


def run(args) -> int:
    columns = _pairs(args.column, "--column")
    wrong = sorted(set(columns.values()) - set(analytics.FIELDS))
    if wrong:
        raise ValueError(f"--column: no field {', '.join(wrong)}; there are: {', '.join(analytics.FIELDS)}")
    links = _pairs(args.link, "--link")
    try:
        exports = [analytics.read_export(path, args.platform, columns) for path in args.exports]
        kits, notes = analytics.load_kits(args.kits or [Path("outbox")])
    except OSError as error:
        print(f"error: {error}")
        return 2
    videos = analytics.merge(exports)
    notes += analytics.join(videos, kits, links)
    analytics.rank(videos, args.min_views, args.min_videos)
    text = analytics.report(exports, videos, notes)
    print(text, end="")
    if args.out:
        try:
            args.out.mkdir(parents=True, exist_ok=True)
            stem = args.out / f"analytics-{date.today().isoformat()}"
            stem.with_suffix(".md").write_text(text, encoding="utf-8")
            data = analytics.to_dict(exports, videos, notes)
            stem.with_suffix(".json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        except OSError as error:
            print(f"error: the report could not be written ({error})")
            return 2
        print(f"written: {stem}.md")
    return 0 if any(v.score is not None for v in videos) else 1

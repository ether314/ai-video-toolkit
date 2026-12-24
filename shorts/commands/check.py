"""python shorts.py check video.mp4 [--platform tiktok] [--only audio] [--json]"""
from __future__ import annotations

import json
from pathlib import Path

from shorts import platforms
from shorts.media import Media
from shorts.report import run_checks


def register(sub):
    p = sub.add_parser("check", help="test finished videos against the quality library")
    p.add_argument("videos", nargs="+", type=Path)
    p.add_argument("--platform", choices=platforms.names(), default="default")
    p.add_argument("--only", nargs="+", help="check ids or categories")
    p.add_argument("--skip", nargs="+", help="check ids or categories")
    p.add_argument("--json", action="store_true", help="machine-readable report")
    p.set_defaults(run=run)


def run(args) -> int:
    reports = [run_checks(Media(video, args.platform), args.only, args.skip) for video in args.videos]
    if args.json:
        print(json.dumps([r.to_dict() for r in reports], indent=1))
    else:
        print("\n".join(r.to_markdown() for r in reports))
    return 1 if any(r.verdict == "fail" for r in reports) else 0

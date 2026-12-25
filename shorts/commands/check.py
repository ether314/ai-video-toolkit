"""python shorts.py check video.mp4 [--platform tiktok] [--only audio] [--json]

Exit 0: every video was checked and none failed. 1: a video failed, or nothing was checked on it.
2: a name given to --only or --skip does not exist, or a video could not be read (the others are still reported).
"""
from __future__ import annotations

import json
from pathlib import Path

from shorts import platforms
from shorts.checks import CATEGORIES, registry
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


def _reject_unknown(names: list[str]) -> None:
    ids = list(registry.all())
    unknown = [name for name in names if name not in ids and name not in CATEGORIES]
    if unknown:
        broken = "".join(f"; {module} did not load: {why}" for module, why in registry.broken.items())
        raise ValueError(f"no check or category called {', '.join(map(repr, unknown))}; "
                         f"categories: {', '.join(CATEGORIES)}; checks: {', '.join(ids)}{broken}")


def run(args) -> int:
    _reject_unknown((args.only or []) + (args.skip or []))
    reports, texts, unreadable = [], [], False
    for video in args.videos:
        try:
            media = Media(video, args.platform)
            media.probe                 # read it now: with no check selected nothing else would
            report = run_checks(media, args.only, args.skip)
        except (OSError, ValueError, KeyError) as error:    # one bad file must not lose the other reports
            unreadable = True
            why = str(error.args[0] if isinstance(error, KeyError) else error)
            reports.append({"path": str(video.resolve()), "platform": args.platform, "verdict": "unreadable",
                            "score": 0.0, "results": {}, "error": why})
            texts.append(f"# Quality report: UNREADABLE\n\n`{video}` for **{args.platform}**\n\n{why}\n")
        else:
            reports.append(report.to_dict())
            texts.append(report.to_markdown())
    print(json.dumps(reports, indent=1) if args.json else "\n".join(texts))
    if unreadable:
        return 2
    return 1 if any(r["verdict"] in ("fail", "unchecked") for r in reports) else 0

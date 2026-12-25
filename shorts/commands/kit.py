"""python shorts.py kit video.mp4 [-o outbox] [--title "..."] [--caption "..."] [--hashtags a b] [--ai-generated]

Writes a post kit folder (shorts/postkit.py lists what is in it). Words not given here come from video.meta.json.
Exit 0: the kit is ready. 1: the kit was written, but its quality checks did not pass. 2: no kit was written.
"""
from __future__ import annotations

from datetime import date
from pathlib import Path

from shorts import platforms, postkit


def register(sub):
    p = sub.add_parser("kit", help="write a ready-to-post folder for a finished video")
    p.add_argument("video", type=Path)
    p.add_argument("-o", "--out", type=Path, default=Path("outbox"), help="folder the kit is made in")
    p.add_argument("--platform", choices=platforms.names(), default="default", help="for the quality report")
    p.add_argument("--title")
    p.add_argument("--caption")
    p.add_argument("--hashtags", nargs="+")
    p.add_argument("--say", help="what to say: the voice-over or talking points")
    p.add_argument("--format", help="format name used in the folder name")
    p.add_argument("--credit", action="append", dest="credits", help="may be repeated")
    ai = p.add_mutually_exclusive_group()
    ai.add_argument("--ai-generated", action="store_true", default=None, help="it has AI-made content")
    ai.add_argument("--not-ai", action="store_false", dest="ai_generated", help="it has none")
    p.add_argument("--date", type=date.fromisoformat, help="YYYY-MM-DD, default today")
    p.add_argument("--thumb-at", type=float, help="second to take the thumbnail from")
    p.set_defaults(run=run)


def run(args) -> int:
    given = {key: getattr(args, key) for key in
             ("title", "caption", "hashtags", "say", "format", "credits", "ai_generated")}
    try:
        kit = postkit.build(args.video, args.out, platform=args.platform, given=given, day=args.date,
                            thumb_at=args.thumb_at)
    except (OSError, RuntimeError) as error:
        print(f"error: {error}")
        return 2
    print(f"{'ready' if kit.ready else 'NOT READY'}: quality {kit.report.verdict} {kit.report.score:g}/100")
    for note in kit.notes:
        print(f"- {note}")
    print(kit.folder)
    return 0 if kit.ready else 1

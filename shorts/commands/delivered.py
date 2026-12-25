"""python shorts.py delivered add video.mp4 [...]     remember videos you have posted
python shorts.py delivered list                     what is remembered
python shorts.py delivered forget video.mp4|sha     take one out again

The `originality.reuse` check compares new videos with these (shorts/originality.py says where the history is kept
and what it holds; SHORTS_HISTORY moves it). Record a video once it is posted: nothing records it by itself.

Exit 0: done. 2: a video could not be recorded (the others still are), nothing matched, or the history cannot be read.
"""
from __future__ import annotations

from datetime import date
from pathlib import Path

from shorts import originality


def register(sub):
    p = sub.add_parser("delivered", help="remember posted videos, so re-uploads and reused footage are caught")
    actions = p.add_subparsers(dest="action", required=True)
    add = actions.add_parser("add", help="remember posted videos")
    add.add_argument("videos", nargs="+", type=Path)
    add.add_argument("--date", type=date.fromisoformat, help="when it was posted, YYYY-MM-DD, default today")
    actions.add_parser("list", help="what is remembered")
    forget = actions.add_parser("forget", help="take a video out of the history")
    forget.add_argument("what", help="the path it was recorded from, or the start of its SHA-256 (8 or more)")
    p.set_defaults(run=run)


def _line(post) -> str:
    return f"{post.date}  {post.sha256[:12]}  {post.paths[0]}"


def run(args) -> int:
    if args.action == "list":
        posts = originality.load()
        for post in posts:
            print(_line(post))
        print(f"{len(posts)} delivered video(s) in {originality.history_path()}")
        return 0
    if args.action == "forget":
        gone = originality.forget(args.what)
        for post in gone:
            print(f"forgotten: {_line(post)}")
        if not gone:
            print(f"error: nothing in {originality.history_path()} matches {args.what!r}")
        return 0 if gone else 2
    code = 0
    for video in args.videos:
        try:
            post, new = originality.record(video, day=args.date)
        except (OSError, RuntimeError, ValueError) as error:
            print(f"error: {video}: {error}")
            code = 2
            continue
        print(f"{'recorded' if new else 'already recorded'}: {_line(post)}")
    return code

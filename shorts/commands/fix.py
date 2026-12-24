"""python shorts.py fix video.mp4 -o better.mp4 [--platform tiktok]"""
from __future__ import annotations

import tempfile
from pathlib import Path

from shorts import platforms
from shorts.fixes import improve, keep


def register(sub):
    p = sub.add_parser("fix", help="repair what the checks find, keeping only the repairs that help")
    p.add_argument("video", type=Path)
    p.add_argument("-o", "--out", type=Path, help="default: <name>.fixed.mp4")
    p.add_argument("--platform", choices=platforms.names(), default="default")
    p.set_defaults(run=run)


def run(args) -> int:
    out = args.out or args.video.with_name(args.video.stem + ".fixed.mp4")
    if out.resolve() == args.video.resolve():
        raise SystemExit("--out must not be the input file")
    with tempfile.TemporaryDirectory() as work:
        outcome = improve(args.video, Path(work), platform=args.platform)
        keep(outcome, out)
    print(f"score {outcome.before.score:g} -> {outcome.after.score:g} ({outcome.after.verdict})")
    print(f"applied: {', '.join(outcome.applied) or 'nothing'}")
    for ident, why in outcome.rejected:
        print(f"not used: {ident}: {why}")
    print(out)
    return 1 if outcome.after.verdict == "fail" else 0

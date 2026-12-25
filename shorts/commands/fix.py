"""python shorts.py fix video.mp4 [-o better.mp4] [--platform tiktok]

Writes the best version of the video and, beside it, its <name>.meta.json: everything in the input's meta (title, plan,
AI flag, credits ...) and the repairs added to "fixes_applied", so that `check` and `kit` know about the copy what
they knew about the input. As in `make`, "timeline" is the plan before any fix changed the file. A link's meta is the
one beside the file it leads to; "ai_generated": true beside the link itself is carried too.

Details left over from an earlier video of the output's name are replaced, but not those another media file of that
name goes by (b.meta.json of b.mov, asked to write b.mp4): that --out is refused. An output whose <name>.meta.json is
the very file read for the input (clip.mov from clip.mp4) shares it, and it is left as it is.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from shorts import platforms
from shorts.assets import kind_of
from shorts.fixes import Outcome, improve, keep
from shorts.media import Media


def register(sub):
    p = sub.add_parser("fix", help="repair what the checks find, keeping only the repairs that help")
    p.add_argument("video", type=Path)
    p.add_argument("-o", "--out", type=Path, help="default: <name>.fixed.mp4")
    p.add_argument("--platform", choices=platforms.names(), default="default")
    p.set_defaults(run=run)


def _same(one: Path, other: Path) -> bool:
    """Whether two names lead to one file, however they are spelled (links, letter case)."""
    return one.exists() and other.exists() and os.path.samefile(one, other)


def _shares_details(out: Path, video: Path) -> bool:
    """Whether <out>.meta.json is the file Media read for the input: the one beside the file a link leads to."""
    mine, theirs = out.with_suffix(".meta.json"), video.resolve().with_suffix(".meta.json")
    return mine.parent.resolve() / mine.name == theirs or _same(mine, theirs)


def _goes_by(out: Path) -> Path | None:
    """Another media file in the output's folder that <out>.meta.json, if there is one, describes."""
    mine = out.with_suffix(".meta.json")
    if not mine.is_file():
        return None
    return next((other for other in sorted(out.parent.iterdir())
                 if kind_of(other) and not other.is_dir() and other.name != out.name and not _same(other, out)
                 and _same(other.with_suffix(".meta.json"), mine)), None)


def _marked_ai(video: Path) -> bool:
    """Whether the details beside the name given say AI-made: Media does not read them when that name is a link."""
    own = video.with_suffix(".meta.json")
    if not own.is_file():
        return False
    meta = json.loads(own.read_text(encoding="utf-8"))
    return isinstance(meta, dict) and meta.get("ai_generated") is True


def _carried(meta: dict, video: Path, out: Path, applied: list) -> dict:
    """The input's meta as it holds for the output."""
    earlier = meta.get("fixes_applied")
    carried = {**meta, "fixes_applied": [*(earlier if isinstance(earlier, list) else []), *applied]}
    plan, folder = meta.get("timeline"), video.resolve().parent
    if plan and isinstance(plan, str) and out.parent.resolve() != folder:      # a plan file: still found from there
        carried["timeline"] = str(folder / plan)
    return carried


def _write(outcome: Outcome, meta: dict | None, out: Path) -> None:
    """The video and its meta, both ready before anything old is replaced. None: the meta there is left alone."""
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".fix-", dir=out.parent) as folder:
        video, details = keep(outcome, Path(folder) / "video"), Path(folder) / "meta"
        if meta is not None:
            details.write_text(json.dumps(meta, indent=1), encoding="utf-8")
            out.with_suffix(".meta.json").unlink(missing_ok=True)      # never to describe the new video
        os.replace(video, out)
        if meta is not None:
            os.replace(details, out.with_suffix(".meta.json"))


def run(args) -> int:
    out = args.out or args.video.with_name(args.video.stem + ".fixed.mp4")
    if out.resolve() == args.video.resolve() or _same(out, args.video):
        raise SystemExit("--out must not be the input file")
    if out.is_dir():
        raise SystemExit("--out must be a file name, not a folder")
    meta = Media(args.video, args.platform).meta
    if not isinstance(meta, dict):
        raise ValueError("the video's meta.json must hold a JSON object")
    shared = _shares_details(out, args.video)
    if _marked_ai(args.video) and meta.get("ai_generated") is not True:
        if shared:
            raise SystemExit("--out would use details that do not say the video is AI-made; choose another --out")
        meta = {**meta, "ai_generated": True}
    other = None if shared else _goes_by(out)
    if other:
        raise SystemExit(f"--out would overwrite the details of {other.name}; choose another --out")
    with tempfile.TemporaryDirectory() as work:
        outcome = improve(args.video, Path(work), platform=args.platform, meta=meta)
        _write(outcome, None if shared else _carried(meta, args.video, out, outcome.applied), out)
    print(f"score {outcome.before.score:g} -> {outcome.after.score:g} ({outcome.after.verdict})")
    print(f"applied: {', '.join(outcome.applied) or 'nothing'}")
    for ident, why in outcome.rejected:
        print(f"not used: {ident}: {why}")
    print(out)
    return 1 if outcome.after.verdict == "fail" else 0

#!/usr/bin/env python3
"""The asset library: find any video you generated and use it again.

  python assets.py index                      # keep everything in runs/ and inbox/ (safe to repeat)
  python assets.py add old_videos/            # keep other videos too
  python assets.py list sunset                # search titles, prompts, scripts, themes, tags and notes
  python assets.py show 3f9a12cd
  python assets.py reuse 3f9a12cd             # new run: same script, prompt, face and voice
  python assets.py reuse 3f9a12cd --footage   # new run that starts from the video itself (no render to pay)
  python assets.py tag 3f9a12cd "hook, best"
  python assets.py export 3f9a12cd somewhere/

New videos are added by themselves as `vlog.py` and the studio make them. `add` and `index` are for older ones.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from assetlib import library
from videotests import measure
from vlogkit import config


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="assets.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("index", help="keep everything in runs/ and inbox/")
    p = sub.add_parser("add", help="keep other videos")
    p.add_argument("paths", nargs="+", type=Path, help="video files, or folders of them")
    p = sub.add_parser("list", help="search the library")
    p.add_argument("words", nargs="*")
    p.add_argument("--role", default="", choices=["", "render", "probe", "retouched", "final", "imported", "face", "voice"])
    p.add_argument("--verdict", default="", choices=["", "pass", "warn", "fail"], help="fail: broken")
    p.add_argument("--format", default="", choices=["", "pass", "warn", "fail"], help="fail: wrong format for TikTok")
    p = sub.add_parser("show", help="one asset in full")
    p.add_argument("id")
    p = sub.add_parser("reuse", help="start a new run from an asset")
    p.add_argument("id")
    p.add_argument("--footage", action="store_true", help="carry the video over too")
    p = sub.add_parser("tag", help="set an asset's tags")
    p.add_argument("id")
    p.add_argument("tags")
    p = sub.add_parser("export", help="copy an asset out")
    p.add_argument("id")
    p.add_argument("dest", help="a file name, or a folder (end it with / to make a new one)")
    return ap


def line(asset: dict) -> str:
    size = f"{asset['width']}x{asset['height']} {asset['duration']:.0f}s" if asset["width"] else asset["kind"]
    condition = {"fail": "BROKEN", "warn": "check", "pass": "ok"}.get(asset["verdict"], "-")
    shape = "wrong format" if asset["format_verdict"] == "fail" else ""
    return (f"{asset['sha256'][:8]}  {asset['made'][:16].replace('T', ' ')}  {asset['role']:9} {size:16}"
            f" {condition:6} {shape:12} {asset['title'] or asset['name']}")


def next_step(folder: Path, footage: bool) -> str:
    """What to run now, which depends on the kind of video and on what the new run could be given."""
    clip = json.loads((folder / "run.json").read_text(encoding="utf-8")).get("kind") == "clip"
    voiced = (folder / "voice.mp3").is_file()
    if footage and clip:
        return f'A clip needs no finishing. To check it: `python vtest.py check "{folder / "clip.mp4"}"`.'
    if footage:
        return "Next: " + ("" if voiced else "`python vlog.py voice`, then ") + "`python vlog.py finish`."
    if clip or voiced and (folder / "video_prompt.txt").is_file():
        return "Next: `python vlog.py video` (paid)."
    return ("Next: " + ("" if voiced else "`python vlog.py voice`, then ")
            + "`python vlog.py direct`, then `python vlog.py video` (paid).")


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parser().parse_args(argv)
    try:
        config.load_env()                   # so that ASSETS_DIR in .env means here what it means to vlog.py
        if args.cmd == "index":
            print(f"{library.index()} new file(s). {library.count()} kept in {library.root()}.")
        elif args.cmd == "add":
            added = 0
            for path in args.paths:
                files = sorted(p for p in path.rglob("*") if p.suffix.lower() in library.VIDEO
                               and not p.name.startswith(".")) if path.is_dir() else [path]
                for video in files:
                    try:
                        library.add(video, "imported", title=video.stem)
                        added += 1
                    except (ValueError, OSError, measure.MeasureError) as err:
                        print(f"  skipped {video}: {err}", file=sys.stderr)
            print(f"{added} file(s) in the library.")
        elif args.cmd == "list":
            found = library.search(" ".join(args.words), role=args.role, verdict=args.verdict,
                                   format_verdict=args.format)
            for asset in found:
                print(line(asset))
            if not found:
                print("Nothing found. `python assets.py index` adds what is already in runs/ and inbox/.")
        elif args.cmd == "show":
            asset = library.get(args.id)
            print(line(asset))
            print(f"file:    {library.file_of(asset)}")
            for key in ("run_id", "theme", "tags", "note", "script", "prompt"):
                if asset[key]:
                    print(f"{key + ':':8} {asset[key]}")
            if asset["problems"]:
                print("checks:  " + "; ".join(asset["problems"]))
            if asset["format_problems"]:
                print("format:  " + "; ".join(asset["format_problems"]))
            for use in asset["uses"]:
                print(f"used:    {use['at'][:16].replace('T', ' ')}  {use['how']} -> {use['run_id']}")
        elif args.cmd == "reuse":
            folder = library.reuse(args.id, footage=args.footage)
            print(f"New run: {folder}")
            print(next_step(folder, args.footage))
        elif args.cmd == "tag":
            print("Tags: " + library.update(args.id, tags=args.tags)["tags"])
        elif args.cmd == "export":
            print(f"Copied to {library.export(args.id, args.dest)}")
    except (KeyError, ValueError, OSError, measure.MeasureError) as err:
        print(err.args[0] if isinstance(err, KeyError) else err, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

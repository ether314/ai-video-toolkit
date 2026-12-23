#!/usr/bin/env python3
"""Beat-synced TikTok edits: a song plus a folder of clips in, a 1080x1920 video out.

  python edit.py make --music song.mp3 --footage library/cars --style phonk --title "NIGHT DRIVE"
  python edit.py make ... --draft --variants 3      three quick, different takes to choose from
  python edit.py reroll edits/NAME/plan.json 3 7    new footage for shots 3 and 7 (numbers are on sheet.jpg)
  python edit.py render edits/NAME/plan.json        draw it again after editing plan.json by hand
  python edit.py fetch "red sports car night"       stock clips from Pexels or Pixabay into library/
  python edit.py background grid                    make your own footage in Blender (grid or tunnel)
  python edit.py beats song.mp3                     tempo and where the drop is
  python edit.py audio song.mp3 --fx slowed-reverb  just the sound, with effects
  python edit.py styles                             what each style does
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from pathlib import Path

from vlogkit.config import ROOT, load_env
from vlogkit.http import ApiError

LIBRARY = ROOT / "library"
EDITS = ROOT / "edits"


def build_parser() -> argparse.ArgumentParser:
    from editkit.styles import STYLES

    ap = argparse.ArgumentParser(prog="edit.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_render(p):
        p.add_argument("--draft", action="store_true", help="quick 540x960 preview")
        p.add_argument("--silent", action="store_true", help="no music in the file: add the sound inside TikTok")
        p.add_argument("--smooth", action="store_true", help="motion-interpolated slow motion (slower to render)")
        p.add_argument("--font", help="font file for flat and 3D titles")

    make = sub.add_parser("make", help="cut a new edit")
    make.add_argument("--music", required=True, type=Path, help="the song (any audio or video file)")
    make.add_argument("--footage", nargs="+", type=Path, default=[LIBRARY], help="folders or files (default: library/)")
    make.add_argument("--style", choices=list(STYLES), default="phonk")
    make.add_argument("--seconds", type=float, default=15.0, help="rounded to whole bars so it loops")
    make.add_argument("--title", default="", help="hook text shown until the drop")
    make.add_argument("--drop-title", default="", help="text that hits on the drop")
    make.add_argument("--title-look", choices=["flat", "3d"], default="flat", help="3d renders in Blender")
    make.add_argument("--color", default="#ff2d95", help="title glow colour")
    make.add_argument("--behind", action="store_true",
                      help="tuck titles behind the car or person (downloads a 44 MB model the first time)")
    make.add_argument("--fx", default="", help="song effects, comma separated: slowed-reverb, sped-up, bass-boost")
    make.add_argument("--start", type=float, help="start at this second of the song instead of around the drop")
    make.add_argument("--seed", type=int, help="same seed, same edit")
    make.add_argument("--variants", type=int, default=1, help="make this many different takes")
    make.add_argument("--name", help="folder name under edits/")
    add_render(make)

    rnd = sub.add_parser("render", help="draw a saved plan")
    rnd.add_argument("plan", type=Path)
    add_render(rnd)

    roll = sub.add_parser("reroll", help="pick new footage for some shots and draw again")
    roll.add_argument("plan", type=Path)
    roll.add_argument("shots", type=int, nargs="+")
    add_render(roll)

    fetch = sub.add_parser("fetch", help="download stock clips (needs a free Pexels or Pixabay key in .env)")
    fetch.add_argument("query")
    fetch.add_argument("--count", type=int, default=8)
    fetch.add_argument("--provider", choices=["pexels", "pixabay"])
    fetch.add_argument("--into", type=Path, help="folder (default: library/<query>)")

    back = sub.add_parser("background", help="render a looping background in Blender")
    back.add_argument("kind", choices=["grid", "tunnel"])
    back.add_argument("--seconds", type=float, default=4.0)
    back.add_argument("--color", default="#ff2d95")
    back.add_argument("--out", type=Path)

    beats = sub.add_parser("beats", help="analyse a song")
    beats.add_argument("song", type=Path)

    sound = sub.add_parser("audio", help="apply effects to a song")
    sound.add_argument("song", type=Path)
    sound.add_argument("--fx", required=True, help="comma separated")
    sound.add_argument("-o", "--out", type=Path)

    sub.add_parser("styles", help="list the styles")
    return ap


def names(text: str) -> list[str]:
    return [part.strip() for part in text.split(",") if part.strip()]


def stamp(seconds: float) -> str:
    return f"{int(seconds // 60)}:{seconds % 60:04.1f}"


def finish(plan: dict, folder: Path, args) -> Path:
    from editkit.render import render

    out = render(plan, folder, draft=args.draft, silent=args.silent, smooth=args.smooth, font=args.font)
    print(f"\nVideo:  {out}\nShots:  {folder / 'sheet.jpg'}\nPlan:   {folder / 'plan.json'}")
    if args.silent:
        print(f"In TikTok, add the sound and drag its start to {stamp(plan['music']['start'])}"
              + (f" (the version with: {', '.join(plan['music']['fx'])})" if plan["music"].get("fx") else "") + ".")
    return out


def save(plan: dict, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")


def plain_title(text: str) -> str:
    from editkit.assets import EMOJI

    plain = EMOJI.sub("", text).strip()
    if plain != text.strip():
        print("note: emoji are left out of titles")
    return plain


def cmd_make(args) -> None:
    from editkit import assets, audio, beats, footage, plan as planner

    args.color = assets.parse_color(args.color)     # said now, not after minutes of analysis
    args.title, args.drop_title = plain_title(args.title), plain_title(args.drop_title)
    fx = names(args.fx)
    print(f"Listening to {args.music.name} ...")
    track = beats.analyze(audio.apply_fx(audio.load(args.music), fx))
    print(f"  {track.bpm:.0f} BPM, drop at {stamp(track.times[track.drop])}")
    print("Looking through the footage ...")
    shots = footage.scan(args.footage)
    print(f"  {len(shots)} shots from {len({s.path for s in shots})} files")
    seed = random.randrange(10000) if args.seed is None else args.seed
    name = args.name or f"{args.style}-{time.strftime('%m%d-%H%M%S')}"
    for take in range(max(args.variants, 1)):
        plan = planner.build(beats=track, shots=shots, style_name=args.style, seconds=args.seconds,
                             seed=seed + take, start=args.start, title=args.title, drop_title=args.drop_title,
                             title_look=args.title_look, color=args.color, behind=args.behind)
        plan["music"].update(path=str(args.music.resolve()), fx=fx)
        plan["footage"] = [os.path.abspath(os.path.expanduser(p)) for p in args.footage]    # as scan() names them
        folder = EDITS / (name if args.variants <= 1 else f"{name}-{take + 1}")
        save(plan, folder)
        length = plan["frames"] / plan["fps"]
        print(f"\n{args.style}, seed {plan['seed']}: {len(plan['segments'])} shots, {length:.1f}s")
        if length < max(8, round(args.seconds * track.bpm / 240) * 4) * 60 / track.bpm - 0.5:
            print("note: shorter than --seconds, because the song has no more room from where this starts")
        shown = {t["text"] for t in plan["titles"]}
        if args.title and args.title not in shown:
            print("note: the drop is right at the start, so --title was left out")
        if args.drop_title and args.drop_title not in shown:
            print("note: the drop is not inside this edit, so --drop-title was left out")
        finish(plan, folder, args)


def cmd_reroll(args) -> None:
    from editkit import footage, plan as planner

    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    planner.reroll(plan, footage.scan([Path(p) for p in plan["footage"]]), args.shots, random.randrange(10 ** 6))
    save(plan, args.plan.parent)
    finish(plan, args.plan.parent, args)


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")     # a file name the console cannot show must not stop a render
    args = build_parser().parse_args(argv)
    load_env()
    try:
        if args.cmd == "make":
            cmd_make(args)
        elif args.cmd == "render":
            finish(json.loads(args.plan.read_text(encoding="utf-8")), args.plan.parent.resolve(), args)
        elif args.cmd == "reroll":
            cmd_reroll(args)
        elif args.cmd == "fetch":
            from editkit import stock

            slug = re.sub(r"[^a-z0-9]+", "-", args.query.lower()).strip("-") or "stock"
            got = stock.fetch(args.query, count=args.count, provider=args.provider, into=args.into or LIBRARY / slug)
            print(f"{len(got)} clip(s) ready. Sources and authors are listed in credits.json beside them.")
        elif args.cmd == "background":
            from editkit import assets

            out = args.out or LIBRARY / "backgrounds" / f"{args.kind}-{args.color.lstrip('#')}.mp4"
            print(assets.background(args.kind, out, seconds=args.seconds, color=args.color))
        elif args.cmd == "beats":
            from editkit import audio, beats

            track = beats.analyze(audio.load(args.song))
            print(f"{track.bpm:.1f} BPM, {len(track.times)} beats, {track.duration:.1f}s long")
            print(f"Drop at {stamp(track.times[track.drop])}")
        elif args.cmd == "audio":
            from editkit import audio

            out = args.out or args.song.with_name(f"{args.song.stem}-{'-'.join(names(args.fx))}.wav")
            print(audio.save_wav(audio.master(audio.apply_fx(audio.load(args.song), names(args.fx))), out))
        elif args.cmd == "styles":
            from editkit.styles import STYLES

            for name, style in STYLES.items():
                print(f"{name:10} {style.about}")
    except ImportError as err:
        print(f"\nSetup problem: {err}. Run: pip install -r requirements-edit.txt", file=sys.stderr)
        return 1
    except (ApiError, FileNotFoundError, ValueError, RuntimeError) as err:
        print(f"\n{err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

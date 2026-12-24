#!/usr/bin/env python3
"""Beat-synced TikTok edits: a song plus a folder of clips in, a 1080x1920 video out.

  python edit.py make --music song.mp3 --footage library/cars --style phonk --title "NIGHT DRIVE"
  python edit.py make ... --draft --variants 3      three quick, different takes to choose from
  python edit.py reroll edits/NAME/plan.json 3 7    new footage for shots 3 and 7 (numbers are on sheet.jpg)
  python edit.py reroll edits/NAME/plan.json 3 --never    and never use what shot 3 showed again
  python edit.py render edits/NAME/plan.json        draw it again after editing plan.json by hand
  python edit.py check edits/NAME/plan.json         test that every shot matches the theme
  python edit.py fetch "red sports car night"       stock clips from Pexels or Pixabay into library/
  python edit.py background grid                    make footage in Blender (grid, tunnel or baubles)
  python edit.py beats song.mp3                     tempo and where the drop is
  python edit.py song phonk                         compose an original track into music/
  python edit.py make --music phonk                 the same, and cut an edit to it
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
MUSIC = ROOT / "music"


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
    make.add_argument("--music", required=True, type=Path,
                      help="a song (any audio or video file), or phonk, trap, synthwave, cinematic or christmas to compose one")
    make.add_argument("--footage", nargs="+", type=Path, default=[LIBRARY], help="folders or files (default: library/)")
    make.add_argument("--style", choices=list(STYLES), default="phonk")
    make.add_argument("--seconds", type=float, default=15.0, help="rounded to whole bars so it loops")
    make.add_argument("--title", default="", help="hook text shown until the drop")
    make.add_argument("--theme", help="what every shot has to show, such as 'night drive' (default: the title; "
                                      "'none' to skip the check)")
    make.add_argument("--drop-title", default="", help="text that hits on the drop")
    make.add_argument("--title-look", choices=["flat", "3d"], default="flat", help="3d renders in Blender")
    make.add_argument("--color", default="#ff2d95", help="title glow color")
    make.add_argument("--fx", default="", help="song effects, comma separated: slowed-reverb, sped-up, bass-boost")
    make.add_argument("--start", type=float, help="start at this second of the song instead of around the drop")
    make.add_argument("--drop", type=float, help="second of your song where the drop hits, if the guess is wrong")
    make.add_argument("--hook", type=Path, help="the clip or photo to open on")
    make.add_argument("--repeats", action="store_true",
                      help="let one video appear more than once (never does by default), say for one long recording")
    make.add_argument("--loop", action="store_true",
                      help="end on the lead-in to the first shot, so it loops unseen (needs --repeats)")
    make.add_argument("--fresh", action="store_true", help="prefer footage your earlier edits have not used")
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
    roll.add_argument("--never", action="store_true", help="never use what these shots show now, here or later")
    add_render(roll)

    chk = sub.add_parser("check", help="test that every shot of a saved plan matches its theme")
    chk.add_argument("plan", type=Path)
    chk.add_argument("--theme", help="check against this instead of the plan's own theme")

    fetch = sub.add_parser("fetch", help="download stock clips (needs a free Pexels or Pixabay key in .env)")
    fetch.add_argument("query")
    fetch.add_argument("--count", type=int, default=8)
    fetch.add_argument("--provider", choices=["pexels", "pixabay"])
    fetch.add_argument("--into", type=Path, help="folder (default: library/<query>)")

    back = sub.add_parser("background", help="render a looping background in Blender")
    back.add_argument("kind", choices=["grid", "tunnel", "baubles"],
                      help="baubles is a Christmas scene (it ignores --color)")
    back.add_argument("--seconds", type=float, default=4.0)
    back.add_argument("--color", default="#ff2d95")
    back.add_argument("--out", type=Path)

    beats = sub.add_parser("beats", help="analyze a song")
    beats.add_argument("song", type=Path)

    song = sub.add_parser("song", help="compose an original track, so there is no one else's music in the video")
    song.add_argument("kind", help="phonk, trap, synthwave, cinematic or christmas")
    song.add_argument("--seconds", type=float, default=30.0)
    song.add_argument("--bpm", type=float, help="tempo, if not the usual one for the kind")
    song.add_argument("--seed", type=int, help="same seed, same track")
    song.add_argument("-o", "--out", type=Path, help="default: music/<kind>-<seed>.wav")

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


def beats_file(song: Path) -> Path:
    return song.with_suffix(".beats.json")


def write_song(kind: str, out: Path | None = None, *, seed: int, seconds: float = 30.0, bpm: float | None = None) -> Path:
    """Compose a track, and note beside it exactly where its beats and drop are."""
    from editkit import audio, synth

    if kind not in synth.STYLES:
        raise ValueError(f"unknown kind of song {kind!r}: choose from {', '.join(synth.STYLES)}")
    y, grid = synth.compose(kind, bpm=bpm, seconds=seconds, seed=seed)
    out = Path(out or MUSIC / f"{kind}-{seed}.wav").with_suffix(".wav")       # it is WAV whatever it is called
    audio.save_wav(audio.master(y), out)
    beats_file(out).write_text(json.dumps(grid.to_dict()) + "\n", encoding="utf-8")
    return out


def known_beats(song: Path, fx: list[str]):
    """The beats noted beside a composed song, moved to match the speed effects. None for any other song."""
    from editkit import audio, beats

    try:
        grid = beats.Beats.from_dict(json.loads(beats_file(song).read_text(encoding="utf-8")))
    except (FileNotFoundError, ValueError, KeyError, TypeError):
        return None
    plain = audio.load(song)
    if abs(plain.shape[1] / audio.SR - grid.duration) > 0.05:      # the note is about some other recording
        return None
    speed = audio.speed_of(fx)
    grid.bpm *= speed
    grid.times = [t / speed for t in grid.times]
    grid.duration = (audio.apply_fx(plain, fx) if fx else plain).shape[1] / audio.SR
    return grid


def moments(plan: dict, numbers: list[int] | None = None) -> list[tuple[str, float, float]]:
    """(file, from, to) of the footage each shot shows: all shots, or the numbered ones."""
    from editkit.plan import source_times

    return [(s["clip"], s["in"], round(s["in"] + source_times(s["frames"], plan["fps"], s["speed"])[1], 3))
            for number, s in enumerate(plan["segments"], 1) if numbers is None or number in numbers]


def by_file(found) -> dict:
    out: dict[str, list] = {}
    for clip, begin, end in found:
        out.setdefault(clip, []).append((begin, end))
    return out


def rejected() -> list:
    """Moments turned down with `reroll --never`, kept in edits/rejected.json."""
    try:
        return [tuple(entry) for entry in json.loads((EDITS / "rejected.json").read_text(encoding="utf-8"))]
    except FileNotFoundError:
        return []


def used_before() -> list:
    """What the saved edits show. Deleting an edit's folder forgets it."""
    found = []
    for path in EDITS.glob("*/plan.json"):
        try:
            found += moments(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError, KeyError, TypeError):
            continue                                    # a half-edited plan is no reason to stop
    return found


def on_theme(judge, shots: list) -> list:
    """The footage that fits the theme, saying what was left out and why."""
    files = len({s.path for s in shots})
    kept, left_out = judge.review(shots)
    print(f"  theme '{judge.theme}': {len({s.path for s in kept})} of {files} files fit")
    for name, why in sorted(left_out.items()):
        print(f"    left out {name}: {why}")
    if not kept:
        raise ValueError(f"no footage matches the theme '{judge.theme}'. Add footage that does, name the theme "
                         "differently with --theme, or pass --theme none to skip the check.")
    return kept


def hold_to_theme(judge, plan: dict, shots: list, avoid: dict, hook: str | None = None) -> None:
    """Looks at what every shot really shows and swaps any that stray, until all of them fit."""
    from editkit import plan as planner

    for attempt in range(5):
        bad = judge.check(plan)
        if not bad:
            print(f"  theme check: all {len(plan['segments'])} shots show '{judge.theme}'")
            return
        if attempt == 4:
            break
        numbers = [number for number, _, _ in bad]
        for clip, spans in by_file(moments(plan, numbers)).items():       # not these again
            avoid = {**avoid, clip: [*avoid.get(clip, []), *spans]}
        if 1 in numbers and hook:                                       # the opening stays on the chosen clip
            planner.reroll(plan, [s for s in shots if s.path == hook], [1], plan["seed"] + attempt, avoid=avoid)
            numbers = [n for n in numbers if n != 1]
        if numbers:
            planner.reroll(plan, shots, numbers, plan["seed"] + 100 + attempt, avoid=avoid)
    raise ValueError(f"could not fill every shot with '{judge.theme}': " + ", ".join(
        f"shot {number} ({name}: {why})" for number, name, why in bad) + ". Add more footage that matches.")


def theme_of(text: str | None) -> str | None:
    text = (text or "").strip()
    return None if not text or text.lower() == "none" else text


def cmd_make(args) -> None:
    from editkit import assets, audio, beats, footage, plan as planner

    args.color = assets.parse_color(args.color)     # said now, not after minutes of analysis
    args.title, args.drop_title = plain_title(args.title), plain_title(args.drop_title)
    fx = names(args.fx)
    seed = random.randrange(10000) if args.seed is None else args.seed
    kind = str(args.music)
    if not args.music.exists() and not args.music.suffix:              # `--music phonk`: compose one
        print(f"Composing a {kind} track ...")
        args.music = write_song(kind, seed=seed, seconds=max(30.0, 2 * args.seconds))
        print(f"  {args.music}")
    print(f"Listening to {args.music.name} ...")
    composed = known_beats(args.music, fx)
    track = composed or beats.analyze(audio.apply_fx(audio.load(args.music), fx))
    if args.drop is not None:                       # given in the song's own time, before any speed effect
        at = args.drop / audio.speed_of(fx)
        if not 0 <= at < track.duration:
            raise ValueError(f"--drop {args.drop:g} is outside the song")
        track.drop = min(range(len(track.times)), key=lambda i: abs(track.times[i] - at))
    print(f"  {track.bpm:.0f} BPM, drop at {stamp(track.times[track.drop])}"
          + ("" if args.drop is not None else " (if that is wrong, pass --drop SECONDS)"))
    print("Looking through the footage ...")
    hook = os.path.abspath(os.path.expanduser(args.hook)) if args.hook else None
    if hook and not os.path.isfile(hook):
        raise FileNotFoundError(f"no such file: {args.hook}")
    sources = [*args.footage, Path(hook)] if hook else args.footage      # the opening clip may live elsewhere
    shots = footage.scan(sources)
    print(f"  {len(shots)} shots from {len({s.path for s in shots})} files")
    theme = theme_of(args.title if args.theme is None else args.theme)
    judge = None
    if theme:
        from editkit.theme import Judge

        judge = Judge(theme)
        shots = on_theme(judge, shots)
        if hook and not any(s.path == hook for s in shots):
            raise ValueError(f"the opening clip {args.hook} does not match the theme '{theme}'")
    name = args.name or f"{args.style}-{time.strftime('%m%d-%H%M%S')}"
    avoid, seen = by_file(rejected()), by_file(used_before()) if args.fresh else {}
    for take in range(max(args.variants, 1)):
        plan = planner.build(beats=track, shots=shots, style_name=args.style, seconds=args.seconds,
                             seed=seed + take, start=args.start, title=args.title, drop_title=args.drop_title,
                             title_look=args.title_look, color=args.color,
                             hook=hook, loop=args.loop, avoid=avoid, seen=seen, repeat=args.repeats)
        plan["theme"] = theme
        plan["music"].update(path=str(args.music.resolve()), fx=fx)
        if composed:                                # it has its own filtered build and impact on the drop
            plan["music"].update(muffle=False, sfx=False)
        plan["footage"] = [os.path.abspath(os.path.expanduser(p)) for p in sources]         # as scan() names them
        folder = EDITS / (name if args.variants <= 1 else f"{name}-{take + 1}")
        length = plan["frames"] / plan["fps"]
        print(f"\n{args.style}, seed {plan['seed']}: {len(plan['segments'])} shots, {length:.1f}s")
        if judge:
            hold_to_theme(judge, plan, shots, avoid, hook)
        save(plan, folder)
        if length < max(8, round(args.seconds * track.bpm / 240) * 4) * 60 / track.bpm - 0.5:
            print("note: shorter than --seconds, because the song has no more room from where this starts")
        if args.loop and not plan["loop"]:
            print("note: the opening clip has no lead-in to spare, so this one does not loop seamlessly")
        shown = {t["text"] for t in plan["titles"]}
        if args.title and args.title not in shown:
            print("note: the drop is right at the start, so --title was left out")
        if args.drop_title and args.drop_title not in shown:
            print("note: the drop is not inside this edit, so --drop-title was left out")
        finish(plan, folder, args)


def cmd_reroll(args) -> None:
    from editkit import footage, plan as planner

    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    shots = footage.scan([Path(p) for p in plan["footage"]])
    turned_down = rejected()
    if args.never:
        turned_down += moments(plan, args.shots)
    judge = None
    if plan.get("theme"):
        from editkit.theme import Judge

        judge = Judge(plan["theme"])
        shots = on_theme(judge, shots)
    planner.reroll(plan, shots, args.shots, random.randrange(10 ** 6), avoid=by_file(turned_down))
    if judge:
        hold_to_theme(judge, plan, shots, by_file(turned_down))
    if args.never:                                  # written once the shot numbers have proved good
        EDITS.mkdir(parents=True, exist_ok=True)
        (EDITS / "rejected.json").write_text(json.dumps(turned_down, indent=1) + "\n", encoding="utf-8")
    save(plan, args.plan.parent)
    finish(plan, args.plan.parent, args)


def cmd_check(args) -> int:
    from editkit import plan as planner

    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    theme = theme_of(plan.get("theme") if args.theme is None else args.theme)
    again = [] if plan.get("repeat") else planner.repeats(plan)
    for number, earlier, clip in again:
        print(f"shot {number} ({Path(clip).name}): the same video as shot {earlier}")
    bad = []
    if theme:
        from editkit.theme import Judge

        bad = Judge(theme).check(plan)
        for number, name, why in bad:
            print(f"shot {number} ({name}): {why}")
        print(f"{len(plan['segments']) - len(bad)} of {len(plan['segments'])} shots show '{theme}'")
    else:
        print("no theme to test: name one with --theme")
    if not plan.get("repeat"):
        print(f"{len(again)} shots repeat a video" if again else "no video is used twice")
    return 1 if bad or again else 0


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
        elif args.cmd == "check":
            return cmd_check(args)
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
        elif args.cmd == "song":
            out = write_song(args.kind, args.out, seconds=args.seconds, bpm=args.bpm,
                             seed=random.randrange(10000) if args.seed is None else args.seed)
            print(f"{out}\nCut to it with:  python edit.py make --music {out} --footage YOUR_CLIPS")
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

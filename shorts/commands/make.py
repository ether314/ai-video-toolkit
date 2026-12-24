"""python shorts.py make <format> --assets clips/ song.mp3 [--title T] [--platform tiktok] [--variants 3] [-o DIR]

Builds the format's Timeline, renders it, runs the quality checks, tries the fixes that answer what they found
(shorts.fixes.improve keeps one only when the report gets better) and writes into DIR (default shorts-out/<format>):

    <name>.mp4            the best version
    <name>.meta.json      the plan that was drawn, title, AI flag, credits, "render_warnings" and "fixes_applied"
    <name>.report.json    the last report, with the one from before the fixes, and what was applied and rejected
    <name>.report.md      the same, to read

<name> is the title (or the format) and the seed. "timeline" in the meta is the plan before any fix changed the file.

--assets takes files and folders (searched recursively, hidden ones left out). What is known about each comes
from its <name>.meta.json and credits.json, as `ingest` reads them, from --ai / --not-ai, and, for a file with the
same bytes as one in the catalog of --library (default ./library, when it has one), from that record. An AI flag
that is true anywhere stays true. "ai_generated" in the output's meta is true when anything used is, false only
when everything used is known not to be, and null otherwise.

--variants N builds seeds --seed, --seed+1, ... A seed whose plan equals an earlier one is not rendered again.
--option KEY=VALUE hands the format its own options; VALUE is read as JSON when it is JSON, else as text.

Exit 0: every video was made and none failed. 1: a video was written but its report says fail, or nothing on it
was checked. 2: the request was wrong or a video could not be made (files of an earlier run under that name stay).
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from dataclasses import replace
from pathlib import Path

from shorts import platforms
from shorts.assets import Asset, kind_of, sha256
from shorts.fixes import improve, keep
from shorts.formats import make as build_timeline
from shorts.formats import registry as formats
from shorts.library import CATALOG, PROVENANCE, Library, _known_about, _places, _view
from shorts.timeline import Timeline

_OWN_OPTIONS = ("title", "text", "seed", "seconds", "platform")      # they have their own arguments


def register(sub):
    p = sub.add_parser("make", help="make finished videos: format + assets, checked and fixed")
    p.add_argument("format", help="a format from `shorts.py list formats`")
    p.add_argument("--assets", nargs="+", type=Path, required=True, action="extend", help="files or folders")
    p.add_argument("--title")
    p.add_argument("--text", help="the words the format puts on screen")
    p.add_argument("--platform", choices=platforms.names(), default="default")
    p.add_argument("--seconds", type=float, help="how long the video should be")
    p.add_argument("--seed", type=int, default=0, help="the first seed")
    p.add_argument("--variants", type=int, default=1, help="how many seeds to make")
    p.add_argument("--option", action="append", default=[], metavar="KEY=VALUE", help="a format's own option")
    p.add_argument("--library", type=Path, help="catalog to look the assets up in (default: ./library)")
    ai = p.add_mutually_exclusive_group()
    ai.add_argument("--ai", dest="ai_generated", action="store_true", default=None, help="the assets are AI-generated")
    ai.add_argument("--not-ai", dest="ai_generated", action="store_false",
                    help="they are not (fills in only what nothing else says)")
    p.add_argument("-o", "--out", type=Path, help="folder to write into (default: shorts-out/<format>)")
    p.set_defaults(run=run)


def _options(args) -> dict:
    options = {}
    for pair in args.option:
        key, equals, value = pair.partition("=")
        if not equals or not key:
            raise ValueError(f"--option takes KEY=VALUE, not {pair!r}")
        if key in _OWN_OPTIONS:
            raise ValueError(f"use --{key}, not --option {key}=")
        try:
            options[key] = json.loads(value)
        except ValueError:
            options[key] = value
    for key in ("title", "text", "seconds"):
        if getattr(args, key) is not None:
            options[key] = getattr(args, key)
    options["platform"] = args.platform
    return options


def _files(paths: list[Path]) -> list[Path]:
    """The media files named, folders expanded, each once, in the order given."""
    files = []
    for path in paths:
        path = path.expanduser()
        if path.is_dir():
            for inside in sorted(path.rglob("*")):
                if any(part.startswith(".") for part in inside.relative_to(path).parts) or not inside.is_file():
                    continue
                if kind_of(inside):
                    files.append(inside)
                elif inside.suffix.lower() in (".heic", ".heif"):
                    print(f"left out: {inside}: HEIC photos are not supported, export it as JPEG")
        elif not path.is_file():
            raise FileNotFoundError(f"No such file: {path}")
        elif not kind_of(path):
            raise ValueError(f"{path.name} is not a video, photo or sound file")
        else:
            files.append(path)
    return list(dict.fromkeys(file.resolve() for file in files))


def _catalog(folder: Path | None) -> dict:
    """sha256 -> what the library knows about that file. A catalog that cannot be read stops the command."""
    where = (folder or Path("library")).expanduser()
    if not (where / CATALOG).is_file():
        if folder:
            raise FileNotFoundError(f"no {CATALOG} in {folder}")
        return {}
    found = {}
    for entry in Library(where).assets:
        for place in _places(entry):
            found[place["sha256"]] = _view(entry, place)
    return found


def load_assets(paths: list[Path], *, library: Path | None = None, ai_generated: bool | None = None) -> list[Asset]:
    """The files as formats take them, with what is known about each."""
    files = _files(paths)
    catalog = _catalog(library)
    assets = []
    for file in files:
        info = _known_about(file, {"ai_generated": ai_generated})
        digest = sha256(file)
        record = catalog.get(digest)
        if record:
            for key in ("source", *PROVENANCE):
                info[key] = info[key] or getattr(record, key)
            if record.ai_generated is True or info["ai_generated"] is None:
                info["ai_generated"] = record.ai_generated
            info["tags"] = sorted({*info["tags"], *record.tags})
        info["source"] = info["source"] or "local"
        assets.append(Asset(str(file), kind_of(file), sha256=digest, **info))
    return assets


def _describe(timeline: Timeline, assets: list[Asset], options: dict) -> None:
    """Put into timeline.meta what a viewer, a platform or a rights holder has to be told."""
    meta = timeline.meta
    meta["platform"], meta["seed"] = options["platform"], options["seed"]
    if options.get("title"):
        meta["title"] = options["title"]
    known = {asset.path: asset for asset in assets}
    sources = dict.fromkeys(str(Path(item.src).resolve()) for item in (*timeline.clips, *timeline.tracks))
    used = [known[src] for src in sources if src in known]
    flags = [asset.ai_generated for asset in used]
    if meta.get("ai_generated") is True or True in flags:
        meta["ai_generated"] = True
    elif sources and len(used) == len(sources) and all(flag is False for flag in flags):
        meta["ai_generated"] = False
    else:
        meta["ai_generated"] = None
    credits = list(meta.get("credits") or [])
    for asset in used:
        terms = {key: getattr(asset, key) for key in PROVENANCE if getattr(asset, key)}
        if terms:
            credits.append({"file": Path(asset.path).name, "source": asset.source, **terms})
    if credits:
        meta["credits"] = credits


def _plan(timeline: Timeline) -> str:
    """Everything that decides what the video looks and sounds like."""
    return json.dumps({key: value for key, value in timeline.to_dict().items() if key != "meta"},
                      sort_keys=True, default=str)


def _name(title: str | None, ident: str) -> str:
    def slug(text: str) -> str:
        return "-".join("".join(c if c.isalnum() else " " for c in text.lower()).split())[:40].strip("-")
    return slug(title or "") or slug(ident) or "video"


def _finish(timeline: Timeline, dest: Path, platform: str) -> dict:
    """Render, check, fix and write the four files of one video. Returns the report as written."""
    from shorts.render import render      # loads OpenCV: only when a video is made, never to list the commands

    with tempfile.TemporaryDirectory(prefix=".make-", dir=dest.parent) as folder:
        work = Path(folder)
        video = render(timeline, work / "render.mp4")
        meta = json.loads(video.with_suffix(".meta.json").read_text(encoding="utf-8"))
        outcome = improve(video, work / "fixes", platform=platform)
        meta["fixes_applied"] = outcome.applied
        report = replace(outcome.after, path=str(dest))
        data = {**report.to_dict(), "format": meta.get("format"), "seed": meta.get("seed"),
                "before": {"verdict": outcome.before.verdict, "score": outcome.before.score},
                "fixes_applied": outcome.applied,
                "fixes_rejected": [{"id": ident, "why": why} for ident, why in outcome.rejected],
                "render_warnings": meta.get("render_warnings", [])}
        text = report.to_markdown() + f"\n## Fixes\n\nBefore: {outcome.before.verdict} {outcome.before.score:g}/100\n\n"
        text += "".join(f"- applied `{ident}`\n" for ident in outcome.applied)
        text += "".join(f"- not used `{ident}`: {why}\n" for ident, why in outcome.rejected)
        if not (outcome.applied or outcome.rejected):
            text += "- none tried\n"
        if data["render_warnings"]:
            text += "\n## Render warnings\n\n" + "".join(f"- {why}\n" for why in data["render_warnings"])

        staged = {".meta.json": json.dumps(meta, indent=1), ".report.json": json.dumps(data, indent=1, default=str),
                  ".report.md": text}
        for suffix, content in staged.items():
            (work / f"final{suffix}").write_text(content, encoding="utf-8")
        keep(outcome, work / "final.mp4")
        os.replace(work / "final.mp4", dest)          # everything is ready before anything old is replaced
        for suffix in staged:
            os.replace(work / f"final{suffix}", dest.with_suffix(suffix))
    return data


def _say(dest: Path, data: dict) -> None:
    score = "nothing was checked" if data["verdict"] == "unchecked" else f"{data['verdict']} {data['score']:g}/100"
    print(f"{dest}: {score} (seed {data['seed']})")
    if data["fixes_applied"]:
        print(f"  fixed: {', '.join(data['fixes_applied'])}")
    for ident, result in data["results"].items():
        if result["status"] in ("fail", "error"):
            print(f"  {result['status']}: {ident} {result['message']}".rstrip())
    skipped = [ident for ident, result in data["results"].items() if result["status"] == "skip"]
    if skipped:
        print(f"  skipped, not passed: {', '.join(skipped)}")
    for why in data["render_warnings"]:
        print(f"  warning: {why}")


def run(args) -> int:
    if args.variants < 1:
        raise ValueError("--variants must be at least 1")
    if args.seconds is not None and not 0 < args.seconds < float("inf"):
        raise ValueError("--seconds must be a positive number")
    options = _options(args)
    if args.format not in formats.all() and formats.broken:
        broken = "; ".join(f"{module} did not load: {why}" for module, why in formats.broken.items())
        raise ValueError(f"no format called {args.format!r}; {broken}")
    formats.get(args.format)                       # a wrong name is told before any file is read
    assets = load_assets(args.assets, library=args.library, ai_generated=args.ai_generated)
    out = (args.out or Path("shorts-out") / args.format).expanduser().resolve()
    # a video's .meta.json must not replace the one that holds an asset's credits
    taken = {Path(asset.path).with_suffix(".meta.json") for asset in assets}

    plans: dict[str, int] = {}
    codes = []
    for seed in range(args.seed, args.seed + args.variants):
        try:
            timeline = build_timeline(args.format, list(assets), {**options, "seed": seed})
            plan = _plan(timeline)
            if plan in plans:
                print(f"seed {seed}: the same plan as seed {plans[plan]}, not made again")
                continue
            timeline.meta.setdefault("format", args.format)
            _describe(timeline, assets, {**options, "seed": seed})
            dest = out / f"{_name(timeline.meta.get('title'), args.format)}-s{seed}.mp4"
            if dest.with_suffix(".meta.json") in taken:
                raise ValueError(f"{dest.name} would overwrite an asset or its details; choose another --out")
            out.mkdir(parents=True, exist_ok=True)
            data = _finish(timeline, dest, args.platform)
        except (OSError, ValueError, KeyError, RuntimeError) as error:   # one bad variant must not lose the others
            print(f"error: seed {seed}: {error.args[0] if isinstance(error, KeyError) else error}")
            codes.append(2)
            continue
        plans[plan] = seed
        _say(dest, data)
        codes.append(1 if data["verdict"] in ("fail", "unchecked") else 0)
    return max(codes, default=0)

"""python shorts.py make <format> --assets clips/ song.mp3 [--title T] [--platform tiktok] [--variants 3] [-o DIR]

Builds the format's Timeline, renders it, runs the quality checks, tries the fixes that answer what they found
(shorts.fixes.improve keeps one only when the report gets better) and writes into DIR (default shorts-out/<format>):

    <name>.mp4            the best version
    <name>.meta.json      the plan that was drawn, title, AI flag, credits, "render_warnings" and "fixes_applied"
    <name>.report.json    the last report, with the one from before the fixes, and what was applied and rejected
    <name>.report.md      the same, to read

<name> is the title (or the format) and the seed. "timeline" in the meta is the plan before any fix changed the file.

--assets takes files and folders (searched recursively, linked folders too, hidden ones left out, and so are
finished videos found in a folder: an .mp4 with a .report.json beside it, or a "timeline" in its .meta.json; name
one to use it). What is known
about each comes from its <name>.meta.json and credits.json, as `ingest` reads them (beside the name given and, for
a link, beside the file it leads to), from --ai / --not-ai, and, for a file with the same bytes as one in the catalog
of --library (default ./library, when it has one), from that record. Files given with the same bytes share a
credit, license or url that one of them lacks. An AI flag that is true anywhere stays true.
"ai_generated" in the output's meta is true when anything used is, false only when everything used is known not to
be, and null otherwise. Sounds a format synthesized in code (its meta lists them as "generated") are not counted.

--ai-disclosure records "ai_disclosure": true in the meta: you will turn on the platform's AI label when you post.
It is never set without being asked for, and until then the checks fail a video that uses AI-made material.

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
    p.add_argument("--ai-disclosure", action="store_true",
                   help="you will label the post as AI-made: record that in the meta")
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


def _inside(folder: Path, on_error=None) -> list[Path]:
    """Everything under a folder that is not hidden, linked folders followed, as `ingest` walks it.
    `on_error` is given the OSError of each folder that cannot be listed; without it, that is printed."""
    def unlisted(error: OSError):       # os.walk would skip the folder without a word
        if on_error:
            on_error(error)
        else:
            print(f"left out: {error.filename}: {error.strerror}")

    found, walked = [], set()           # real folders: a link back up must not loop
    for here, subfolders, names in os.walk(folder, onerror=unlisted, followlinks=True):
        real = os.path.realpath(here)
        if real in walked:
            subfolders.clear()
            continue
        walked.add(real)
        subfolders[:] = sorted((d for d in subfolders if not d.startswith(".")),     # linked ones last
                               key=lambda d: (os.path.islink(os.path.join(here, d)), d))
        found += [Path(here) / name for name in names if not name.startswith(".")]
    return sorted(found)


def _finished(video: Path) -> bool:
    """Whether this is a video that `make` or the renderer wrote: not material for the next one."""
    if video.suffix.lower() != ".mp4":
        return False
    if video.with_suffix(".report.json").is_file():
        return True
    try:
        details = json.loads(video.with_suffix(".meta.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):       # no details, or ones that are refused when they are read
        return False
    return isinstance(details, dict) and "timeline" in details


def _files(paths: list[Path]) -> dict[Path, list[Path]]:
    """The media files named, folders expanded, in the order given: each file once, with the names it was found
    under. Links are not followed in those names: a link's name says what it is and may have the details beside it."""
    found: dict[Path, list[Path]] = {}
    for path in paths:
        path = path.expanduser().absolute()
        files = []
        if path.is_dir():
            for inside in _inside(path):
                if not inside.is_file():
                    continue
                if _finished(inside) or _finished(Path(os.path.realpath(inside))):
                    print(f"left out: {inside}: a finished video, name it in --assets to use it")
                elif kind_of(inside):
                    files.append(inside)
                elif inside.suffix.lower() in (".heic", ".heif"):
                    print(f"left out: {inside}: HEIC photos are not supported, export it as JPEG")
        elif not path.is_file():
            raise FileNotFoundError(f"No such file: {path}")
        elif not kind_of(path):
            raise ValueError(f"{path.name} is not a video, photo or sound file")
        else:
            files.append(path)
        for file in files:
            found.setdefault(Path(os.path.realpath(file)), []).append(file)
    return found


def _beside(places: list[Path], ai_generated: bool | None) -> dict:
    """What the sidecars and credits.json beside these paths say. Earlier paths speak first."""
    info, *others = [_known_about(place, {"ai_generated": ai_generated}) for place in places]
    for other in others:
        for key in ("source", *PROVENANCE):
            info[key] = info[key] or other[key]
        if other["ai_generated"] is True or info["ai_generated"] is None:
            info["ai_generated"] = other["ai_generated"]
        info["tags"] = sorted({*info["tags"], *other["tags"]})
    return info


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


def _share(assets: list[Asset]) -> None:
    """Files with the same bytes are one thing: what is said about one of them holds for the others."""
    same: dict[str, list[Asset]] = {}
    for asset in assets:
        same.setdefault(asset.sha256, []).append(asset)
    for group in same.values():
        ai = any(asset.ai_generated is True for asset in group)
        terms = {key: next((getattr(a, key) for a in group if getattr(a, key)), "") for key in PROVENANCE}
        for asset in group:
            if ai:
                asset.ai_generated = True
            for key, value in terms.items():
                setattr(asset, key, getattr(asset, key) or value)


def load_assets(paths: list[Path], *, library: Path | None = None, ai_generated: bool | None = None,
                sidecars: set | None = None) -> list[Asset]:
    """The files as formats take them, with what is known about each. `sidecars`, when given, is filled with
    every place the details of these files are or would be read from."""
    files = _files(paths)
    catalog = _catalog(library)
    assets = []
    for real, names in files.items():
        places = list(dict.fromkeys((*names, real)))
        if sidecars is not None:        # in real folders, to compare with where a video is to be written
            sidecars.update(Path(os.path.realpath(place.parent), place.with_suffix(".meta.json").name)
                            for place in places)
        info = _beside(places, ai_generated)
        digest = sha256(real)
        record = catalog.get(digest)
        if record:
            for key in ("source", *PROVENANCE):
                info[key] = info[key] or getattr(record, key)
            if record.ai_generated is True or info["ai_generated"] is None:
                info["ai_generated"] = record.ai_generated
            info["tags"] = sorted({*info["tags"], *record.tags})
        info["source"] = info["source"] or "local"
        assets.append(Asset(str(names[0]), kind_of(names[0]), sha256=digest, **info))
    _share(assets)
    return assets


def _describe(timeline: Timeline, assets: list[Asset], options: dict) -> None:
    """Put into timeline.meta what a viewer, a platform or a rights holder has to be told."""
    meta = timeline.meta
    meta["platform"], meta["seed"] = options["platform"], options["seed"]
    if options.get("title"):
        meta["title"] = options["title"]
    known = {os.path.realpath(asset.path): asset for asset in assets}
    # sounds the format synthesized in code are not material anyone could have made with AI; an asset always counts
    made = {os.path.realpath(path) for path in meta.get("generated") or []} - set(known)
    sources = dict.fromkeys(os.path.realpath(item.src) for item in (*timeline.clips, *timeline.tracks))
    sources = [src for src in sources if src not in made]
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
        if terms:                                       # "path" is what the rights check and post kits read
            if asset.ai_generated is True:             # never False: a post kit takes one record's "no" for
                terms["ai_generated"] = True            # the whole video, whose flag may be unknown
            credits.append({"path": asset.path, "source": asset.source, **terms})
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
        for suffix in staged:       # everything is ready: old details go first, so they never describe the new video
            dest.with_suffix(suffix).unlink(missing_ok=True)
        os.replace(work / "final.mp4", dest)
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
    taken: set[Path] = set()      # a video's .meta.json must not replace the one that holds an asset's credits
    assets = load_assets(args.assets, library=args.library, ai_generated=args.ai_generated, sidecars=taken)
    out = (args.out or Path("shorts-out") / args.format).expanduser().resolve()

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
            if args.ai_disclosure:
                timeline.meta["ai_disclosure"] = True
            dest = out / f"{_name(timeline.meta.get('title'), args.format)}-s{seed}.mp4"
            if dest.with_suffix(".meta.json") in taken:
                raise ValueError(f"{dest.name} would overwrite an asset or its details; choose another --out")
            out.mkdir(parents=True, exist_ok=True)
            data = _finish(timeline, dest, args.platform)
        except Exception as error:                                      # one bad variant must not lose the others
            print(f"error: seed {seed}: {type(error).__name__}: {error}")
            codes.append(2)
            continue
        plans[plan] = seed
        _say(dest, data)
        codes.append(1 if data["verdict"] in ("fail", "unchecked") else 0)
    return max(codes, default=0)

"""python shorts.py factory --inbox <folder> --out <folder> [--count 3] [--platform tiktok] [--variants 2]

One command from raw material to ready-to-post kits:

1. ingest    every video, photo and song in the inbox goes into --library (default ./library), as `ingest` does
2. formats   every installed format (or those named with --format) is offered the material; one it does not fit
             says why
3. variants  --variants seeds of each are planned; a plan equal to an earlier one is not rendered again
4. check     each is rendered, checked and fixed as `make` does it. One that fails a check, or on which nothing
             could be checked, is dropped
5. keep      the --count best become post kits in --out (shorts/postkit.py lists what is in one)
6. summary   --out/factory-<date>.md and .json name the kits and everything that was rejected, with the reason,
             and warn of what an accepted file that has changed since an earlier run no longer carries

The material is the inbox only, not the rest of the library, and is handed to the formats in file-name order (many
open on the first file, so a name like 01-... chooses it). Of files that are one asset (copies, re-encodes) the
largest picture, then the longest, is used. Finished videos (with a .report.json, or a "timeline" in the
.meta.json beside them) and whole post kits (a folder with post.md and video.mp4) are left out.

"Best" is a convention, not a measurement of how a video will do: the higher quality score, then fewer render
warnings, then more checks that gave an answer; and every format's best comes before any format's second, so that
the kits are not near-copies of each other. A check that was skipped (a model or package that is missing) is listed
with its kit as not checked. It never counts as a pass.

--title, --text, --seconds and --option reach every format, as in `make`. --caption and --hashtags go into every
kit. --source, --license, --credit, --url and --ai / --not-ai say about the inbox what its own <name>.meta.json or
credits.json does not. --ai-disclosure records that you will turn on the platform's AI label when you post: without
it a video that uses AI-made material fails its checks and gets no kit.

Exit 0: --count kits are ready. 1: fewer are (the summary says why). 2: the request was wrong.
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
from datetime import date
from pathlib import Path

from shorts import platforms, postkit
from shorts.assets import kind_of
from shorts.commands.make import _describe, _finish, _finished, _inside, _name, _options, _plan, load_assets
from shorts.formats import make as build_timeline
from shorts.formats import registry as formats
from shorts.library import _places, locked

_DETAILS = (".meta.json", ".report.json", ".report.md")      # files that describe media, expected in an inbox


def register(sub):
    p = sub.add_parser("factory", help="from a folder of raw material to the best ready-to-post kits")
    p.add_argument("--inbox", type=Path, required=True, help="the folder of footage, photos and songs")
    p.add_argument("-o", "--out", type=Path, required=True, help="folder the post kits and the summary go into")
    p.add_argument("--count", type=int, default=3, help="how many kits to keep")
    p.add_argument("--variants", type=int, default=2, help="how many seeds of each format to try")
    p.add_argument("--seed", type=int, default=0, help="the first seed")
    p.add_argument("--format", action="append", dest="formats", metavar="NAME", help="only this one (may be repeated)")
    p.add_argument("--platform", choices=platforms.names(), default="default")
    p.add_argument("--library", type=Path, default=Path("library"), help="the folder that holds catalog.json")
    p.add_argument("--title")
    p.add_argument("--text", help="the words the formats put on screen")
    p.add_argument("--seconds", type=float, help="how long the videos should be")
    p.add_argument("--option", action="append", default=[], metavar="KEY=VALUE", help="a format's own option")
    p.add_argument("--caption")
    p.add_argument("--hashtags", nargs="+")
    p.add_argument("--source", default="", help="where the material came from")
    p.add_argument("--license", default="", help="its license, as the provider states it")
    p.add_argument("--credit", default="", help="who to credit")
    p.add_argument("--url", default="", help="where it can be looked up again")
    ai = p.add_mutually_exclusive_group()
    ai.add_argument("--ai", dest="ai_generated", action="store_true", default=None, help="it is AI-generated")
    ai.add_argument("--not-ai", dest="ai_generated", action="store_false", help="it is not")
    p.add_argument("--ai-disclosure", action="store_true", help="you will label the posts as AI-made")
    p.set_defaults(run=run)


# --------------------------------------------------------------------------- the material
def _sort_inbox(inbox: Path, rejected: list) -> list[Path]:
    """The media files of the inbox, in name order. What is left out is added to `rejected`."""
    files, kits = [], set()

    def unlisted(error: OSError):
        rejected.append((Path(error.filename).relative_to(inbox).as_posix(),
                         f"a folder that cannot be read: {error.strerror}"))

    for path in _inside(inbox, unlisted):
        folder = path.parent
        if (folder / "post.md").is_file() and (folder / "video.mp4").is_file():     # its pictures too
            if folder not in kits:
                kits.add(folder)
                rejected.append((folder.relative_to(inbox).as_posix(), "a post kit, not raw material"))
            continue
        if not path.is_file():
            why = "not a file that can be read (a broken link?)"
        elif _finished(path) or _finished(Path(os.path.realpath(path))):
            why = "a finished video, not raw material"
        elif kind_of(path):
            files.append(path)
            continue
        elif path.suffix.lower() in (".heic", ".heif"):
            why = "HEIC photos are not supported, export it as JPEG"
        elif path.name == "credits.json" or path.name.endswith(_DETAILS):
            continue
        else:
            why = "not a video, photo or sound file"
        rejected.append((path.relative_to(inbox).as_posix(), why))
    return files


def _ingest(files: list[Path], inbox: Path, args, rejected: list, warnings: list) -> list[Path]:
    """Add the files to the library. Returns one file per asset, the others named in `rejected`; what the library
    says about a file it took is added to `warnings`."""
    def short(path) -> str:
        return Path(path).relative_to(inbox).as_posix()

    with locked(args.library) as library:
        try:
            outcomes = library.ingest(files, source=args.source, license=args.license, credit=args.credit,
                                      url=args.url, ai_generated=args.ai_generated, tags=[])
        finally:
            library.save()                  # an interrupted run keeps what it has measured
        bad = {o.path: o.reason for o in outcomes if o.status == "rejected"}
        warnings += [(short(o.path), o.reason) for o in outcomes if o.status != "rejected" and o.reason]
        same: dict[int, list] = {}          # one asset of the library -> [(size, file)]
        for file in files:
            path = os.path.abspath(file)
            if path in bad:
                rejected.append((short(file), bad[path]))
                continue
            entry = library._holder(path)[0]
            place = next(place for place in _places(entry) if place["path"] == path)
            same.setdefault(id(entry), []).append(((place["width"] * place["height"], place["duration"]), file))
    kept = set()
    for copies in same.values():
        best = max(copies, key=lambda copy: copy[0])[1]         # the first of equals
        kept.add(best)
        rejected += [(short(file), f"the same material as {short(best)}") for _, file in copies if file != best]
    return [file for file in files if file in kept]


def _assets(files: list[Path], inbox: Path, args, rejected: list) -> list:
    assets = []
    for file in files:
        try:
            assets += load_assets([file], library=args.library, ai_generated=args.ai_generated)
        except (OSError, ValueError) as error:          # details beside a link's target, say
            rejected.append((file.relative_to(inbox).as_posix(), str(error)))
    return assets


# --------------------------------------------------------------------------- the videos
def _why_not(data: dict) -> str:
    if data["verdict"] == "unchecked":
        return "nothing could be checked"
    return "checks failed: " + "; ".join(f"{ident} ({result['message']})" for ident, result in data["results"].items()
                                         if result["status"] in ("fail", "error"))


def _variants(wanted: list, assets: list, options: dict, args, work: Path, rejected: list) -> list[dict]:
    """Every format's every seed, made and checked. Returns those that passed."""
    plans: dict[str, str] = {}
    passed = []
    seeds = range(args.seed, args.seed + args.variants)
    for ident in wanted:
        broke: dict[int, str] = {}
        for seed in seeds:
            label = f"{ident} seed {seed}"
            try:
                timeline = build_timeline(ident, list(assets), {**options, "seed": seed})
                plan = _plan(timeline)
                if plan in plans:
                    rejected.append((label, f"the same plan as {plans[plan]}, not made again"))
                    continue
                timeline.meta.setdefault("format", ident)
                _describe(timeline, assets, {**options, "seed": seed})
                for key in ("caption", "hashtags"):
                    if getattr(args, key):
                        timeline.meta[key] = getattr(args, key)
                if args.ai_disclosure:
                    timeline.meta["ai_disclosure"] = True
                dest = work / f"{_name(None, ident)}-s{seed}.mp4"
                data = _finish(timeline, dest, args.platform)
            except ModuleNotFoundError as error:
                broke[seed] = f"skipped: {error.name} is not installed"
                continue
            except Exception as error:                  # one bad variant must not lose the others
                broke[seed] = f"could not be made: {type(error).__name__}: {error}"
                continue
            plans[plan] = label
            if data["verdict"] in ("fail", "unchecked"):
                rejected.append((label, _why_not(data)))
                continue
            print(f"{label}: {data['verdict']} {data['score']:g}/100")
            passed.append({"path": dest, "label": label, "format": ident, "seed": seed, "score": data["score"],
                           "warnings": len(data["render_warnings"]),
                           "answered": sum(r["status"] != "skip" for r in data["results"].values()),
                           "fixes_applied": data["fixes_applied"], "render_warnings": data["render_warnings"]})
        if len(broke) == len(seeds) and len(set(broke.values())) == 1:      # the material does not fit the format
            rejected.append((f"format {ident}", broke[args.seed]))
        else:
            rejected += [(f"{ident} seed {seed}", why) for seed, why in broke.items()]
    return passed


def _best_first(candidates: list[dict]) -> list[dict]:
    """By score, render warnings and checks answered; every format's best before any format's second."""
    ranked = sorted(candidates, key=lambda c: (-c["score"], c["warnings"], -c["answered"], c["seed"], c["format"]))
    taken: dict[str, int] = {}
    turns = []
    for candidate in ranked:
        taken[candidate["format"]] = taken.get(candidate["format"], 0) + 1
        turns.append(taken[candidate["format"]])
    return [candidate for _, candidate in sorted(zip(turns, ranked), key=lambda pair: pair[0])]


def _kits(candidates: list[dict], out: Path, args, rejected: list) -> list[dict]:
    kits = []
    for candidate in _best_first(candidates):
        label = candidate["label"]
        if len(kits) == args.count:
            rejected.append((label, f"passed its checks, but ranked below the {args.count} kept"))
            continue
        try:
            kit = postkit.build(candidate["path"], out, platform=args.platform)
        except Exception as error:
            rejected.append((label, f"no post kit: {type(error).__name__}: {error}"))
            continue
        results = kit.report.results
        if not kit.ready:                               # the kit's own report has the last word
            shutil.rmtree(kit.folder)                   # a folder this call has just made
            bad = "; ".join(f"{i} ({results[i].message})" for i in kit.report.ids("fail", "error"))
            rejected.append((label, f"the post kit's checks did not pass: {bad or 'nothing could be checked'}"))
            continue
        kits.append({"folder": kit.folder.name, "format": candidate["format"], "seed": candidate["seed"],
                     "verdict": kit.report.verdict, "score": kit.report.score,
                     "warnings": [f"{i}: {results[i].message}" for i in kit.report.ids("warn")],
                     "not_checked": [f"{i}: {results[i].message}" for i in kit.report.ids("skip")],
                     "fixes_applied": candidate["fixes_applied"], "render_warnings": candidate["render_warnings"],
                     "notes": kit.notes})
    return kits


# --------------------------------------------------------------------------- the summary
def _without_folders(value, folders: list):
    """The same data with this computer's folders cut from every text: --out may be a shared Drive folder."""
    if isinstance(value, dict):
        return {key: _without_folders(item, folders) for key, item in value.items()}
    if isinstance(value, list):
        return [_without_folders(item, folders) for item in value]
    if isinstance(value, str):
        for folder, name in sorted(folders, key=lambda pair: len(str(pair[0])), reverse=True):
            if folder == folder.parent:                     # "/" is in every path
                continue
            value = value.replace(str(folder) + os.sep, name).replace(str(folder), name.rstrip("/") or folder.name)
    return value


def _markdown(data: dict) -> str:
    lines = [f"# Factory: {len(data['kits'])} of {data['wanted']} kits ready", "",
             f"{len(data['material'])} file(s) used as material, checked for **{data['platform']}**.", "", "## Kits", ""]
    for number, kit in enumerate(data["kits"], 1):
        lines.append(f"{number}. `{kit['folder']}/` {kit['format']}, seed {kit['seed']}: "
                     f"{kit['verdict']} {kit['score']:g}/100")
        lines += [f"   - fixed: {ident}" for ident in kit["fixes_applied"]]
        lines += [f"   - warning: {why}" for why in (*kit["warnings"], *kit["render_warnings"])]
        lines += [f"   - not checked (skipped): {why}" for why in kit["not_checked"]]
    if not data["kits"]:
        lines.append("None.")
    if data["warnings"]:
        lines += ["", "## Warnings", ""]
        lines += [f"- `{item['what']}`: {item['why']}" for item in data["warnings"]]
    lines += ["", "## Rejected", ""]
    lines += [f"- `{item['what']}`: {item['why']}" for item in data["rejected"]] or ["Nothing."]
    return "\n".join(lines) + "\n"


def _write_summary(out: Path, data: dict) -> Path:
    """factory-<date>.md and .json in `out`, never over an earlier run's."""
    out.mkdir(parents=True, exist_ok=True)
    number = 1
    while True:
        path = out / (f"factory-{date.today().isoformat()}" + (f"-{number}" if number > 1 else "") + ".md")
        try:
            with open(path, "x", encoding="utf-8", errors="replace") as handle:
                handle.write(_markdown(data))
        except FileExistsError:
            number += 1
            continue
        path.with_suffix(".json").write_text(json.dumps(data, indent=1), encoding="utf-8")
        return path


def run(args) -> int:
    if args.count < 1 or args.variants < 1:
        raise ValueError("--count and --variants must be at least 1")
    if args.seconds is not None and not 0 < args.seconds < float("inf"):
        raise ValueError("--seconds must be a positive number")
    options = _options(args)
    installed = formats.all()                          # loads the modules, which fills formats.broken
    wanted = list(dict.fromkeys(args.formats or installed))
    broken = [(f"format module {module}", f"did not load: {why}") for module, why in formats.broken.items()]
    if not wanted:
        raise ValueError("; ".join(["no formats are installed", *(f"{what} {why}" for what, why in broken)]))
    if broken and any(ident not in installed for ident in wanted):     # it may be in a module that did not load
        missing = ", ".join(repr(ident) for ident in wanted if ident not in installed)
        raise ValueError("; ".join([f"no format called {missing}", *(f"{what} {why}" for what, why in broken)]))
    for ident in wanted:
        formats.get(ident)                             # a wrong name is told before any file is read
    inbox = args.inbox.expanduser().resolve()
    out = args.out.expanduser().resolve()
    args.library = args.library.expanduser().resolve()
    if not inbox.is_dir():
        raise FileNotFoundError(f"No such folder: {args.inbox}")
    if out == inbox or out.is_relative_to(inbox):      # its kits would be the next run's material
        raise ValueError("--out must not be the inbox or a folder inside it")
    if out.exists() and not out.is_dir():
        raise ValueError(f"--out is not a folder: {args.out}")

    rejected, warnings = list(broken), []
    files = _ingest(_sort_inbox(inbox, rejected), inbox, args, rejected, warnings)
    assets = _assets(files, inbox, args, rejected)
    kits = []
    with tempfile.TemporaryDirectory(prefix="factory-") as folder:     # candidates never appear in --out
        work = Path(folder).resolve()
        if assets:
            kits = _kits(_variants(wanted, assets, options, args, work, rejected), out, args, rejected)
        else:
            rejected.append(("the inbox", "no usable video, photo or sound file"))
        data = {"wanted": args.count, "platform": args.platform,
                "material": [str(asset.path) for asset in assets], "kits": kits,
                "warnings": [{"what": what, "why": why} for what, why in warnings],
                "rejected": [{"what": what, "why": why} for what, why in rejected]}
        data = _without_folders(data, [(work, ""), (inbox, ""), (out, ""), (args.library, "library/"),
                                       (Path.home(), "~/")])
    summary = _write_summary(out, data)
    print(_markdown(data), end="")
    print(f"summary: {summary}")
    return 0 if len(kits) == args.count else 1

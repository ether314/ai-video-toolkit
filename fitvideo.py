#!/usr/bin/env python3
"""Keep videos small enough for GitHub: split big ones into parts, and put them back together.

  python fitvideo.py install                 split big videos automatically on every commit in this repo
  python fitvideo.py split clip.mp4          make clip.mp4.parts/ (the original is left alone)
  python fitvideo.py join clip.mp4.parts     rebuild the video

Parts are cut at keyframes without re-encoding, so each one plays by itself and nothing loses quality. Every split
is test-joined and compared with the original first. If a video cannot be split that way (one stretch between
keyframes is already over the limit, or the format is unusual), it is cut into raw pieces instead: they do not play
by themselves, but join gives back the identical file. Needs ffmpeg and ffprobe on PATH; no Python packages.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

MIB = 1024 * 1024
DEFAULT_MIB = 50.0        # GitHub warns above 50 MiB, blocks above 100 MiB, and takes 25 MiB through the browser
PLAYABLE = {".mp4", ".m4v", ".mov", ".mkv", ".webm"}
VIDEO = PLAYABLE | {".avi", ".wmv", ".flv", ".mpg", ".mpeg", ".ts", ".mts", ".m2ts", ".3gp", ".ogv"}
MANIFEST = "manifest.json"
HOOK_MARK = "# installed by fitvideo.py"
TIMING_SLACK = 0.005      # seconds anything may move against the rest of a joined video before the split is rejected
MAX_SHIFT = 0.1           # seconds the joined video as a whole may start later


class FitError(Exception):
    """A problem to show the user without a traceback."""


class NotPlayable(Exception):
    """This video cannot be cut into parts that play by themselves."""


def run(*args, cwd=None) -> bytes:
    try:
        done = subprocess.run([str(a) for a in args], cwd=cwd, stdin=subprocess.DEVNULL, capture_output=True)
    except FileNotFoundError:
        raise FitError(f"{args[0]} was not found. Install it and make sure it is on your PATH.") from None
    if done.returncode:
        raise subprocess.CalledProcessError(done.returncode, args[0], done.stdout, done.stderr)
    return done.stdout


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(MIB):
            h.update(block)
    return h.hexdigest()


# ---------------------------------------------------------------- reading a video

def packets(path: Path) -> dict[int, list[tuple[float, int, bool]]]:
    """Every packet of every stream, in file order: (time, bytes, is a keyframe)."""
    out: dict[int, list] = {}
    text = run("ffprobe", "-v", "error", "-show_entries", "packet=stream_index,pts_time,size,flags",
               "-of", "json", path)
    for p in json.loads(text).get("packets", []):
        if "pts_time" not in p:
            raise NotPlayable("some packets have no time")
        out.setdefault(int(p["stream_index"]), []).append((float(p["pts_time"]), int(p["size"]), "K" in p["flags"]))
    return out


def video_stream(path: Path) -> int:
    text = run("ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=index", "-of", "json", path)
    streams = json.loads(text).get("streams", [])
    if not streams:
        raise NotPlayable("no video stream")
    return int(streams[0]["index"])


def stream_hashes(path: Path) -> list[str]:
    """A hash of each stream's compressed data. Equal hashes mean not one frame or sound sample differs."""
    out = run("ffmpeg", "-v", "error", "-i", path, "-map", "0", "-c", "copy", "-f", "streamhash", "-hash", "sha256", "-")
    return out.decode().split()


# ---------------------------------------------------------------- playable parts

def plan_cuts(pkts: dict, video: int, target: int) -> tuple[list[int], list[float]]:
    """Choose the keyframes to cut at, as video packet numbers, and how long each part lasts."""
    frames = pkts[video]
    keys = [i for i, p in enumerate(frames) if p[2]]
    if not keys or keys[0] != 0:
        raise NotPlayable("the video does not start on a keyframe")
    starts = [frames[i][0] for i in keys]
    weight = [0] * len(keys)
    for packet_list in pkts.values():
        section = 0
        for t, size, _ in packet_list:
            while section + 1 < len(starts) and t >= starts[section + 1]:
                section += 1
            weight[section] += size + 24            # the container needs a few bytes per packet too
    cuts, begin, total = [], [starts[0]], 8192
    for i, size in enumerate(weight):
        if size + 8192 > target:
            raise NotPlayable("one stretch between keyframes is already over the limit")
        if total + size > target:
            cuts.append(keys[i])
            begin.append(starts[i])
            total = 8192
        total += size
    return cuts, [round(b - a, 6) for a, b in zip(begin, begin[1:])]


def concat(parts: list[Path], seconds: list[float], dst: Path) -> None:
    """Join parts without re-encoding. Exact part lengths keep picture and sound from drifting at the joins."""
    lines = ["ffconcat version 1.0"]
    for i, part in enumerate(parts):
        lines.append(f"file '{part.name}'")
        if i < len(seconds):
            lines.append(f"duration {seconds[i]:.6f}")
    with tempfile.TemporaryDirectory() as tmp:
        listing = Path(tmp) / "list.ffconcat"
        for part in parts:                           # plain names next to the list, whatever the real path contains
            try:
                os.link(part, Path(tmp) / part.name)
            except OSError:
                shutil.copyfile(part, Path(tmp) / part.name)
        listing.write_text("\n".join(lines) + "\n", encoding="utf-8")
        extra = ["-movflags", "+faststart"] if dst.suffix.lower() in {".mp4", ".m4v", ".mov"} else []
        run("ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-auto_convert", "0", "-i", listing, "-map", "0", "-c", "copy",
            *extra, dst)


def same_timing(a: dict, b: dict) -> bool:
    """Whether two videos run identically. The whole video may start a moment later, but nothing inside may move."""
    if a.keys() != b.keys() or any(len(a[s]) != len(b[s]) for s in a):
        return False
    moved = [y[0] - x[0] for s in a for x, y in zip(a[s], b[s])]
    return max(moved) - min(moved) <= TIMING_SLACK and abs(moved[0]) <= MAX_SHIFT


def tuned(seconds: list[float], cuts: list[int], before: list, after: list) -> list[float]:
    """Correct each part's length by how far the picture jumped at the join after it."""
    if len(before) != len(after):
        raise NotPlayable("a test join lost some frames")
    moved = [after[i][0] - before[i][0] for i in [0, *cuts]]
    return [round(s - (b - a), 6) for s, a, b in zip(seconds, moved, moved[1:])]


def split_playable(src: Path, suffix: str, work: Path, limit: int) -> tuple[list[Path], dict]:
    if suffix.lower() not in PLAYABLE:
        raise NotPlayable(f"{suffix or 'this kind of file'} is not a format that can be cut this way")
    try:
        video, pkts, want = video_stream(src), packets(src), stream_hashes(src)
        target = int(limit * 0.98)
        for _ in range(5):
            cuts, seconds = plan_cuts(pkts, video, target)
            for old in work.iterdir():
                old.unlink()
            if not cuts:
                raise NotPlayable("nothing to cut")
            run("ffmpeg", "-v", "error", "-i", src, "-map", "0", "-c", "copy", "-f", "segment",
                "-segment_frames", ",".join(map(str, cuts)), "-reset_timestamps", "1", work / f"part-%03d{suffix}")
            parts = sorted(work.iterdir())
            if max(p.stat().st_size for p in parts) <= limit:
                break
            target = int(target * 0.9)
        else:
            raise NotPlayable("the parts kept coming out over the limit")
        if len(parts) != len(cuts) + 1:
            raise NotPlayable("ffmpeg cut it in unexpected places")
        with tempfile.TemporaryDirectory() as tmp:
            joined = Path(tmp) / f"joined{suffix}"
            concat(parts, seconds, joined)
            got = packets(joined)
            if not same_timing(pkts, got):
                seconds = tuned(seconds, cuts, pkts[video], got.get(video, []))
                concat(parts, seconds, joined)
                got = packets(joined)
            if stream_hashes(joined) != want or not same_timing(pkts, got):
                raise NotPlayable("a test join did not match the original")
    except subprocess.CalledProcessError as e:
        reason = (e.stderr or b"").decode(errors="replace").strip().splitlines()
        raise NotPlayable(f"ffmpeg could not cut it ({reason[-1] if reason else 'no reason given'})") from None
    return parts, {"mode": "playable", "seconds": seconds, "streams": want}


def split_raw(src: Path, work: Path, limit: int) -> tuple[list[Path], dict]:
    for old in work.iterdir():
        old.unlink()
    parts = []
    with open(src, "rb") as f:
        while True:
            left, part = limit, work / f"piece-{len(parts):03d}.bin"
            with open(part, "wb") as out:
                while left and (block := f.read(min(MIB, left))):
                    out.write(block)
                    left -= len(block)
            if left == limit:
                part.unlink()
                return parts, {"mode": "raw"}
            parts.append(part)


# ---------------------------------------------------------------- split and join

def read_manifest(folder: Path) -> dict:
    try:
        m = json.loads((folder / MANIFEST).read_text(encoding="utf-8"))
        names = [m["name"], *(p["name"] for p in m["parts"])]
        ok = m["made_by"] == "fitvideo" and m["mode"] in ("playable", "raw") and len(names) > 1
    except (OSError, ValueError, KeyError, TypeError):
        raise FitError(f"{folder} has no readable {MANIFEST} from this tool.") from None
    # the manifest may come from someone else's repo: it must not be able to point outside its own folder
    if not ok or any(not isinstance(n, str) or n in ("", ".", "..") or any(c in n for c in "/\\:'\n\r") for n in names):
        raise FitError(f"{folder / MANIFEST} is damaged or not safe to use.")
    return m


def split(src: Path, out: Path, limit: int, name: str | None = None, say=print) -> dict:
    """Split src into the folder out. Replaces an earlier split of the same video, and nothing else."""
    name = name or src.name
    if any(c in name for c in "/\\:'\n\r"):
        raise FitError(f"{name}: rename the file without quotes or colons first.")
    if limit < 64 * 1024:
        raise FitError("The limit is too small to be useful.")
    digest = sha256(src)
    if out.exists():
        old = read_manifest(out)
        extra = {p.name for p in out.iterdir()} - {MANIFEST, *(p["name"] for p in old["parts"])}
        if extra:
            raise FitError(f"{out} also holds other files ({', '.join(sorted(extra))}), so it was left alone.")
        intact = all((out / p["name"]).is_file() and sha256(out / p["name"]) == p["sha256"] for p in old["parts"])
        if old["sha256"] == digest and intact and all(p["bytes"] <= limit for p in old["parts"]):
            return old
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".fitvideo-") as tmp:
        work = Path(tmp) / "parts"
        work.mkdir()
        try:
            parts, info = split_playable(src, Path(name).suffix, work, limit)
        except NotPlayable as why:
            say(f"{name}: {why}; using raw pieces, which only play after a join.")
            parts, info = split_raw(src, work, limit)
        manifest = {"made_by": "fitvideo", "name": name, "bytes": src.stat().st_size, "sha256": digest, **info,
                    "parts": [{"name": p.name, "bytes": p.stat().st_size, "sha256": sha256(p)} for p in parts]}
        (work / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
        if out.exists():
            shutil.rmtree(out)                       # checked above: only an earlier split of ours
        shutil.move(work, out)
    return manifest


def join(folder: Path, dst: Path | None = None, force: bool = False) -> Path:
    m = read_manifest(folder)
    dst = dst or folder.parent / m["name"]
    if dst.exists() and not force:
        raise FitError(f"{dst} already exists. Use --out for another name, or --force to replace it.")
    parts = [folder / p["name"] for p in m["parts"]]
    for path, p in zip(parts, m["parts"]):
        if not path.is_file():
            raise FitError(f"{path} is missing.")
        if sha256(path) != p["sha256"]:
            raise FitError(f"{path} is damaged: it does not match the manifest.")
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst.parent, prefix=".fitvideo-") as tmp:
        made = Path(tmp) / f"joined{Path(m['name']).suffix}"
        if m["mode"] == "raw":
            with open(made, "wb") as out:
                for path in parts:
                    with open(path, "rb") as f:
                        shutil.copyfileobj(f, out, MIB)
            good = sha256(made) == m["sha256"]
        else:
            concat(parts, m["seconds"], made)
            good = stream_hashes(made) == m["streams"]
        if not good:
            raise FitError("The joined video does not match the original, so it was not saved.")
        os.replace(made, dst)
    return dst


# ---------------------------------------------------------------- git

def git(*args, cwd=None) -> bytes:
    return run("git", *args, cwd=cwd)


def staged_videos(root: Path, limit: int) -> list[str]:
    names = git("diff", "--cached", "--name-only", "--no-renames", "--diff-filter=ACMT", "-z", cwd=root).decode().split("\0")
    return [n for n in names if n and Path(n).suffix.lower() in VIDEO
            and int(git("cat-file", "-s", f":{n}", cwd=root)) > limit]


def partial_commit() -> bool:
    """True for a commit that names paths (git commit <file>, -o, -i). Git then runs the hook on a temporary index
    called next-index-<pid>.lock, and afterwards updates the real index only for the named paths, so a swap made in
    the temporary index leaves the real index out of step with HEAD."""
    return Path(os.environ.get("GIT_INDEX_FILE", "")).name.startswith("next-index-")


def hook(limit: int) -> int:
    """Runs before each commit: swaps every staged video over the limit for its parts."""
    root = Path(git("rev-parse", "--show-toplevel").decode().strip())
    big = staged_videos(root, limit)
    if big and partial_commit():
        print(f"fitvideo: {', '.join(big)} is over the limit, and a commit that names its path would leave git's index "
              "inconsistent, so nothing was committed. Run git add on it, then commit without naming paths, for example: "
              "git commit -m \"message\"")
        return 1
    for name in big:
        with tempfile.TemporaryDirectory() as tmp:
            staged = Path(tmp) / "staged"            # the version being committed, which may not be the one on disk
            with open(staged, "wb") as f:
                subprocess.run(["git", "cat-file", "blob", f":{name}"], cwd=root, stdout=f, check=True)
            folder = root / f"{name}.parts"
            m = split(staged, folder, limit, name=Path(name).name, say=lambda s: print(f"fitvideo: {s}"))
        git("--literal-pathspecs", "add", "-A", "-f", "--", f"{name}.parts", cwd=root)
        git("--literal-pathspecs", "rm", "-q", "--cached", "-f", "--", name, cwd=root)
        print(f"fitvideo: {name} ({m['bytes'] / MIB:.0f} MiB) is committed as {len(m['parts'])} parts in {name}.parts")
    if big and subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=root).returncode == 0:
        print("fitvideo: those parts are already committed and nothing else changed, so there is nothing to commit.")
        return 1
    return 0


def install(repo: Path, mib: float) -> Path:
    try:
        path = Path(git("rev-parse", "--git-path", "hooks/pre-commit", cwd=repo).decode().strip())
    except subprocess.CalledProcessError:
        raise FitError(f"{repo} is not a git repository.") from None
    path = path if path.is_absolute() else repo / path
    if path.exists() and HOOK_MARK not in path.read_text(encoding="utf-8", errors="replace"):
        raise FitError(f"{path} already exists and is not from this tool, so it was left alone. To use both, add this "
                       f"line to it:\n{hook_command(mib)}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!/bin/sh\n{HOOK_MARK}\nexec {hook_command(mib)}\n", encoding="utf-8", newline="\n")
    path.chmod(0o755)
    return path


def hook_command(mib: float) -> str:
    here, python = Path(__file__).resolve().as_posix(), Path(sys.executable).as_posix()
    return f"{shlex.quote(python)} -X utf8 {shlex.quote(here)} hook --max-mib {mib:g}"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    size = dict(type=float, default=DEFAULT_MIB, metavar="N", help="largest file allowed, in MiB (default 50)")
    p = sub.add_parser("split", help="split a video into parts")
    p.add_argument("video", type=Path)
    p.add_argument("--out", type=Path, help="folder for the parts (default: <video>.parts)")
    p.add_argument("--max-mib", **size)
    p = sub.add_parser("join", help="rebuild a video from its parts")
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path, help="where to save it (default: next to the folder)")
    p.add_argument("--force", action="store_true", help="replace the file if it exists")
    p = sub.add_parser("install", help="split big videos automatically on every commit")
    p.add_argument("--repo", type=Path, default=Path("."))
    p.add_argument("--max-mib", **size)
    p = sub.add_parser("hook", help="what the installed hook runs")
    p.add_argument("--max-mib", **size)
    a = parser.parse_args(argv)
    try:
        if a.cmd == "split":
            if not a.video.is_file():
                raise FitError(f"{a.video} was not found.")
            limit = int(a.max_mib * MIB)
            if a.video.stat().st_size <= limit:
                print(f"{a.video.name} is already within {a.max_mib:g} MiB, so there is nothing to split.")
                return 0
            out = a.out or a.video.with_name(a.video.name + ".parts")
            m = split(a.video, out, limit)
            print(f"{len(m['parts'])} parts in {out}, largest {max(x['bytes'] for x in m['parts']) / MIB:.1f} MiB")
        elif a.cmd == "join":
            print(f"Saved {join(a.folder, a.out, a.force)}")
        elif a.cmd == "install":
            print(f"Installed {install(a.repo.resolve(), a.max_mib)}\nVideos over {a.max_mib:g} MiB will be split on commit.")
        else:
            return hook(int(a.max_mib * MIB))
    except FitError as e:
        print(f"fitvideo: {e}", file=sys.stderr)
        return 1
    except subprocess.CalledProcessError as e:
        print(f"fitvideo: {e.cmd} failed: {(e.stderr or b'').decode(errors='replace').strip()}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

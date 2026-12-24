"""Find the shots in a folder of clips and photos: where the hard cuts are, how much moves, where to crop.

Everything is measured on small frames decoded by ffmpeg, so rotation metadata is already applied and
the analysis sees the same upright picture the renderer will crop. Results are cached in
`.analysis.json` next to the footage, so a growing library is only analyzed once.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Iterator

from vlogkit.media import need_ffmpeg

VIDEO_EXT = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi", ".mts", ".m2ts", ".3gp", ".mpg", ".mpeg", ".wmv"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

CACHE_NAME = ".analysis.json"
CACHE_VERSION = 4          # raise when the measurements change, so old caches are redone
SIDE = 384                 # longer side of the frames that are measured
MAX_FPS = 30               # cuts are looked for on every frame up to this rate
SAMPLE_FPS = 8             # motion and crop position are measured this often
MIN_SHOT = 0.2             # seconds; anything shorter between two cuts is a flash, not a shot
WINDOW = 0.5               # seconds per motion value
NOISE = 8                  # change in (shadow-lifted) gray levels that is just sensor noise
EDGE = 60                  # gradient of a shadow-lifted gray picture that reads as a visible edge
CENTER_PRIOR = 0.45        # how much a crop at the very edge is marked down against a centered one


@dataclass
class Shot:
    path: str              # absolute path of the source file
    start: float           # seconds inside the source; a shot never spans a hard cut
    end: float             # images: 0.0 .. 3600.0
    motion: list[float]    # one value per 0.5 s from `start`, 0..1 (images: [0.0])
    focus: float           # 0..1 position of the best 9:16 crop: x = (iw - ow) * focus
    is_image: bool
    fps: float             # source frame rate (images: 30.0)
    hdr: bool              # PQ or HLG transfer, needs tonemapping
    bt601: bool            # tagged BT.601; otherwise treat as BT.709
    blown: list[float] = field(default_factory=list)   # per window like `motion`: share of the picture burnt out to white
    detail: list[float] = field(default_factory=list)  # per window: share with visible edges; near 0 is dull or black


# --------------------------------------------------------------------------- ffmpeg
def literal_name(path: str | Path) -> list[str]:
    """Input flags so that ffmpeg takes a photo called `shot %d.jpg` as that file, not as a numbered sequence."""
    name = Path(path)
    return ["-f", "image2", "-pattern_type", "none"] if "%" in name.name and name.suffix.lower() in IMAGE_EXT else []


def _probe(path: Path) -> dict:
    """Upright size, frame rate and color tags of the first video stream."""
    result = subprocess.run(
        ["ffprobe", "-v", "error", *literal_name(path), "-select_streams", "v:0", "-show_streams", "-of", "json",
         str(path)],
        capture_output=True, encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL,
    )
    if result.returncode != 0:
        raise RuntimeError((result.stderr.strip().splitlines() or ["ffprobe failed"])[-1])
    streams = json.loads(result.stdout).get("streams")
    if not streams or not streams[0].get("width") or not streams[0].get("height"):
        raise RuntimeError("no picture in this file")
    stream = streams[0]
    width, height = stream["width"], stream["height"]
    rotation = next((d["rotation"] for d in stream.get("side_data_list", []) if "rotation" in d),
                    stream.get("tags", {}).get("rotate", 0))
    if round(float(rotation)) % 180 == 90:
        width, height = height, width
    fps = Fraction(30)
    for key in ("avg_frame_rate", "r_frame_rate"):
        top, _, bottom = stream.get(key, "0/0").partition("/")
        if int(top) and int(bottom or 1) and 0 < Fraction(int(top), int(bottom or 1)) <= 1000:
            fps = Fraction(int(top), int(bottom or 1))
            break
    matrix = stream.get("color_space", "unknown")
    if matrix == "unknown":
        matrix = stream.get("color_primaries", "unknown")
    return {
        "width": width,
        "height": height,
        "fps": fps,
        "hdr": stream.get("color_transfer") in ("smpte2084", "arib-std-b67"),
        "bt601": matrix in ("bt470bg", "smpte170m"),
    }


def _decode(path: Path, rate: Fraction, width: int, height: int) -> Iterator:
    """Every frame at `rate` as a small BGR array; frame i is the picture at i / rate seconds."""
    import numpy as np

    size = width * height * 3
    with tempfile.TemporaryFile() as errors:       # a pipe could fill up and stall a damaged file
        process = subprocess.Popen(
            ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-map", "0:v:0",
             "-vf", f"fps={rate.numerator}/{rate.denominator}:start_time=0,scale={width}:{height}:flags=area",
             "-pix_fmt", "bgr24", "-f", "rawvideo", "-"],
            stdout=subprocess.PIPE, stderr=errors, stdin=subprocess.DEVNULL,
        )
        count = 0
        try:
            while len(data := process.stdout.read(size)) == size:
                count += 1
                yield np.frombuffer(data, np.uint8).reshape(height, width, 3)
        finally:
            process.stdout.close()
            process.kill()                          # does nothing if it already finished
            process.wait()
        if not count:
            errors.seek(0)
            lines = errors.read().decode("utf-8", "replace").strip().splitlines()
            raise RuntimeError(lines[-1] if lines else "no frames could be decoded")


# --------------------------------------------------------------------------- measuring one frame
def _columns(values, keep_above: float):
    """How much of what stands out in a map falls in each column, favoring the middle rows."""
    import numpy as np

    height = values.shape[0]
    rows = 0.35 + 0.65 * np.sin(np.pi * (np.arange(height, dtype=np.float32) + 0.5) / height)
    return rows @ np.maximum(values - keep_above * values.mean(), 0)


def _signature(frame):
    """Image-signature saliency (Hou et al. 2012): small things that differ from their surroundings."""
    import cv2
    import numpy as np

    height, width = frame.shape[:2]
    small = cv2.resize(frame, (64, max(2, round(32 * height / width) * 2)), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    energy = sum(cv2.idct(np.sign(cv2.dct(lab[..., c]))) ** 2 for c in range(3))
    return cv2.resize(cv2.GaussianBlur(energy, (0, 0), 2.5), (width, height))


def _measure(frame, previous) -> tuple[dict, object]:
    """Column profiles of one frame, and its gray picture to compare the next one with."""
    import cv2
    import numpy as np

    # Square-root gray lifts the shadows, so a dark subject counts as much as a bright doorway.
    gray = np.sqrt(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32) * 255)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    edge = cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    sample: dict = {"blown": (cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) > 200).mean(axis=0),     # per column
                    "edges": (edge > EDGE).mean(axis=0)}
    if previous is not None:
        change = cv2.absdiff(gray, previous)
        sample["change"] = float(change.mean())
        sample["moving"] = float((change > NOISE).mean())
        sample["motion"] = _columns(np.maximum(change - NOISE, 0), 0.0)
    if frame.shape[1] >= frame.shape[0]:           # portrait frames are not cropped sideways
        lab = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
        chroma = cv2.magnitude(lab[..., 1] - 128, lab[..., 2] - 128)
        detail = np.minimum(edge, np.percentile(edge, 98))
        sample["saturation"] = float(chroma.mean())
        sample["color"] = _columns(chroma, 1.5)
        sample["detail"] = _columns(detail, 1.0)
        sample["signature"] = _columns(_signature(frame), 1.0)
    return sample, gray


def _focus(samples: list[dict], width: int, height: int) -> float:
    """Where the 9:16 window keeps the most of what matters, as ffmpeg's (iw-ow)*focus."""
    import numpy as np

    crop = round(height * 9 / 16)
    if height > width or crop >= width or not samples:
        return 0.5
    moving = [s["moving"] for s in samples if "moving" in s]
    moving = sum(moving) / len(moving) if moving else 0.0
    weights = {
        "color": 0.45 * min(1.0, sum(s["saturation"] for s in samples) / len(samples) / 6),
        "detail": 0.5,
        "signature": 0.2,
        # Movement in one place is a subject; when most of the picture changes it is the camera.
        "motion": 0.3 * min(1.0, moving / 0.005) * max(0.0, 1 - moving / 0.25),
    }
    importance = np.zeros(width)
    for name, weight in weights.items():
        profiles = [s[name] for s in samples if name in s]
        total = np.sum(profiles, axis=0) if profiles else 0
        if np.sum(total) > 1e-6:
            importance += weight * total / np.sum(total)
    if not importance.any():
        return 0.5
    taper = 0.4 + 0.6 * np.cos(np.linspace(-1, 1, crop) * np.pi / 2)    # the subject belongs mid-window
    score = np.convolve(importance, taper, "valid")
    position = np.linspace(0, 1, len(score))
    score *= 1 - CENTER_PRIOR * (2 * position - 1) ** 2
    return round(float(position[score.argmax()]), 3)


# --------------------------------------------------------------------------- files
def _fit(width: int, height: int) -> tuple[int, int]:
    scale = SIDE / max(width, height)
    return max(2, round(width * scale / 2) * 2), max(2, round(height * scale / 2) * 2)


def _video_shots(path: Path) -> list[Shot]:
    from scenedetect import FrameTimecode
    from scenedetect.detectors import AdaptiveDetector

    info = _probe(path)
    rate = min(info["fps"], Fraction(MAX_FPS))
    fps = float(rate)
    width, height = _fit(info["width"], info["height"])
    step = max(1, round(fps / SAMPLE_FPS))
    detector = AdaptiveDetector(min_scene_len=1)    # every cut counts; flashes are dropped below
    cuts, samples, previous, count = [], [], None, 0
    for index, frame in enumerate(_decode(path, rate, width, height)):
        cuts += detector.process_frame(FrameTimecode(index, fps=fps), frame)
        if index % step == 0:
            sample, previous = _measure(frame, previous)
            samples.append((index, sample))
        count = index + 1
    cuts += detector.post_process(FrameTimecode(count, fps=fps))

    edges = [0, *sorted({c.frame_num for c in cuts if 0 < c.frame_num < count}), count]
    shots = []
    for first, last in zip(edges, edges[1:]):       # frames first .. last-1
        start = math.floor(first / fps * 1000) / 1000
        # Stop half a frame short of a cut, so no rounding can let the next scene's first frame in.
        end = math.floor((last - (0.5 if last < count else 0)) / fps * 1000) / 1000
        if end - start < MIN_SHOT:                  # too short to cut from, even as a whole file
            continue
        inside = [(i, s) for i, s in samples if first <= i < last]
        focus = _focus([s for _, s in inside], width, height)
        crop = min(width, round(height * 9 / 16))           # glare only counts where the 9:16 window will be
        left = round((width - crop) * focus)
        if inside:                                  # its first change was measured against the last shot
            inside[0] = (inside[0][0], {k: v for k, v in inside[0][1].items() if k not in ("change", "moving", "motion")})
        windows: list[list[float]] = [[] for _ in range(max(1, math.ceil((end - start) / WINDOW - 1e-6)))]
        for (before, _), (index, sample) in zip(inside, inside[1:]):
            at = (before + index) / 2 / fps - start
            windows[min(len(windows) - 1, int(at / WINDOW))].append(sample["change"])
        def per_window(key: str) -> list[float]:
            found: list[list[float]] = [[] for _ in windows]
            for index, sample in inside:
                at = min(len(found) - 1, int((index / fps - start) / WINDOW))
                found[at].append(float(sample[key][left:left + crop].mean()))
            out, share = [], 0.0
            for values in found:                    # a window with no sample keeps the one before it
                share = sum(values) / len(values) if values else share
                out.append(round(share, 3))
            return out

        motion, level = [], 0.0
        for changes in windows:
            if changes:                             # a sliver at the end keeps the level before it
                level = 1 - math.exp(-max(sum(changes) / len(changes) - 0.5, 0) / 12)
            motion.append(round(level, 3))
        shots.append(Shot(
            path=str(path), start=start, end=end, motion=motion,
            focus=focus,
            is_image=False, fps=round(float(info["fps"]), 3), hdr=info["hdr"], bt601=info["bt601"],
            blown=per_window("blown"), detail=per_window("edges"),
        ))
    return shots


def _image_shot(path: Path) -> list[Shot]:
    import cv2
    import numpy as np

    info = _probe(path)
    result = subprocess.run(                        # through ffmpeg, so EXIF rotation matches the render
        ["ffmpeg", "-nostdin", "-v", "error", *literal_name(path), "-i", str(path), "-frames:v", "1",
         "-vf", f"scale={SIDE}:{SIDE}:force_original_aspect_ratio=decrease:flags=area",
         "-f", "image2pipe", "-c:v", "png", "-"],
        capture_output=True, stdin=subprocess.DEVNULL,
    )
    frame = cv2.imdecode(np.frombuffer(result.stdout, np.uint8), cv2.IMREAD_COLOR) if result.stdout else None
    if frame is None:
        lines = result.stderr.decode("utf-8", "replace").strip().splitlines()
        raise RuntimeError(lines[-1] if lines else "not a readable picture")
    sample, _ = _measure(frame, None)
    height, width = frame.shape[:2]
    focus = _focus([sample], width, height)
    crop = min(width, round(height * 9 / 16))
    left = round((width - crop) * focus)
    return [Shot(
        path=str(path), start=0.0, end=3600.0, motion=[0.0], focus=focus,
        is_image=True, fps=30.0, hdr=info["hdr"], bt601=info["bt601"],
        detail=[round(float(sample["edges"][left:left + crop].mean()), 3)],
    )]


def _analyze(path: Path) -> tuple[list[Shot], str]:
    try:
        return (_image_shot if path.suffix.lower() in IMAGE_EXT else _video_shots)(path), ""
    except Exception as exc:                        # one bad file must not stop the whole library
        return [], str(exc) or type(exc).__name__


def _collect(items: list[Path], say) -> list[Path]:
    files: list[Path] = []
    for item in items:
        root = Path(os.path.abspath(os.path.expanduser(item)))
        if root.is_dir():
            for folder, subfolders, names in os.walk(root):
                subfolders[:] = sorted(d for d in subfolders if not d.startswith("."))
                for name in sorted(names):
                    suffix = os.path.splitext(name)[1].lower()
                    if name.startswith("."):
                        continue
                    if suffix in VIDEO_EXT | IMAGE_EXT:
                        files.append(Path(folder) / name)
                    elif suffix in (".heic", ".heif"):
                        say(f"skipped {name}: HEIC photos are not supported, export it as JPEG")
        elif root.suffix.lower() in VIDEO_EXT | IMAGE_EXT and root.is_file():
            files.append(root)
        else:
            say(f"skipped {root}: {'not a video or photo' if root.exists() else 'not found'}")
    return _distinct(list(dict.fromkeys(files)), say)


def _fingerprint(path: Path) -> tuple:
    """Enough of a file to tell that two are copies of one another."""
    size = path.stat().st_size
    with path.open("rb") as f:
        head = f.read(1 << 16)
        f.seek(max(0, size - (1 << 16)))
        return size, hashlib.sha1(head + f.read()).hexdigest()


def _distinct(files: list[Path], say) -> list[Path]:
    """One of each video: a copy under another name would otherwise count as new footage."""
    seen: dict[tuple, Path] = {}
    out = []
    for path in files:
        try:
            mark = _fingerprint(path)
        except OSError:
            out.append(path)                        # the analysis will say what is wrong with it
            continue
        if mark in seen:
            say(f"skipped {path.name}: the same file as {seen[mark].name}")
        else:
            seen[mark] = path
            out.append(path)
    return out


def _load_cache(folder: Path) -> dict:
    try:
        data = json.loads((folder / CACHE_NAME).read_text(encoding="utf-8"))
        return dict(data["files"]) if data["version"] == CACHE_VERSION else {}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def _save_cache(folder: Path, entries: dict, say) -> None:
    entries = {name: entry for name, entry in entries.items() if (folder / name).exists()}
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=folder, prefix=".analysis-", delete=False) as tmp:
            json.dump({"version": CACHE_VERSION, "files": entries}, tmp)
        os.replace(tmp.name, folder / CACHE_NAME)
    except OSError as exc:
        say(f"could not save the analysis cache in {folder}: {exc}")


def scan(source: Path | list[Path], *, say=print) -> list[Shot]:
    """Every shot in a folder (searched recursively) or in a list of files and folders."""
    need_ffmpeg()
    try:
        import cv2          # noqa: F401
        import numpy        # noqa: F401
        import scenedetect  # noqa: F401
    except ImportError as exc:
        raise SystemExit(f"\nSetup problem: {exc}. Run: pip install numpy opencv-python 'scenedetect>=0.7'\n") from exc

    items = [source] if isinstance(source, (str, os.PathLike)) else list(source)
    files = _collect(items, say)
    caches = {folder: _load_cache(folder) for folder in {path.parent for path in files}}
    found: dict[Path, list[Shot]] = {}
    new: list[tuple[Path, dict]] = []
    for path in files:
        try:
            stat = path.stat()
        except OSError as exc:
            say(f"skipped {path.name}: {exc.strerror}")
            continue
        key = {"size": stat.st_size, "mtime": int(stat.st_mtime)}
        entry = caches[path.parent].get(path.name)
        try:
            if entry and all(entry[k] == v for k, v in key.items()):
                found[path] = [Shot(path=str(path), **shot) for shot in entry["shots"]]
                continue
        except (KeyError, TypeError):
            pass                                    # a damaged entry is simply measured again
        new.append((path, key))

    if new:
        say(f"analyzing {len(new)} new file(s)...")
    changed: set[Path] = set()
    pool = ThreadPoolExecutor(max_workers=max(1, min(4, (os.cpu_count() or 2) // 2)))
    try:
        for (path, key), (shots, error) in zip(new, pool.map(_analyze, [path for path, _ in new])):
            if error:
                say(f"skipped {path.name}: {error}")
                continue
            found[path] = shots
            saved = [{k: v for k, v in asdict(shot).items() if k != "path"} for shot in shots]
            caches[path.parent][path.name] = {**key, "shots": saved}
            changed.add(path.parent)
            say(f"  {path.name}: {len(shots)} shot(s)")
    finally:                                        # keep what was measured even after Ctrl-C
        pool.shutdown(cancel_futures=True)
        for folder in changed:
            _save_cache(folder, caches[folder], say)

    result = [shot for path in files for shot in found.get(path, [])]
    if not result:
        raise SystemExit(
            f"\nNo usable video or photo found in {', '.join(str(item) for item in items)}.\n"
            f"Supported: {' '.join(sorted(VIDEO_EXT | IMAGE_EXT))}\n"
        )
    return result

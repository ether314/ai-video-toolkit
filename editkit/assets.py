"""3D titles and looping backgrounds, rendered by Blender (see blender_assets.py).

This side runs in normal Python: it finds a Blender, asks it for frames, then adds the glow to titles
(opencv) and encodes backgrounds with bloom (ffmpeg). Finished assets are kept and reused until one of
their settings, or this code, changes.

Blender can be the `bpy` module (`pip install bpy`) or the Blender app, found on PATH or through the
BLENDER environment variable.
"""
from __future__ import annotations

import collections
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from vlogkit.media import need_ffmpeg, run

BACKGROUNDS = ("grid", "tunnel", "baubles")

SCRIPT = Path(__file__).resolve().with_name("blender_assets.py")
TITLE_RENDER_WIDTH = 720            # titles are drawn at most this wide; the edit renderer scales them
BACKGROUND_SIZE = (1080, 1920)      # size of a background video
BACKGROUND_RENDER = (720, 1280)     # what Blender draws before it is scaled up

EMOJI = re.compile("[\U0001F000-\U0001FAFF\U000E0000-\U000E007F\u200d\u20e3\ufe00-\ufe0f"
                   "\u2300-\u23ff\u2600-\u27bf\u2b00-\u2bff]+")
_WINDOWS_FONTS = os.environ.get("WINDIR", "C:/Windows").replace("\\", "/") + "/Fonts"
TITLE_FONTS = (                     # heavy display faces, the first one that exists is used
    "/usr/share/fonts/opentype/inter/InterDisplay-BlackItalic.otf",
    "/usr/share/fonts/opentype/inter/Inter-BlackItalic.otf",
    f"{_WINDOWS_FONTS}/impact.ttf",
    f"{_WINDOWS_FONTS}/ariblk.ttf",
    "/System/Library/Fonts/Supplemental/Impact.ttf",
    "/System/Library/Fonts/Supplemental/Arial Black.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-BoldOblique.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-BoldItalic.ttf",
)


# --------------------------------------------------------------------------- finding Blender
def _executable(value: str) -> str | None:
    """A Blender program from a path or a command name (a macOS .app folder works too)."""
    path = Path(value).expanduser()
    if path.suffix.lower() == ".app":
        path = path / "Contents" / "MacOS" / "Blender"
    if path.is_file():
        return str(path.resolve())
    return shutil.which(value)


def _installed() -> str | None:
    """Where the installers put Blender when it is not on PATH."""
    places = [Path("/Applications/Blender.app/Contents/MacOS/Blender")]
    programs = os.environ.get("ProgramFiles")
    if programs:
        found = Path(programs, "Blender Foundation").glob("Blender*/blender.exe")

        def version(path: Path) -> list[int]:
            return [int(n) for n in re.findall(r"\d+", path.parent.name)]

        places += sorted(found, key=version, reverse=True)
    return next((str(p) for p in places if p.is_file()), None)


def _has_bpy() -> bool:
    try:
        return importlib.util.find_spec("bpy") is not None
    except (ImportError, ValueError):
        return False


def _app_command(executable: str) -> list[str]:
    return [executable, "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(SCRIPT), "--"]


def find_blender() -> list[str]:
    """The command that runs blender_assets.py; add the job file to the end of it."""
    configured = os.environ.get("BLENDER", "").strip().strip('"')
    if configured:
        executable = _executable(configured)
        if not executable:
            raise SystemExit(f"\nSetup problem: BLENDER is set to {configured!r}, which is not a program. "
                             "Point it at the Blender executable, or unset it.\n")
        return _app_command(executable)
    if _has_bpy():
        # -P keeps editkit/ off the import path, so no module there can hide a standard one
        safe = ["-P"] if sys.version_info >= (3, 11) else []
        return [sys.executable, *safe, str(SCRIPT), "--"]
    executable = shutil.which("blender") or _installed()
    if executable:
        return _app_command(executable)
    raise SystemExit("\nSetup problem: 3D assets need Blender, and none was found. Either `pip install bpy` "
                     "(it needs the Python version bpy was built for), or install the Blender app "
                     "(https://www.blender.org) and put `blender` on PATH or set BLENDER to its full path.\n")


def _blender(spec: dict, say) -> None:
    """Render the frames described by `spec` into spec["out"]."""
    command = find_blender()
    with tempfile.TemporaryDirectory() as scratch:
        job = Path(scratch) / "spec.json"
        job.write_text(json.dumps(spec), encoding="utf-8")
        tail: collections.deque[str] = collections.deque(maxlen=60)
        quarter = 0
        process = subprocess.Popen([*command, str(job)], cwd=scratch, stdin=subprocess.DEVNULL,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, encoding="utf-8", errors="replace")
        try:
            for line in process.stdout:
                progress = re.match(r"EDITKIT frame (\d+)/(\d+)", line)
                if progress:
                    done, total = int(progress[1]), int(progress[2])
                    if done * 4 // total > quarter:
                        quarter = done * 4 // total
                        say(f"  blender: frame {done}/{total}")
                    continue
                tail.append(line)
                if line.startswith("EDITKIT note:"):
                    say("  " + line.strip())
            code = process.wait()
        except BaseException:
            process.kill()
            process.wait()
            raise
        finally:
            process.stdout.close()
    missing = [i for i in range(spec["frames"]) if not (Path(spec["out"]) / f"frame_{i + 1:04d}.png").is_file()]
    if code != 0 or missing:
        raise RuntimeError(f"Blender could not render the {spec['kind']} (exit code {code}):\n{''.join(tail)[-2000:]}")


# --------------------------------------------------------------------------- reuse
def _key(**settings) -> dict:
    code = hashlib.sha256(SCRIPT.read_bytes() + Path(__file__).read_bytes()).hexdigest()[:16]
    return json.loads(json.dumps({**settings, "code": code}, default=str))


def _fresh(sidecar: Path, key: dict, outputs: list[Path]) -> bool:
    try:
        saved = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return saved == key and all(p.is_file() and p.stat().st_size > 0 for p in outputs)


# --------------------------------------------------------------------------- checks
def parse_color(value: str) -> str:
    if not re.fullmatch(r"#?[0-9a-fA-F]{6}", str(value)):
        raise ValueError(f"color must look like #ff2d95, not {value!r}")
    return "#" + str(value).lstrip("#").lower()


def _frame_count(seconds: float, fps: int, samples: int) -> int:
    if not seconds > 0 or not fps > 0:
        raise ValueError("seconds and fps must be more than zero")
    if samples < 1:
        raise ValueError("samples must be at least 1")
    return max(1, round(seconds * fps))


def _title_font(font: Path | None) -> str | None:
    if font is not None:
        if not Path(font).is_file():
            raise FileNotFoundError(f"font not found: {font}")
        return str(Path(font).resolve())
    for candidate in (os.environ.get("EDIT_FONT"), *TITLE_FONTS):
        if candidate and Path(candidate).is_file():
            return str(Path(candidate).resolve())
    return None         # Blender's built-in font


# --------------------------------------------------------------------------- title glow
def _blur(cv2, image, sigma: float):
    """Gaussian blur; wide ones are done on a smaller copy, which looks the same and is far quicker."""
    shrink = max(1, int(sigma // 3))
    if shrink == 1:
        return cv2.GaussianBlur(image, (0, 0), max(sigma, 0.1))
    h, w = image.shape[:2]
    small = cv2.resize(image, (max(1, w // shrink), max(1, h // shrink)), interpolation=cv2.INTER_AREA)
    return cv2.resize(cv2.GaussianBlur(small, (0, 0), sigma / shrink), (w, h), interpolation=cv2.INTER_LINEAR)


def _glow(cv2, np, image, accent: str, *, impact: float = 0.0, zoom: float = 0.0):
    """Finish one BGRA frame: speed trail and color split on the slam, bloom, neon halo, soft shadow."""
    h, w = image.shape[:2]
    alpha = image[:, :, 3].astype(np.float32) / 255
    paint = image[:, :, :3].astype(np.float32) / 255 * alpha[:, :, None]      # premultiplied by alpha
    ys, xs = np.nonzero(image[:, :, 3] > 8)
    if not len(ys):
        return image

    if zoom > 0.01:             # ghost copies rushing in from outside, behind the letters
        center = (float(xs.min() + xs.max()) / 2, float(ys.min() + ys.max()) / 2)
        trail, cover = np.zeros_like(paint), np.zeros_like(alpha)
        steps = 6
        for k in range(1, steps + 1):
            matrix = cv2.getRotationMatrix2D(center, 0, 1 + zoom * 1.6 * k / steps)
            fade = 0.55 * (1 - (k - 1) / steps) / 2.2
            trail += cv2.warpAffine(paint, matrix, (w, h)) * fade
            cover += cv2.warpAffine(alpha, matrix, (w, h)) * fade
        cover = np.clip(cover, 0, 1)
        paint = paint + np.minimum(trail, cover[:, :, None]) * (1 - alpha[:, :, None])
        alpha = alpha + cover * (1 - alpha)

    shift = int(round(w * 0.014 * impact))
    if shift:                   # red one way, blue the other
        apart = [np.roll(alpha, -shift, axis=1), alpha, np.roll(alpha, shift, axis=1)]     # B, G, R
        paint = np.dstack([np.roll(paint[:, :, 0], -shift, axis=1), paint[:, :, 1], np.roll(paint[:, :, 2], shift, axis=1)])
        alpha = np.maximum.reduce(apart)

    bright = np.clip((paint - 0.72) / 0.28, 0, 1)
    paint = 1 - (1 - paint) * (1 - 0.42 * _blur(cv2, bright, w * 0.008))
    alpha = np.clip(np.maximum(alpha, paint.max(axis=2)), 0, 1)

    tint = np.array([int(accent[i:i + 2], 16) / 255 for i in (5, 3, 1)], np.float32)      # BGR
    near, wide = _blur(cv2, alpha, w * 0.009), _blur(cv2, alpha, w * 0.036)
    halo = 1 - (1 - 0.70 * near) * (1 - 0.75 * wide)
    halo = np.clip(halo * (1 + 0.7 * impact), 0, 0.92)
    drop = np.roll(alpha, max(1, round(h * 0.006)), axis=0)
    shadow = np.clip(_blur(cv2, drop, w * 0.022) * 0.85, 0, 0.6)

    below = 1 - alpha
    paint = paint + tint[None, None, :] * (halo * below)[:, :, None]
    alpha = alpha + (halo + shadow * (1 - halo)) * below

    straight = np.clip(paint / np.maximum(alpha, 1 / 255)[:, :, None], 0, 1)
    out = np.dstack([straight, np.clip(alpha, 0, 1)])
    out = (out * 255 + 0.5).astype(np.uint8)
    out[out[:, :, 3] == 0] = 0
    return out


# --------------------------------------------------------------------------- assets
def title(text: str, out_dir: Path, *, color: str = "#ff2d95", seconds: float = 1.5, fps: int = 30,
          size: tuple[int, int] = (1080, 1920), font: Path | None = None, samples: int = 16, say=print) -> Path:
    """Chrome-and-neon 3D lettering that slams in, then drifts: RGBA frames out_dir/frame_0001.png onward.

    The frames are on a transparent background with the shape of `size`, but may be smaller than it;
    scale them to fit and hold the last one. A newline in `text` forces the line break. Emoji are left
    out (they cannot be extruded); for scripts the default font lacks, pass a `font` that has them.
    """
    plain = EMOJI.sub("", str(text))
    if plain != str(text):
        say("  note: emoji are left out of 3D titles")
    lines = [" ".join(line.split()) for line in plain.upper().split("\n")]
    text = "\n".join(line for line in lines if line)
    if not text:
        raise ValueError("the title text is empty")
    color = parse_color(color)
    count = _frame_count(seconds, fps, samples)
    if len(size) != 2 or min(size) < 16:
        raise ValueError(f"size must be (width, height) of at least 16 pixels, not {size!r}")
    width = min(int(size[0]), TITLE_RENDER_WIDTH) // 2 * 2
    height = round(width * size[1] / size[0] / 2) * 2
    face = _title_font(font)

    out_dir = Path(out_dir)
    frames = [out_dir / f"frame_{i + 1:04d}.png" for i in range(count)]
    sidecar = out_dir / "asset.json"
    stamp = [Path(face).stat().st_size, Path(face).stat().st_mtime_ns] if face else None
    key = _key(kind="title", text=text, color=color, frames=count, fps=fps, width=width, height=height,
               font=face, font_stamp=stamp, samples=samples)
    if _fresh(sidecar, key, frames):
        return out_dir

    try:
        import cv2
        import numpy as np
    except ImportError:
        cv2 = np = None
        say("  note: install numpy and opencv-python to give 3D titles their glow")
    out_dir.mkdir(parents=True, exist_ok=True)
    sidecar.unlink(missing_ok=True)
    for old in out_dir.glob("frame_*.png"):
        if re.fullmatch(r"frame_\d{4,}\.png", old.name):
            old.unlink()

    say(f"Rendering the 3D title {text!r}: {count} frames at {width}x{height}")
    with tempfile.TemporaryDirectory() as scratch:
        _blender({"kind": "title", "out": scratch, "text": text, "color": color, "font": face, "width": width,
                  "height": height, "fps": fps, "seconds": count / fps, "frames": count, "samples": samples}, say)
        raw = [Path(scratch) / frame.name for frame in frames]
        motion = json.loads((Path(scratch) / "meta.json").read_text(encoding="utf-8"))
        for source, dest, move in zip(raw, frames, motion):
            if cv2 is None:
                shutil.copyfile(source, dest)
                continue
            image = cv2.imdecode(np.fromfile(source, np.uint8), cv2.IMREAD_UNCHANGED)      # any path, even on Windows
            done, data = cv2.imencode(".png", _glow(cv2, np, image, color, **move))
            if not done:
                raise RuntimeError(f"could not write {dest}")
            data.tofile(dest)
    if cv2 is not None:         # without the glow the frames are not kept as finished
        sidecar.write_text(json.dumps(key), encoding="utf-8")
    return out_dir


def _bloom(width: int, height: int) -> str:
    """ffmpeg filters: scale up, then let the bright neon bleed into its surroundings (tight and wide)."""
    curve = "'clip((val-70)*1.3,0,255)'"                 # only the bright neon bleeds, not the dark sky
    bright = f"lutrgb=r={curve}:g={curve}:b={curve}"
    return (
        f"[0:v]scale={width}:{height}:flags=lanczos,format=gbrp,split=3[base][near][wide];"
        f"[near]{bright},gblur=sigma={width * 0.006:.2f}[tight];"
        f"[wide]{bright},scale={max(2, width // 8)}:{max(2, height // 8)}:flags=area,"
        f"gblur=sigma={max(0.5, width * 0.004):.2f},scale={width}:{height}:flags=bicubic,format=gbrp[soft];"
        f"[base][tight]blend=all_mode=screen:all_opacity=0.55[lit];"
        f"[lit][soft]blend=all_mode=screen:all_opacity=0.55,"
        f"scale=out_color_matrix=bt709:out_range=tv,format=yuv420p[v]"
    )


def background(kind: str, out: Path, *, seconds: float = 4.0, fps: int = 30, color: str = "#ff2d95",
               samples: int = 8, say=print) -> Path:
    """A 9:16 video that loops without a seam, to use as footage. `kind` is one of BACKGROUNDS.

    "grid" and "tunnel" are neon in `color`; "baubles" is a Christmas scene that keeps its own colors.
    """
    if kind not in BACKGROUNDS:
        raise ValueError(f"unknown background {kind!r}; choose from: {', '.join(BACKGROUNDS)}")
    color = parse_color(color)
    count = _frame_count(seconds, fps, samples)
    out = Path(out).resolve()
    sidecar = out.with_name(out.name + ".json")
    key = _key(kind=kind, color=color, frames=count, fps=fps, samples=samples,
               size=BACKGROUND_SIZE, render=BACKGROUND_RENDER)
    if _fresh(sidecar, key, [out]):
        return out

    need_ffmpeg()
    out.parent.mkdir(parents=True, exist_ok=True)
    sidecar.unlink(missing_ok=True)
    width, height = BACKGROUND_RENDER
    say(f"Rendering the {kind} background: {count} frames at {width}x{height}")
    part = out.with_name(f".{out.stem}.part.mp4")
    try:
        with tempfile.TemporaryDirectory() as scratch:
            _blender({"kind": kind, "out": scratch, "color": color, "width": width, "height": height,
                      "fps": fps, "seconds": count / fps, "frames": count, "samples": samples}, say)
            run(["-framerate", str(fps), "-i", "frame_%04d.png", "-filter_complex", _bloom(*BACKGROUND_SIZE),
                 "-map", "[v]", "-c:v", "libx264", "-preset", os.environ.get("VLOG_X264_PRESET", "medium"),
                 "-crf", "17", "-profile:v", "high", "-g", str(fps),
                 "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                 "-an", "-movflags", "+faststart", str(part)], cwd=Path(scratch))
        os.replace(part, out)
    finally:
        part.unlink(missing_ok=True)
    sidecar.write_text(json.dumps(key), encoding="utf-8")
    return out

"""Draws a plan.

Every shot is rendered on its own and cached, so after a change only the shots that differ are drawn again.
The shots are then joined without re-encoding and the song is laid under them.
ffmpeg decodes and encodes; the effects in between are OpenCV (effects.py).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from editkit import effects
from editkit.footage import literal_name
from editkit.plan import source_times
from vlogkit.media import need_ffmpeg, run

VERSION = 3                  # raise when the picture code changes, so cached shots are redrawn


@dataclass(frozen=True)
class Profile:
    name: str
    width: int
    height: int
    head: float              # decode this much larger than the output, so zooming in stays sharp
    preset: str
    crf: int
    maxrate: str             # film grain would otherwise cost far more bits than TikTok keeps


FINAL = Profile("final", 1080, 1920, 1.2, "fast", 20, "12M")
DRAFT = Profile("draft", 540, 960, 1.1, "veryfast", 25, "5M")

_HDR_TO_SDR = ("zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=tonemap=hable:desat=0,"
               "zscale=t=bt709:m=bt709:r=tv,format=yuv420p")


class FrameStream:
    """Decoded frames of one stretch of a clip, read forward with a short memory."""

    def __init__(self, args: list[str], width: int, height: int, name: str = "a clip"):
        self.width, self.height, self.name = width, height, name
        self.errors = tempfile.TemporaryFile()
        self.process = subprocess.Popen(["ffmpeg", "-v", "error", "-nostdin", *args, "-f", "rawvideo", "-"],
                                        stdout=subprocess.PIPE, stderr=self.errors)
        self.kept: dict[int, np.ndarray] = {}
        self.count = 0
        self.ended = False

    def get(self, index: int) -> np.ndarray:
        size = self.width * self.height * 3
        while index >= self.count and not self.ended:
            data = self.process.stdout.read(size)
            if len(data) < size:
                self.ended = True
                break
            self.kept[self.count] = np.frombuffer(data, np.uint8).reshape(self.height, self.width, 3)
            self.kept.pop(self.count - 16, None)
            self.count += 1
        if not self.count:
            self.errors.seek(0)
            raise RuntimeError(f"no frames could be read from {self.name}: "
                               f"{self.errors.read().decode(errors='replace').strip()[-400:]}")
        return self.kept[min(max(index, min(self.kept)), self.count - 1)]

    def close(self) -> None:
        self.process.kill()
        self.process.stdout.close()
        self.process.wait()
        self.errors.close()


def _even(value: float) -> int:
    return int(round(value / 2)) * 2


def _read_picture(path: Path) -> np.ndarray:
    """cv2.imread that also works on Windows when the path is not plain ASCII."""
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)


def _decoder(shot: dict, seconds: float, rate: float, width: int, height: int) -> FrameStream:
    # start_time=0 repeats the picture on screen when a variable-rate clip holds one past the seek point
    chain = [] if shot.get("image") else [f"fps={rate:.3f}:start_time=0"]
    if shot.get("hdr"):
        chain.append(_HDR_TO_SDR)
    matrix = "bt601" if shot.get("bt601") or shot.get("image") else "bt709"
    chain += [f"crop=w='min(iw,ih*9/16)':h='min(ih,iw*16/9)':x='(iw-ow)*{float(shot.get('focus', 0.5)):.3f}':y='(ih-oh)/2'",
              f"scale={width}:{height}:flags=bicubic:in_color_matrix={matrix}", "format=bgr24"]
    if shot.get("image"):
        source = [*literal_name(shot["clip"]), "-loop", "1", "-framerate", f"{rate:.3f}", "-i", shot["clip"]]
    else:
        source = ["-noaccurate_seek", "-ss", f"{shot['in']:.3f}", "-i", shot["clip"]]
    return FrameStream([*source, "-t", f"{seconds:.3f}", "-an", "-vf", ",".join(chain)], width, height,
                       Path(shot["clip"]).name)


def _between(a: np.ndarray, b: np.ndarray, t: float, flow_engine) -> np.ndarray:
    """The moment `t` of the way from frame a to frame b, by following the motion between them."""
    h, w = a.shape[:2]
    small = [cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (w // 2, h // 2)) for f in (a, b)]
    flow = cv2.resize(flow_engine.calc(small[0], small[1], None), (w, h)) * 2
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    from_a = cv2.remap(a, xs - t * flow[..., 0], ys - t * flow[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    from_b = cv2.remap(b, xs + (1 - t) * flow[..., 0], ys + (1 - t) * flow[..., 1], cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_REPLICATE)
    return cv2.addWeighted(from_a, 1 - t, from_b, t, 0)


def _sample(stream: FrameStream, position: float, speed: float, advance: float, flow_engine) -> np.ndarray:
    """The picture at `position` (in source frames) for a shot playing at `speed`."""
    if speed > 1.5:                                  # fast: smear, as a slow shutter would
        taps = min(5, max(2, math.ceil(advance)))
        total = np.zeros((stream.height, stream.width, 3), np.uint16)
        for i in range(taps):
            total += stream.get(int(position + advance * 0.7 * i / taps))
        return (total // taps).astype(np.uint8)
    if speed < 0.8 and advance < 0.95:               # slow motion with too few real frames: make in-between ones
        index = int(position)
        part = position - index
        first = stream.get(index)
        if part < 0.05:
            return first
        second = stream.get(index + 1)
        if flow_engine is not None:
            return _between(first, second, part, flow_engine)
        return cv2.addWeighted(first, 1 - part, second, part, 0)
    return stream.get(int(round(position)))


class Title:
    """A title ready to draw: one picture that slams in, or a rendered sequence played once and held."""

    def __init__(self, spec: dict, profile: Profile, fps: int, work: Path, font: str | None, say):
        self.spec = spec
        self.fps = fps
        self.centre = (profile.width / 2, profile.height * 0.30)
        if spec.get("look") == "3d":
            from editkit import assets
            tag = hashlib.sha1(json.dumps([spec["text"], spec.get("color"), font]).encode()).hexdigest()[:10]
            folder = assets.title(spec["text"], work / f"title3d-{tag}", color=spec.get("color", "#ff2d95"), fps=fps,
                                  font=Path(font) if font else None, say=say)
            frames = [_read_picture(p) for p in sorted(folder.glob("frame_*.png"))]
            frames = [cv2.resize(f, (profile.width, profile.height), interpolation=cv2.INTER_AREA) for f in frames]
            ys, xs = np.nonzero(frames[-1][:, :, 3] > 40)
            if not len(ys):
                raise RuntimeError("the 3D title rendered empty")
            middle = ((xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2)
            self.centre = (self.centre[0] + profile.width / 2 - middle[0], self.centre[1] + profile.height / 2 - middle[1])
            self.frames, self.animated = frames, True
        else:
            self.frames = [effects.title_art(spec["text"], profile.width, spec.get("color", "#ff2d95"), font)]
            self.animated = False

    def draw(self, frame: np.ndarray, number: int, lift: float = 0.0) -> None:
        since = number - self.spec["from"]
        left = self.spec["to"] - number
        opacity = min(1.0, left / 4)
        centre = (self.centre[0], self.centre[1] - lift)
        if self.animated:
            effects.overlay(frame, self.frames[min(since, len(self.frames) - 1)], centre, opacity=opacity)
        else:
            scale = 1.0 + 0.7 * math.exp(-since / (self.fps * 0.055))
            effects.overlay(frame, self.frames[0], centre, scale=scale, opacity=min(opacity, (since + 1) / 3))

    def covered(self, mask: np.ndarray, lift: float) -> float:
        """The share of the solid lettering the subject would hide, in the worse of the top and bottom
        halves, so that one whole line of a two-line title cannot vanish behind a good average."""
        art = self.frames[-1].copy()
        art[:, :, :3] = 255                              # draw the art's opacity instead of its colour
        canvas = np.zeros((*mask.shape, 3), np.uint8)
        effects.overlay(canvas, art, (self.centre[0], self.centre[1] - lift))
        solid = canvas[:, :, 0] > 235                    # letters and outline; the glow is fainter
        rows = np.nonzero(solid.any(axis=1))[0]
        if not len(rows):
            return 1.0
        middle = (rows[0] + rows[-1] + 1) // 2
        halves = [(mask[part][solid[part]] > 127) for part in (slice(None, middle), slice(middle, None))]
        return max(float(half.mean()) for half in halves if half.size)

    def room_behind(self, mask: np.ndarray) -> float | None:
        """How far to lift the title (negative: lower it) so the subject clips it without hiding a word.
        None if the subject would swallow it wherever it went, so it has to sit on top."""
        fits = []
        for step in (0.0, 0.05, -0.05, 0.10, -0.10, -0.15, -0.20):
            lift = step * mask.shape[0]
            share = self.covered(mask, lift)
            if share <= 0.3:
                fits.append((abs(share - 0.15), abs(step), lift))
        return min(fits)[2] if fits else None


def _render_shot(shot: dict, offset: int, titles: list[Title], finish: effects.Look, profile: Profile, fps: int,
                 smooth: bool, cut, dest: Path) -> None:
    frames, width, height = shot["frames"], profile.width, profile.height
    times, span = source_times(frames, fps, shot["speed"])
    native = float(shot.get("fps") or fps)
    # an average under 20 fps means a variable-rate clip with still stretches: keep its bursts smooth
    rate = float(fps) if shot.get("image") or native < 20 else min(native, 60.0)
    stream = _decoder(shot, span + 3 / rate + 0.05, rate, _even(width * profile.head), _even(height * profile.head))
    flow_engine = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM) if smooth else None
    scale = width / 1080
    zoom_from, zoom_to = shot.get("zoom", [1.0, 1.0])
    part = dest.with_suffix(".part.mp4")
    errors = tempfile.TemporaryFile()
    encoder = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
         "-r", str(fps), "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
         "-c:v", "libx264", "-preset", profile.preset, "-crf", str(profile.crf),
         "-maxrate", profile.maxrate, "-bufsize", "3M", "-profile:v", "high",        # small: shots are short
         "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
         "-video_track_timescale", "30000", "-an", str(part)],
        stdin=subprocess.PIPE, stderr=errors)
    mask, seen, lifts = None, -1, {}                 # the subject cutout, and where each title sits, for this shot
    try:
        for n in range(frames):
            now = times[n]
            advance = ((times[n + 1] if n + 1 < frames else span) - now)
            picture = _sample(stream, now * rate, advance * fps, advance * rate, flow_engine)
            zoom = zoom_from + (zoom_to - zoom_from) * n / max(frames - 1, 1)
            zoom += shot.get("punch", 0.0) * math.exp(-n / (fps * 0.07))
            shake = shot.get("shake", 0.0) * scale * math.exp(-n / (fps * 0.14))
            zoom += 2.2 * shake / width                     # just enough to keep the edges out of view
            frame = effects.transform(picture, width, height, max(zoom, 1.0),
                                      shake * math.sin(n * 2.4), shake * math.cos(n * 3.1))
            frame = finish.apply(frame, n)
            clean = frame                                   # what the cutout looks at: no flash, fade or fringe
            fringe = int(round(shot.get("rgb", 0.0) * scale * math.exp(-n / (fps * 0.08))))
            frame = effects.rgb_split(frame, fringe)
            white = shot.get("flash", 0.0) * math.exp(-n / (fps * 0.07))
            if white > 0.02:
                frame = effects.flash(frame, white)
            dip = shot.get("dip", 0.0) * fps
            if dip:
                level = min(1.0, (n + 0.5) / dip, (frames - n - 0.5) / dip)
                if level < 1:
                    frame = effects.fade(frame, level)
            frame = effects.letterbox(frame, finish.letterbox)
            for title in titles:
                if not title.spec["from"] <= offset + n < title.spec["to"]:
                    continue
                frame = np.ascontiguousarray(frame)
                if cut is None or not title.spec.get("behind"):
                    title.draw(frame, offset + n)
                    continue
                from editkit import cutout

                if seen != n:                            # one cutout a frame, however many titles
                    mask, seen = cut.mask(np.ascontiguousarray(clean), previous=mask), n
                if id(title) not in lifts:               # decided once, so the words do not jump about
                    lifts[id(title)] = title.room_behind(mask)
                titled = frame.copy()
                title.draw(titled, offset + n, lift=lifts[id(title)] or 0.0)
                frame = titled if lifts[id(title)] is None else cutout.behind(frame, titled, mask)
            encoder.stdin.write(frame.tobytes())
        encoder.stdin.close()
        if encoder.wait() != 0:
            errors.seek(0)
            raise RuntimeError(f"ffmpeg failed: {errors.read().decode(errors='replace').strip()[-400:]}")
        part.replace(dest)
    finally:
        stream.close()
        if encoder.poll() is None:
            encoder.kill()
            encoder.wait()
        errors.close()
        part.unlink(missing_ok=True)


def _key(shot: dict, offset: int, titles: list[dict], look: dict, profile: Profile, fps: int,
         smooth: bool, font: str | None) -> str:
    """Changes whenever anything that shows in this shot changes."""
    stat = Path(shot["clip"]).stat()
    seen = [{**t, "from": t["from"] - offset, "to": t["to"] - offset} for t in titles
            if t["from"] < offset + shot["frames"] and t["to"] > offset]
    payload = [VERSION, shot, seen, look, asdict(profile), fps, smooth, font if seen else None,
               stat.st_size, stat.st_mtime_ns]
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def soundtrack(music: dict, frames: int, fps: int, dest: Path) -> Path:
    """The stretch of the song this edit uses, with the plan's effects, loudness matched."""
    from editkit import audio

    song = audio.apply_fx(audio.load(Path(music["path"])), music.get("fx", []))
    cut = audio.section(song, music["start"], frames / fps)
    cut = audio.shape(cut, drop=music.get("drop"), muffle=music.get("muffle", False), sfx=music.get("sfx", False))
    return audio.save_wav(audio.master(cut), dest)


def _contact_sheet(clips: list[Path], dest: Path) -> None:
    """One numbered frame per shot, to see at a glance which shot to change."""
    tiles = []
    for number, clip in enumerate(clips, 1):
        video = cv2.VideoCapture(str(clip))
        video.set(cv2.CAP_PROP_POS_FRAMES, int(video.get(cv2.CAP_PROP_FRAME_COUNT)) // 2)
        ok, frame = video.read()
        video.release()
        tile = cv2.resize(frame, (216, 384)) if ok else np.zeros((384, 216, 3), np.uint8)
        for colour, thickness in (((0, 0, 0), 6), ((0, 255, 255), 2)):
            cv2.putText(tile, str(number), (8, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, colour, thickness, cv2.LINE_AA)
        tiles.append(tile)
    across = min(6, len(tiles))
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % across)
    sheet = np.vstack([np.hstack(tiles[i:i + across]) for i in range(0, len(tiles), across)])
    cv2.imencode(".jpg", sheet)[1].tofile(dest)


def render(plan: dict, out_dir: Path, *, draft: bool = False, silent: bool = False, smooth: bool = False,
           font: str | None = None, workers: int | None = None, say=print) -> Path:
    """Draw `plan` into out_dir and return the finished video. Also writes sheet.jpg and cover.jpg."""
    need_ffmpeg()
    if plan.get("version") != 1:
        raise ValueError("this plan was made by a different version of the edit kit")
    shots, fps, look = plan["segments"], int(plan["fps"]), plan["look"]
    missing = sorted({s["clip"] for s in shots if not Path(s["clip"]).is_file()})
    if missing:
        raise FileNotFoundError("footage in the plan is gone: " + ", ".join(missing))
    profile = DRAFT if draft else FINAL
    out_dir = Path(out_dir).resolve()
    cache = out_dir / ".cache"
    cache.mkdir(parents=True, exist_ok=True)
    titles = [Title(spec, profile, fps, out_dir, font, say) for spec in plan.get("titles", [])]

    offsets = [sum(s["frames"] for s in shots[:i]) for i in range(len(shots))]
    total = sum(s["frames"] for s in shots)
    clips = [cache / f"{profile.name}-{_key(s, o, plan.get('titles', []), look, profile, fps, smooth, font)}.mp4"
             for s, o in zip(shots, offsets)]
    todo = {clip: (shot, offset) for shot, offset, clip in zip(shots, offsets, clips) if not clip.is_file()}
    finish = effects.Look(look, profile.width, profile.height)        # only read from, so the threads share it
    cut = None
    if any(t.get("behind") for t in plan.get("titles", [])) and todo:
        from editkit import cutout

        cut = cutout.Cutout(say=say)
    say(f"Rendering {len(todo)} of {len(shots)} shots at {profile.width}x{profile.height}"
        + (f" ({len(shots) - len(todo)} unchanged)" if len(todo) < len(shots) else ""))
    with ThreadPoolExecutor(workers or min(4, os.cpu_count() or 1)) as pool:
        jobs = {pool.submit(_render_shot, shot, offset, titles, finish, profile, fps, smooth, cut, clip): clip
                for clip, (shot, offset) in todo.items()}
        for done, job in enumerate(jobs, 1):
            job.result()
            say(f"  shot {done}/{len(jobs)} done")
    for old in cache.glob(f"{profile.name}-*.mp4"):
        if old not in clips:
            old.unlink(missing_ok=True)

    listing = cache / f"{profile.name}.txt"
    listing.write_text("".join(f"file '{clip.name}'\n" for clip in clips), encoding="utf-8")
    joined = cache / f"{profile.name}.joined.mp4"
    run(["-f", "concat", "-safe", "0", "-i", listing.name, "-c", "copy", joined.name], cwd=cache)

    name = ("draft" if draft else "edit") + ("-silent" if silent else "")
    out = out_dir / f"{name}.mp4"
    if silent:
        run(["-i", str(joined), "-c", "copy", "-movflags", "+faststart", str(out)])
    else:
        mix = soundtrack(plan["music"], total, fps, cache / "mix.wav")
        run(["-i", str(joined), "-i", str(mix), "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac",
             "-b:a", "192k", "-ar", "48000", "-ac", "2", "-movflags", "+faststart", str(out)])
    joined.unlink(missing_ok=True)

    _contact_sheet(clips, out_dir / "sheet.jpg")
    drop = plan["music"].get("drop")
    cover_at = min(total - 1, round((drop if drop is not None else 1.0) * fps) + 4)
    run(["-ss", f"{cover_at / fps:.3f}", "-i", str(out), "-frames:v", "1", "-q:v", "2", str(out_dir / "cover.jpg")])
    return out

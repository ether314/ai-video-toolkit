"""The picture of a Timeline, one BGR frame at a time.

Clips. A still or a video fills its `region` of the frame: "cover" crops to fill it, keeping the part `focus`
points at; "contain" shows everything between black bars; "blur" shows everything over a blurred, darkened copy.
A video starts at `source_in`, plays at `speed` (its own sound is not used: add a "source" Track) and holds its
last picture when it runs out. A file that ffmpeg reports errors for is reported in the warnings; when it also
ends well before the length it states, it is damaged and drawing stops with an error. Clips with a smaller region
are drawn over full-frame ones, in list order. Clips that meet within the slack validate() allows meet to the
frame, so no black frame shows between them.

Motions move a window over the picture, from the clip's start to its end. The pan_ names say which way the view
travels: "pan_right" starts on the left and ends on the right.

Transitions say how a clip comes in after the clip that ends where it starts, in the same region. The outgoing
clip keeps running underneath, so no time is added or lost. "flash" needs no earlier clip. A clip with nothing
before it comes in by a cut, and the first frame of the video is never a flash.

Texts are drawn with Pillow inside the platform's strict safe zone (shorts/data/platforms.json). The position
picks the height inside the zone; long text wraps and then shrinks until it fits. Style "box" (also what "default"
becomes for the "cta" role) puts a dark panel behind the letters; "default" otherwise outlines them. With `words`
([word, start, end], times in the finished video) these two show the words together and color the one being said.
The other named styles (word pop, karaoke, hook card, rank badge, timer, chips) are in styles.py and draw a cta
their own way; a style that is not registered there is an error. Emoji are left out, as a text font draws
them as boxes; any other character the font has no glyph for is an error (EDIT_FONT picks another font). Words are
placed from left to right, so right-to-left text (Hebrew, Arabic) is refused.

The sizes, timings and strengths below are guesses that look reasonable on a phone; none is measured.
"""
from __future__ import annotations

import subprocess
import tempfile
import unicodedata
from pathlib import Path

import cv2
import numpy as np

from editkit.footage import literal_name
from shorts.assets import kind_of
from shorts.media import Media
from shorts.render import styles
from shorts.render.styles import HIGHLIGHT
from shorts.timeline import Timeline

ZOOM = 1.15                  # how far a zoom goes, and how tight a pan is framed
PAN = 0.25                   # most a pan travels, as a share of the window, where the picture has that much
BLUR_DIM = 0.6               # brightness of the blurred copy behind a "blur" fit
TRANSITION_S = {"fade": 0.3, "flash": 0.25, "slide": 0.25, "wipe": 0.3, "zoom": 0.25}
SIZES = {"hook": 104, "title": 92, "caption": 68, "cta": 68, "label": 50}     # letter height on 1080 wide
HEIGHTS = {"top": 0.0, "upper": 0.25, "center": 0.5, "lower": 0.75, "bottom": 1.0}
_FULL = (0.0, 0.0, 1.0, 1.0)
_SLACK = 0.02
_SHORT_S = 0.5               # a damaged source missing more than this much of a clip is not drawn
_TS_LEAD_S = 10.0            # how much earlier an MPEG-TS file is entered, to have a keyframe before source_in
# what ffmpeg says about healthy open-GOP H.264 when reading starts in the middle
_SEEK_NOISE = ("co located POCs unavailable", "mmco: unref short failure", "Last message repeated")


def _even(value: float) -> int:
    return max(2, int(round(value / 2)) * 2)


def _window(width: int, height: int, out_width: int, out_height: int, focus, motion: str, progress: float):
    """The (left, top, width, height) of the source that is on screen, in source pixels."""
    wide = min(width, height * out_width / out_height)
    tall = min(height, width * out_height / out_width)
    fx, fy = (min(1.0, max(0.0, float(v))) for v in focus)
    center_x = (width - wide) * fx + wide / 2
    center_y = (height - tall) * fy + tall / 2
    if motion == "none":
        return center_x - wide / 2, center_y - tall / 2, wide, tall
    eased = progress * progress * (3 - 2 * progress)
    if motion == "zoom_in":
        zoom = 1 + (ZOOM - 1) * eased
    elif motion == "zoom_out":
        zoom = ZOOM - (ZOOM - 1) * eased
    else:
        zoom = ZOOM
    w, h = wide / zoom, tall / zoom

    def travel(center: float, size: float, limit: float, base: float, direction: int) -> float:
        reach = min(limit - size, base * PAN)
        start = min(max(center - size / 2 - reach / 2, 0.0), limit - size - reach)
        return start + reach * (eased if direction > 0 else 1 - eased) + size / 2

    if motion in ("pan_left", "pan_right"):
        center_x = travel(center_x, w, width, wide, 1 if motion == "pan_right" else -1)
    if motion in ("pan_up", "pan_down"):
        center_y = travel(center_y, h, height, tall, 1 if motion == "pan_down" else -1)
    left = min(max(center_x - w / 2, 0.0), width - w)
    top = min(max(center_y - h / 2, 0.0), height - h)
    return left, top, w, h


def _view(picture: np.ndarray, window, width: int, height: int) -> np.ndarray:
    """Resample the window of `picture` to width x height, to a fraction of a pixel so slow moves stay smooth."""
    left, top, wide, tall = window
    sx, sy = width / wide, height / tall
    matrix = np.float32([[sx, 0, (0.5 - left) * sx - 0.5], [0, sy, (0.5 - top) * sy - 0.5]])
    return cv2.warpAffine(picture, matrix, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _resize(picture: np.ndarray, width: int, height: int) -> np.ndarray:
    if (picture.shape[1], picture.shape[0]) == (width, height):
        return picture
    shrinking = width < picture.shape[1]
    return cv2.resize(picture, (width, height), interpolation=cv2.INTER_AREA if shrinking else cv2.INTER_CUBIC)


def _framed(picture: np.ndarray, width: int, height: int, blur: bool) -> np.ndarray:
    """The whole picture inside width x height, over black or over a blurred copy of itself."""
    h, w = picture.shape[:2]
    scale = min(width / w, height / h)
    fw, fh = min(width, max(1, round(w * scale))), min(height, max(1, round(h * scale)))
    if blur:
        small = (max(2, width // 8), max(2, height // 8))
        behind = _view(picture, _window(w, h, width, height, (0.5, 0.5), "none", 0.0), *small)
        behind = cv2.GaussianBlur(behind, (0, 0), max(1.0, small[0] / 30))
        canvas = cv2.convertScaleAbs(cv2.resize(behind, (width, height)), alpha=BLUR_DIM)
    else:
        canvas = np.zeros((height, width, 3), np.uint8)
    left, top = (width - fw) // 2, (height - fh) // 2
    canvas[top:top + fh, left:left + fw] = _resize(picture, fw, fh)
    return canvas


def _stated_seconds(stream: dict, media: Media) -> float:
    """How long the file says its picture is (MKV and WebM keep it in a tag), or 0 when it does not."""
    try:
        if "duration" in stream:
            return float(stream["duration"])
        hours, minutes, seconds = stream["tags"]["DURATION"].split(":")
        return int(hours) * 3600 + int(minutes) * 60 + float(seconds)
    except (KeyError, ValueError):
        return media.duration


class _Source:
    """One clip's picture, asked for frame by frame in order."""

    def __init__(self, clip, width: int, height: int, fps: float, frames: int, warnings: list[str]):
        self.clip, self.width, self.height, self.fps, self.frames = clip, width, height, fps, frames
        self.warnings = warnings
        self.length = 0.0
        self.path = Path(clip.src).resolve()
        self.still = None
        self.process = None
        self.errors = None
        self.last = None
        self.count = 0
        if (kind_of(clip.src) or kind_of(self.path)) == "image":    # the planned name first: a link may lead to a blob
            self.still = self._read_still()
        else:
            self._open()

    def _decode_size(self, width: int, height: int) -> tuple[int, int]:
        """Large enough to stay sharp at the closest zoom, and no larger."""
        zoom = 1.0 if self.clip.motion == "none" else ZOOM
        scale = min(1.0, max(self.width / width, self.height / height) * zoom)
        return _even(width * scale), _even(height * scale)

    def _read_still(self) -> np.ndarray:
        picture = cv2.imdecode(np.fromfile(self.path, np.uint8), cv2.IMREAD_COLOR)     # applies EXIF rotation
        if picture is None:                       # a kind OpenCV cannot read (HEIC, AVIF): ffmpeg may
            self._open(still=True)
            picture = self._next()
            self._stop()
            if picture is None:
                raise RuntimeError(f"cannot read the picture {self.path.name}")
            return picture
        size = self._decode_size(picture.shape[1], picture.shape[0])
        return _resize(picture, *size) if size[0] < picture.shape[1] else picture

    def _open(self, still: bool = False) -> None:
        media = Media(self.path)
        info = media.video
        if info is None:
            raise ValueError(f"no picture in {self.path.name}")
        self.size = self._decode_size(info.width, info.height)
        stream = next(s for s in media.probe["streams"] if s.get("codec_type") == "video")
        matrix = "bt601" if still or stream.get("color_space") in ("smpte170m", "bt470bg") else "bt709"
        self.length = _stated_seconds(stream, media)
        chain = [] if still else [f"setpts=(PTS-STARTPTS)/{self.clip.speed:.6f}", f"fps={self.fps}"]
        if info.color_transfer in ("smpte2084", "arib-std-b67"):
            from editkit.render import _HDR_TO_SDR

            chain.append(_HDR_TO_SDR)
        chain += [f"scale={self.size[0]}:{self.size[1]}:flags=bicubic:in_color_matrix={matrix}", "format=bgr24"]
        if still:
            source = literal_name(self.path)
        elif "mpegts" in media.probe["format"].get("format_name", ""):
            # ffmpeg's seek lands past the keyframe it needs here: go in early and cut on the file's own times
            early = self.clip.source_in - _TS_LEAD_S
            source = ["-copyts", *(["-ss", f"{early:.3f}"] if early > 0 else [])]
            start = float(media.probe["format"].get("start_time", 0)) + self.clip.source_in
            chain.insert(0, f"trim=start={start:.6f}")
        else:
            source = ["-ss", f"{self.clip.source_in:.3f}"]
        self.errors = tempfile.TemporaryFile()
        self.process = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-nostdin", *source, "-i", str(self.path), "-map", "0:v:0", "-an",
             "-vf", ",".join(chain), "-f", "rawvideo", "-"],
            stdout=subprocess.PIPE, stderr=self.errors)

    def _next(self) -> np.ndarray | None:
        width, height = self.size
        data = self.process.stdout.read(width * height * 3)
        if len(data) < width * height * 3:
            return None
        return np.frombuffer(data, np.uint8).reshape(height, width, 3)

    def _picture(self, index: int) -> np.ndarray:
        if self.still is not None:
            return self.still
        while self.process is not None and self.count <= index:
            frame = self._next()
            if frame is None:                      # the source ran out: hold its last picture
                if self.last is None:
                    raise RuntimeError(f"no frames could be read from {self.path.name} at "
                                       f"{self.clip.source_in:g}s: {self._said()}")
                self._ran_out()
                break
            self.last = frame
            self.count += 1
        return self.last

    def _said(self) -> str:
        self.errors.seek(0)
        lines = self.errors.read().decode(errors="replace").splitlines()
        if self.clip.source_in > 0:
            lines = [line for line in lines if not any(noise in line for noise in _SEEK_NOISE)]
        return "\n".join(lines).strip()[-400:]

    def _warn(self, message: str) -> None:
        if message not in self.warnings:
            self.warnings.append(message)

    def _ran_out(self) -> None:
        """The pipe ended. Holding the last picture is right only when that was the source's own end."""
        code = self.process.wait()                 # not killed first: its exit code and messages matter
        said = self._said()
        stated = max(0.0, (self.length - self.clip.source_in) / self.clip.speed)
        missing = min(stated, self.frames / self.fps) - self.count / self.fps
        if code != 0 or (said and missing > _SHORT_S):
            raise RuntimeError(f"{self.path.name} is damaged: reading it stopped after "
                               f"{self.count / self.fps:.2f}s of the clip: {said}")
        if missing > _SHORT_S:
            self._warn(f"{self.path.name} ends before the {self.length:g}s it states; its last picture is held")
        self._stop()

    def frame(self, index: int) -> np.ndarray:
        """The clip's region as it looks `index` frames after it starts."""
        picture = self._picture(index)
        focus = self.clip.focus
        if self.clip.fit != "cover":
            picture = _framed(picture, self.width, self.height, self.clip.fit == "blur")
            focus = (0.5, 0.5)
        progress = min(1.0, index / max(self.frames - 1, 1))
        window = _window(picture.shape[1], picture.shape[0], self.width, self.height, focus, self.clip.motion, progress)
        return _view(picture, window, self.width, self.height)

    def _stop(self) -> None:
        if self.process is not None:
            self.process.kill()
            self.process.stdout.close()
            self.process.wait()
            if self._said():
                self._warn(f"ffmpeg reported errors reading {self.path.name}: its picture may be damaged")
            self.errors.close()
            self.process = None

    def close(self) -> None:
        self._stop()
        self.still = self.last = None


def _enter(kind: str, before: np.ndarray | None, after: np.ndarray, progress: float) -> np.ndarray:
    """The frame `progress` (0..1) of the way through a clip's entrance."""
    if kind == "flash":
        white = 0.85 * (1 - progress)
        return cv2.addWeighted(after, 1 - white, np.full_like(after, 255), white, 0)
    height, width = after.shape[:2]
    eased = progress * progress * (3 - 2 * progress)
    edge = int(round(width * eased))
    if kind == "wipe":
        return np.hstack([after[:, :edge], before[:, edge:]])
    if kind == "slide":                               # the new clip pushes the old one out to the left
        return np.hstack([before[:, edge:], after[:, :edge]])
    if kind == "zoom":
        def closer(picture, zoom):
            w, h = picture.shape[1] / zoom, picture.shape[0] / zoom
            return _view(picture, ((width - w) / 2, (height - h) / 2, w, h), width, height)

        before, after = closer(before, 1 + 0.3 * eased), closer(after, 1.3 - 0.3 * eased)
    return cv2.addWeighted(before, 1 - eased, after, eased, 0)


def _missing_glyphs(words: list[str], font_file: str | None) -> list[str]:
    """The characters of `words` that the font would draw as its "no such glyph" box, or not at all."""
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.truetype(font_file, 48) if font_file else ImageFont.load_default(48)

    def drawn(character: str):
        art = Image.new("L", (192, 192), 0)
        ImageDraw.Draw(art).text((64, 64), character, font=font, fill=255)
        return art

    box = drawn("\U0010fffd").tobytes()           # a private-use code point no text font has
    missing = []
    for character in dict.fromkeys("".join(words)):
        # spaces, joiners and variation selectors are meant to leave no ink
        if unicodedata.category(character)[0] == "Z" or unicodedata.category(character) == "Cf" \
                or "\ufe00" <= character <= "\ufe0f":
            continue
        art = drawn(character)
        if art.getbbox() is None or art.tobytes() == box:
            missing.append(character)
    return missing


def _letters(words: list[str], lit: int | None, size: int, limit: tuple[int, int], boxed: bool,
             font_file: str | None) -> np.ndarray:
    """The words wrapped to fit `limit`, as BGRA cut close around the ink."""
    from PIL import Image, ImageDraw

    while True:
        font = styles.load_font(font_file, size)
        stroke = 0 if boxed else max(1, round(size / 14))
        pad = round(size * 0.35) if boxed else stroke + 1
        lines = styles.wrap(words, font, limit[0] - 2 * pad)
        step = round(size * 1.2)
        widest = max(font.getlength(" ".join(words[i] for i in line)) for line in lines)
        canvas = (int(widest) + 2 * pad + size, step * len(lines) + 2 * pad + size)
        art = Image.new("RGBA", canvas, (0, 0, 0, 0))
        pen = ImageDraw.Draw(art)
        for row, line in enumerate(lines):
            text = " ".join(words[i] for i in line)
            x = (canvas[0] - font.getlength(text)) / 2
            y = pad + size // 2 + step * (row + 0.5)
            for i in line:
                pen.text((x, y), words[i], font=font, anchor="lm", fill=HIGHLIGHT if i == lit else "white",
                         stroke_width=stroke, stroke_fill="black")
                x += font.getlength(words[i] + " ")
        box = art.getbbox()
        if box is None:
            raise ValueError(f"the font cannot draw {' '.join(words)!r}")
        if boxed:
            box = (box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad)
            art = art.crop(box)
            panel = Image.new("RGBA", art.size, (0, 0, 0, 0))
            ImageDraw.Draw(panel).rounded_rectangle((0, 0, art.width - 1, art.height - 1), radius=pad,
                                                    fill=(0, 0, 0, 180))
            art = Image.alpha_composite(panel, art)
        else:
            art = art.crop(box)
        if (art.width <= limit[0] and art.height <= limit[1]) or size <= 8:
            break
        size = max(8, int(size * 0.9))
    if art.width > limit[0] or art.height > limit[1]:
        raise ValueError(f"the text is too long for the safe zone: {' '.join(words)[:60]!r}")
    return cv2.cvtColor(np.asarray(art), cv2.COLOR_RGBA2BGRA)


class _Text:
    def __init__(self, text, fps: float, width: int, height: int, zone):
        try:
            from editkit.assets import EMOJI
            from editkit.effects import find_font, overlay
        except ImportError as error:
            raise RuntimeError("Pillow is needed to draw text: pip install -r requirements-edit.txt") from error

        self.first = round(text.start * fps)
        self.last = max(self.first + 1, round((text.start + text.duration) * fps))
        self.fps, self.overlay, self.font = fps, overlay, find_font()
        clean = lambda value: " ".join(EMOJI.sub("", str(value)).split())
        if text.words:
            timed = [(clean(word), float(start), float(end)) for word, start, end in text.words if clean(word)]
            self.words, self.times = [w for w, _, _ in timed], [(s, e) for _, s, e in timed]
        else:
            self.words, self.times = clean(text.text).split(), []
        if not self.words:
            raise ValueError(f"the text {text.text!r} has nothing a font can draw")
        if any(unicodedata.bidirectional(c) in ("R", "AL") for c in "".join(self.words)):
            raise ValueError(f"right-to-left text is not supported: {text.text!r}")
        missing = _missing_glyphs(self.words, self.font)
        if missing:
            raise ValueError(f"the font has no glyph for {''.join(missing[:20])!r} in {text.text!r}; "
                             "set EDIT_FONT to one that does")
        sx, sy = width / 1080, height / 1920
        self.zone = (int(np.ceil(zone[0] * sx)), int(np.ceil(zone[1] * sy)), int(zone[2] * sx), int(zone[3] * sy))
        self.size = max(8, round(SIZES[text.role] * min(sx, sy)))
        self.boxed = text.style == "box" or text.role == "cta"
        self.height = HEIGHTS[text.position]
        self.drawn: dict = {}
        self.styled = None
        if text.style not in ("default", "box"):
            if text.style not in styles.STYLES:
                raise ValueError(f"unknown text style {text.style!r}; there are: "
                                 f"{', '.join(['default', 'box', *styles.STYLES])}")
            self.styled = styles.STYLES[text.style](styles.Job(
                self.words, self.times, self.first / fps, (self.last - self.first) / fps, self.size, self.zone,
                self.height, self.font))

    def draw(self, canvas: np.ndarray, number: int) -> None:
        now = number / self.fps
        if self.styled is not None:
            self.styled.draw(canvas, now)
            return
        lit = next((i for i, (start, end) in enumerate(self.times) if start <= now < end), None)
        left, top, right, bottom = self.zone
        if lit not in self.drawn:
            self.drawn[lit] = _letters(self.words, lit, self.size, (right - left, bottom - top), self.boxed, self.font)
        art = self.drawn[lit]
        h, w = art.shape[:2]
        x = left + (right - left - w) // 2
        y = top + round((bottom - top - h) * self.height)
        self.overlay(canvas, art, (x + w / 2, y + h / 2))


class Picture:
    """Every frame of a timeline: `frame(number)` for numbers 0 .. frames-1, asked in order, then `close()`."""

    def __init__(self, timeline: Timeline, width: int, height: int, safe_zone, warnings: list[str]):
        self.width, self.height, self.fps = width, height, timeline.fps
        self.warnings = warnings
        self.frames = round(timeline.duration * timeline.fps)
        self.texts = [_Text(t, self.fps, width, height, safe_zone) for t in timeline.texts]
        self.sources: dict[int, _Source] = {}
        self.clips = []
        for clip in timeline.clips:
            x, y, w, h = clip.region
            box = (round(x * width), round(y * height), round((x + w) * width), round((y + h) * height))
            first = 0 if clip.start <= _SLACK else round(clip.start * self.fps)
            last = round((clip.start + clip.duration) * self.fps)
            self.clips.append({"clip": clip, "box": box, "first": first, "last": last, "before": None,
                               "entrance": 0, "until": last})
        for item in self.clips:
            clip = item["clip"]
            ended = [i for i, other in enumerate(self.clips) if other["box"] == item["box"]
                     and other["clip"].start < clip.start
                     and abs(other["clip"].start + other["clip"].duration - clip.start) <= _SLACK]
            item["follows"] = ended[0] if ended else None
            for i in ended:        # rounded apart, two clips that meet would leave a frame with neither
                self.clips[i]["last"] = self.clips[i]["until"] = item["first"]
        for item in self.clips:
            clip = item["clip"]
            if clip.transition == "cut":
                continue
            before = item["follows"]
            flash = clip.transition == "flash"
            if (flash and item["first"] == 0) or (not flash and before is None):
                continue
            length = min(round(TRANSITION_S[clip.transition] * self.fps), (item["last"] - item["first"]) // 2)
            item["entrance"] = length
            if not flash:
                item["before"] = before
                self.clips[before]["until"] = max(self.clips[before]["until"], item["first"] + length)
        # full-frame clips at the bottom, then the split-screen pieces in the order given
        self.order = sorted(range(len(self.clips)), key=lambda i: tuple(self.clips[i]["clip"].region) != _FULL)

    def _clip_frame(self, index: int, number: int) -> np.ndarray:
        item = self.clips[index]
        if index not in self.sources:
            left, top, right, bottom = item["box"]
            self.sources[index] = _Source(item["clip"], max(1, right - left), max(1, bottom - top), self.fps,
                                          item["last"] - item["first"], self.warnings)
        return self.sources[index].frame(number - item["first"])

    def frame(self, number: int) -> np.ndarray:
        for index in [i for i in self.sources if number >= self.clips[i]["until"]]:
            self.sources.pop(index).close()
        canvas = np.zeros((self.height, self.width, 3), np.uint8)
        for index in self.order:
            item = self.clips[index]
            if not item["first"] <= number < item["last"]:
                continue
            picture = self._clip_frame(index, number)
            step = number - item["first"]
            if step < item["entrance"]:
                before = None if item["before"] is None else self._clip_frame(item["before"], number)
                picture = _enter(item["clip"].transition, before, picture, (step + 1) / (item["entrance"] + 1))
            left, top, right, bottom = item["box"]
            canvas[top:bottom, left:right] = picture[:bottom - top, :right - left]
        for text in self.texts:
            if text.first <= number < text.last:
                text.draw(canvas, number)
        return canvas

    def close(self) -> None:
        for source in self.sources.values():
            source.close()
        self.sources.clear()

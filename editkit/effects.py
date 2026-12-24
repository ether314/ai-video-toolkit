"""Per-frame picture effects on BGR uint8 frames (OpenCV order), and the flat title art."""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from editkit.assets import EMOJI


# --------------------------------------------------------------------------- color
def _curve(points: list[tuple[int, int]]) -> np.ndarray:
    x, y = zip(*points)
    return np.clip(np.interp(np.arange(256), x, y), 0, 255)


def _lut(red: np.ndarray, green: np.ndarray, blue: np.ndarray) -> np.ndarray:
    return np.dstack([blue, green, red]).astype(np.uint8)


_CONTRAST = [(0, 0), (48, 30), (128, 128), (208, 228), (255, 255)]

# name -> (lookup table, saturation)
GRADES: dict[str, tuple] = {
    "none": (None, 1.0),
    "punchy": (_lut(*[_curve(_CONTRAST)] * 3), 1.15),
    "crimson": (_lut(_curve([(0, 0), (40, 32), (128, 142), (200, 232), (255, 255)]),
                     _curve([(0, 0), (48, 36), (128, 124), (210, 216), (255, 248)]),
                     _curve([(0, 6), (48, 46), (128, 128), (210, 216), (255, 246)])), 0.82),
    "teal_orange": (_lut(_curve([(0, 0), (64, 50), (128, 134), (200, 222), (255, 255)]),
                         _curve([(0, 4), (64, 64), (128, 128), (200, 200), (255, 250)]),
                         _curve([(0, 18), (64, 80), (128, 126), (200, 182), (255, 236)])), 1.08),
    "warm": (_lut(_curve([(0, 2), (48, 40), (128, 142), (208, 232), (255, 255)]),
                  _curve([(0, 0), (48, 36), (128, 128), (208, 218), (255, 250)]),
                  _curve([(0, 0), (48, 34), (128, 112), (208, 196), (255, 232)])), 1.12),
    "faded": (_lut(_curve([(0, 34), (64, 92), (128, 150), (200, 214), (255, 246)]),
                   _curve([(0, 26), (64, 78), (128, 136), (200, 202), (255, 238)]),
                   _curve([(0, 36), (64, 74), (128, 120), (200, 180), (255, 220)])), 0.9),
}


class Look:
    """The grade, glow, vignette and grain shared by every frame of an edit."""

    def __init__(self, look: dict, width: int, height: int, seed: int = 0):
        self.lut, self.saturation = GRADES[look.get("grade", "none")]
        self.bloom = float(look.get("bloom", 0.0))
        self.letterbox = float(look.get("letterbox", 0.0))
        strength = float(look.get("vignette", 0.0))
        self.vignette = None
        if strength:
            y, x = np.ogrid[-1:1:height * 1j, -1:1:width * 1j]
            fall = np.clip((np.sqrt(x * x + y * y) - 0.45) / 0.85, 0, 1)
            self.vignette = cv2.merge([(255 * (1 - strength * fall ** 1.6)).astype(np.uint8)] * 3)
        self.grain = []
        amount = float(look.get("grain", 0.0))
        if amount:
            rng = np.random.default_rng(seed)
            for _ in range(7):
                noise = rng.normal(0, amount, (height // 2, width // 2)).astype(np.float32)
                noise = cv2.resize(noise, (width, height), interpolation=cv2.INTER_LINEAR)
                up = cv2.merge([np.clip(noise, 0, 255).astype(np.uint8)] * 3)
                down = cv2.merge([np.clip(-noise, 0, 255).astype(np.uint8)] * 3)
                self.grain.append((up, down))
        self.snow = _snowfall(float(look.get("snow", 0.0)), width, height, seed)

    def apply(self, frame: np.ndarray, number: int, phase: int = 0) -> np.ndarray:
        """`phase` shifts the snow, so that every shot does not open on the same flakes."""
        if self.lut is not None:
            frame = cv2.LUT(frame, self.lut)
        if self.saturation != 1.0:
            gray = cv2.cvtColor(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
            frame = cv2.addWeighted(frame, self.saturation, gray, 1 - self.saturation, 0)
        if self.bloom:
            frame = bloom(frame, self.bloom)
        if self.vignette is not None:
            frame = cv2.multiply(frame, self.vignette, scale=1 / 255)
        for layer, fall, drift in self.snow:
            height, width = frame.shape[:2]
            top = height - (number * fall + phase) % height        # the layer repeats every frame height
            left = int(round(drift * np.sin((number + phase) / 23.0))) % width
            frame = cv2.add(frame, np.roll(layer[top:top + height], left, axis=1))
        if self.grain:
            up, down = self.grain[number % len(self.grain)]
            frame = cv2.subtract(cv2.add(frame, up), down)
        return frame


def _snowfall(amount: float, width: int, height: int, seed: int) -> list:
    """Layers of flakes to add on top, far to near: (two identical frames stacked, pixels a frame, sway)."""
    if not amount:
        return []
    scale = width / 1080
    rng = np.random.default_rng(seed)
    layers = []
    for count, radius, fall, light, blur in ((220, 2.0, 3, 120, 1.0), (90, 3.5, 6, 180, 1.4), (22, 7.0, 11, 150, 3.5)):
        sheet = np.zeros((height, width), np.uint8)
        for x, y, size in zip(rng.integers(0, width, int(count * amount)), rng.integers(0, height, int(count * amount)),
                              rng.uniform(0.7, 1.3, int(count * amount))):
            cv2.circle(sheet, (int(x), int(y)), max(1, int(round(radius * size * scale))), int(light), -1, cv2.LINE_AA)
        sheet = cv2.GaussianBlur(sheet, (0, 0), max(0.5, blur * scale))
        layers.append((cv2.merge([np.vstack([sheet, sheet])] * 3), max(1, int(round(fall * scale))), 14 * scale))
    return layers


def bloom(frame: np.ndarray, amount: float) -> np.ndarray:
    """A soft glow around the bright parts."""
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (w // 8, h // 8), interpolation=cv2.INTER_AREA)
    small = cv2.subtract(small, (150, 150, 150, 0))
    glow = cv2.resize(cv2.GaussianBlur(small, (0, 0), 4), (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.addWeighted(frame, 1.0, glow, amount * 2.5, 0)


# --------------------------------------------------------------------------- motion and hits
def transform(frame: np.ndarray, width: int, height: int, zoom: float, dx: float = 0.0, dy: float = 0.0) -> np.ndarray:
    """Resample `frame` to width x height, zoomed about the center and shifted by (dx, dy) pixels."""
    source_h, source_w = frame.shape[:2]
    scale = zoom * width / source_w
    matrix = np.float32([[scale, 0, width / 2 - scale * source_w / 2 + dx],
                         [0, scale, height / 2 - scale * source_h / 2 + dy]])
    return cv2.warpAffine(frame, matrix, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def flash(frame: np.ndarray, amount: float) -> np.ndarray:
    return cv2.addWeighted(frame, 1 - amount, np.full_like(frame, 255), amount, 0)


def rgb_split(frame: np.ndarray, pixels: int) -> np.ndarray:
    """Red slides one way and blue the other."""
    if pixels < 1:
        return frame
    out = frame.copy()
    out[:, pixels:, 2] = frame[:, :-pixels, 2]
    out[:, :-pixels, 0] = frame[:, pixels:, 0]
    return out


def fade(frame: np.ndarray, level: float) -> np.ndarray:
    return cv2.convertScaleAbs(frame, alpha=max(level, 0.0))


def letterbox(frame: np.ndarray, fraction: float) -> np.ndarray:
    bar = int(frame.shape[0] * fraction)
    if bar:
        frame[:bar] = 0
        frame[-bar:] = 0
    return frame


def overlay(frame: np.ndarray, art: np.ndarray, center: tuple[float, float], scale: float = 1.0,
            opacity: float = 1.0) -> np.ndarray:
    """Lay BGRA `art` over the frame, centered on a point, in place. Parts off screen are cut off."""
    if opacity <= 0:
        return frame
    if abs(scale - 1.0) > 1e-3:
        art = cv2.resize(art, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    h, w = art.shape[:2]
    left, top = int(round(center[0] - w / 2)), int(round(center[1] - h / 2))
    x0, y0 = max(left, 0), max(top, 0)
    x1, y1 = min(left + w, frame.shape[1]), min(top + h, frame.shape[0])
    if x0 >= x1 or y0 >= y1:
        return frame
    part = art[y0 - top:y1 - top, x0 - left:x1 - left]
    alpha = part[:, :, 3:].astype(np.float32) / 255 * opacity
    under = frame[y0:y1, x0:x1].astype(np.float32)
    frame[y0:y1, x0:x1] = (under + (part[:, :, :3] - under) * alpha).astype(np.uint8)
    return frame


# --------------------------------------------------------------------------- flat titles
_FONTS = (
    "C:/Windows/Fonts/impact.ttf", "C:/Windows/Fonts/ariblk.ttf",
    "/System/Library/Fonts/Supplemental/Impact.ttf", "/System/Library/Fonts/Supplemental/Arial Black.ttf",
    "/usr/share/fonts/opentype/inter/InterDisplay-Black.otf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
)


def find_font(path: str | None = None) -> str | None:
    """The given font, or EDIT_FONT, or the first heavy system font there is."""
    for candidate in (path, os.environ.get("EDIT_FONT"), *_FONTS):
        if candidate and Path(candidate).is_file():
            return str(candidate)
    return None


def title_art(text: str, width: int, color: str = "#ff2d95", font: str | None = None) -> np.ndarray:
    """Heavy white lettering with a colored glow, as BGRA, no wider than 76% of the frame."""
    face = find_font(font)
    words = EMOJI.sub("", text).upper().split()      # a text font draws emoji as boxes
    lines = [" ".join(words)]
    if len(words) > 1 and len(lines[0]) > 9:       # two balanced lines read better than one small one
        split = min(range(1, len(words)),
                    key=lambda i: max(len(" ".join(words[:i])), len(" ".join(words[i:]))))
        lines = [" ".join(words[:split]), " ".join(words[split:])]
    limit = width * 0.76

    def load(size: int):
        return ImageFont.truetype(face, size) if face else ImageFont.load_default(size)

    size = int(width * 0.22)
    widest = max(load(size).getlength(line) for line in lines)
    if widest > limit:
        size = max(10, int(size * limit / widest))
    chosen = load(size)
    stroke = max(2, size // 22)
    pad = size // 2
    line_h = int(size * 1.12)
    canvas = (int(max(chosen.getlength(line) for line in lines)) + 2 * (pad + stroke),
              line_h * len(lines) + 2 * pad)
    letters = Image.new("RGBA", canvas, (0, 0, 0, 0))
    glow = Image.new("RGBA", canvas, (0, 0, 0, 0))
    for index, line in enumerate(lines):
        at = (canvas[0] / 2, pad + line_h * (index + 0.5))
        ImageDraw.Draw(glow).text(at, line, font=chosen, anchor="mm", fill=color, stroke_width=stroke * 3, stroke_fill=color)
        ImageDraw.Draw(letters).text(at, line, font=chosen, anchor="mm", fill="white",
                                     stroke_width=stroke, stroke_fill="black")
    glow = glow.filter(ImageFilter.GaussianBlur(size / 7))
    art = Image.alpha_composite(glow, letters)
    return cv2.cvtColor(np.asarray(art), cv2.COLOR_RGBA2BGRA)

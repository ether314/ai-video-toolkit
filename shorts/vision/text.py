"""Text on screen, found by PP-OCRv6 tiny det and read by PP-OCRv6 tiny rec (see shorts/models.py).

    from shorts.vision import text
    for sample in text.find(media):              # cached on the Media; raises models.ModelUnavailable
        sample.time, sample.image, sample.boxes  # boxes in fractions of the frame, in reading order
    reader = text.Reader()                       # raises models.ModelUnavailable
    line = reader.read(sample.image, sample.boxes[0])
    line.text, line.score                        # score: 0 to 1, how sure the model is

Frames are sampled twice a second with the long side 960 px. The detector's thresholds and the way pictures are
prepared are the ones in each model's own inference.yml. A box is one line or a part of a line, not a paragraph.
The model reads what is in its character list (Latin, Chinese, Japanese and some more); other writing comes out
wrong with a low score.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from shorts import models

FPS = 2.0
LONG_SIDE = 960
MAP_THRESHOLD, BOX_THRESHOLD, UNCLIP, MAX_BOXES = 0.2, 0.4, 1.4, 3000     # the detector's inference.yml
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)                 # the same, in BGR order
LINE_HEIGHT, LINE_WIDTH, LINE_LONGEST = 48, 320, 3200                    # the reader's


@dataclass(frozen=True)
class Box:
    box: tuple          # (left, top, right, bottom) as fractions of the frame
    quad: tuple         # its corners in pixels of the sampled frame: top left, top right, bottom right, bottom left
    score: float

    @property
    def height(self) -> float:
        return self.box[3] - self.box[1]


@dataclass(frozen=True)
class Sample:
    time: float
    image: Any          # the sampled BGR frame
    boxes: tuple


@dataclass(frozen=True)
class Line:
    text: str
    score: float


class _Model:
    """One ONNX model. A missing package or a file onnxruntime cannot take makes it unavailable, not an error."""

    def __init__(self, name: str):
        try:
            import onnxruntime
        except ImportError as error:
            raise models.ModelUnavailable(f"the {name} model needs onnxruntime: {error}") from error
        path = models.fetch(name)
        self.name = name
        try:
            self._session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        except Exception as error:      # onnxruntime raises its own types
            raise models.ModelUnavailable(f"onnxruntime cannot load the {name} model: {error}") from error

    def __call__(self, data):
        try:
            return self._session.run(None, {self._session.get_inputs()[0].name: data})[0]
        except Exception as error:
            raise models.ModelUnavailable(f"onnxruntime cannot run the {self.name} model: {error}") from error


def _corners(points) -> tuple:
    """Top left, top right, bottom right, bottom left of a rectangle's four points."""
    by_x = sorted(points, key=lambda point: point[0])
    (top_left, bottom_left), (top_right, bottom_right) = (sorted(side, key=lambda point: point[1])
                                                          for side in (by_x[:2], by_x[2:]))
    return top_left, top_right, bottom_right, bottom_left


def _boxes(model: _Model, image) -> tuple:
    """DB post-processing: the detector marks a shrunk core of each line, which is grown back to the whole line."""
    import cv2
    import numpy as np

    height, width = image.shape[:2]
    tall, wide = (max(32, round(side / 32) * 32) for side in (height, width))
    data = (cv2.resize(image, (wide, tall)).astype(np.float32) / 255 - MEAN) / STD
    chances = model(data.transpose(2, 0, 1)[None].astype(np.float32))[0, 0]
    contours, _ = cv2.findContours((chances > MAP_THRESHOLD).astype(np.uint8), cv2.RETR_LIST,
                                   cv2.CHAIN_APPROX_SIMPLE)
    found = []
    for contour in contours[:MAX_BOXES]:
        center, (w, h), angle = cv2.minAreaRect(contour)
        if min(w, h) < 3:
            continue
        core = cv2.boxPoints((center, (w, h), angle)).astype(np.int32)
        x, y, across, down = cv2.boundingRect(core)
        x, y = max(x, 0), max(y, 0)
        patch = chances[y:y + down, x:x + across]
        mask = np.zeros(patch.shape, np.uint8)
        cv2.fillPoly(mask, [core - (x, y)], 1)
        score = float(cv2.mean(patch, mask)[0])
        grow = w * h * UNCLIP / (2 * (w + h))
        if score < BOX_THRESHOLD or min(w, h) + 2 * grow < 5:
            continue
        points = cv2.boxPoints((center, (w + 2 * grow, h + 2 * grow), angle))
        points = [(min(max(float(px) * width / wide, 0.0), float(width)),
                   min(max(float(py) * height / tall, 0.0), float(height))) for px, py in points]
        xs, ys = [px for px, _ in points], [py for _, py in points]
        box = (min(xs) / width, min(ys) / height, max(xs) / width, max(ys) / height)
        found.append(Box(box, _corners(points), score))
    return tuple(sorted(found, key=lambda item: (item.box[1], item.box[0])))


def _detect(media) -> list:
    video = media.video
    if video is None:
        return []
    wide = LONG_SIDE if video.width >= video.height else round(LONG_SIDE * video.width / video.height / 2) * 2
    times, frames = media.frames(fps=FPS, width=wide)
    if not len(frames):
        return []
    model = _Model("ppocr-det")
    return [Sample(float(time), image, _boxes(model, image)) for time, image in zip(times, frames)]


def find(media) -> list:
    """The sampled frames of `media` with the text boxes in each. A missing model is remembered, so one video asks
    once."""
    def make():
        try:
            return _detect(media)
        except models.ModelUnavailable as error:
            return str(error)
    result = media.cached("text", make)
    if isinstance(result, str):
        raise models.ModelUnavailable(result)
    return result


_ESCAPES = {"0": "\0", "t": "\t", "n": "\n", "r": "\r", "_": "\xa0", "N": "\x85", "L": "\u2028", "P": "\u2029"}


def _scalar(value: str) -> str:
    """One YAML list entry: plain, 'quoted' or "quoted with escapes"."""
    if len(value) >= 2 and value[0] == value[-1] == "'":
        return value[1:-1].replace("''", "'")
    if len(value) >= 2 and value[0] == value[-1] == '"':
        def unescape(match):
            code = match.group(1)
            return chr(int(code[1:], 16)) if len(code) > 1 else _ESCAPES.get(code, code)
        return re.sub(r"\\(x[0-9a-fA-F]{2}|u[0-9a-fA-F]{4}|U[0-9a-fA-F]{8}|.)", unescape, value[1:-1])
    return value


def characters(path) -> list:
    """The `character_dict` list of the reader's inference.yml. Read here so that no YAML package is needed."""
    lines = path.read_text(encoding="utf-8").split("\n")     # splitlines() would also split on listed characters
    for start, line in enumerate(lines):
        if line.strip() == "character_dict:":
            marker = line[:len(line) - len(line.lstrip(" "))] + "- "
            found = []
            for entry in lines[start + 1:]:
                if not entry.startswith(marker):
                    break
                found.append(_scalar(entry[len(marker):].rstrip("\r")))
            return found
    raise models.ModelUnavailable(f"no character list in {path.name}")


class Reader:
    def __init__(self):
        listed = characters(models.fetch("ppocr-rec-chars"))
        self._characters = ["", *listed, " "]        # 0 is the CTC blank; the space comes after the list
        self._model = _Model("ppocr-rec")

    def read(self, image, box: Box) -> Line:
        import cv2
        import numpy as np

        top_left, top_right, bottom_right, bottom_left = corners = np.array(box.quad, np.float32)
        width = max(1, round(float(max(np.linalg.norm(top_right - top_left),
                                       np.linalg.norm(bottom_right - bottom_left)))))
        height = max(1, round(float(max(np.linalg.norm(bottom_left - top_left),
                                        np.linalg.norm(bottom_right - top_right)))))
        flat = np.array([(0, 0), (width, 0), (width, height), (0, height)], np.float32)
        crop = cv2.warpPerspective(image, cv2.getPerspectiveTransform(corners, flat), (width, height),
                                   flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        if height >= 1.5 * width:                    # a line written sideways
            crop = np.rot90(crop)
        wide = min(LINE_LONGEST, max(1, math.ceil(LINE_HEIGHT * crop.shape[1] / crop.shape[0])))
        line = cv2.resize(crop, (wide, LINE_HEIGHT)).astype(np.float32) / 127.5 - 1
        data = np.zeros((1, 3, LINE_HEIGHT, max(LINE_WIDTH, wide)), np.float32)
        data[0, :, :, :wide] = line.transpose(2, 0, 1)
        chances = self._model(data)[0]               # one row per step along the line
        if chances.shape[-1] != len(self._characters):
            raise models.ModelUnavailable("the character list does not fit the ppocr-rec model")
        best = chances.argmax(axis=1)
        kept = (best != 0) & (best != np.concatenate(([0], best[:-1])))
        score = float(chances.max(axis=1)[kept].mean()) if kept.any() else 0.0
        return Line("".join(self._characters[index] for index in best[kept]), score)

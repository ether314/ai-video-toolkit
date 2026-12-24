"""Faces in a video, found by YuNet and compared by SFace: two tiny local models (see shorts/models.py).

    from shorts.vision import faces
    for sample in faces.find(media):             # cached on the Media; raises models.ModelUnavailable
        sample.time, sample.faces                # largest first, boxes in fractions of the frame
    recognizer = faces.Recognizer()
    feature = recognizer.feature(sample.image, sample.faces[0])
    faces.similarity(feature, other)             # only to compare two faces of one video

Nothing here says who anyone is: there is no list of people, and no feature is written anywhere.

Frames are sampled twice a second, 360 px wide. YuNet reads faces of about 10 to 300 px, so here about 3% to 83%
of the frame width: a closer face than that, or one mostly outside the picture, can be missed. MIN_SCORE is a guess.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from shorts import models

FPS = 2.0
WIDTH = 360
MIN_SCORE = 0.8


@dataclass(frozen=True)
class Face:
    box: tuple          # (left, top, right, bottom) as fractions of the frame; may reach past 0 or 1
    score: float
    row: tuple          # the detector's 15 numbers in pixels of the sampled frame: box, five landmarks, score

    @property
    def width(self) -> float:
        return self.box[2] - self.box[0]

    @property
    def frontal(self) -> bool:
        """Both eyes apart and the nose between them: a face turned aside does not compare well."""
        eye, other, nose = self.row[4], self.row[6], self.row[8]
        span = other - eye
        pixels = self.row[2]
        return pixels > 0 and span >= 0.25 * pixels and 0.25 <= (nose - eye) / span <= 0.75


@dataclass(frozen=True)
class Sample:
    time: float
    image: Any          # the sampled BGR frame
    faces: tuple


def _load(name: str, kind: str, *args):
    try:
        import cv2
        create = getattr(cv2, kind).create
    except (ImportError, AttributeError) as error:
        raise models.ModelUnavailable(f"the {name} model needs OpenCV 4.9 or newer: {error}") from error
    path = models.fetch(name)
    with _runs(name, "load"):
        return create(str(path), "", *args)


@contextmanager
def _runs(name: str, doing: str = "run"):
    """An OpenCV that cannot take this model file makes the model unavailable: skipped, not a broken video."""
    import cv2

    try:
        yield
    except cv2.error as error:
        raise models.ModelUnavailable(f"OpenCV {cv2.__version__} cannot {doing} the {name} model") from error


def _detect(media) -> list:
    times, frames = media.frames(fps=FPS, width=WIDTH)
    if not len(frames):
        return []
    height, width = frames.shape[1:3]
    detector = _load("yunet", "FaceDetectorYN", (width, height), MIN_SCORE, 0.3, 50)
    samples = []
    for time, image in zip(times, frames):
        with _runs("yunet"):
            _, rows = detector.detect(image)
        found = []
        for row in ([] if rows is None else rows):
            x, y, w, h = (float(value) for value in row[:4])
            box = (x / width, y / height, (x + w) / width, (y + h) / height)
            found.append(Face(box, float(row[14]), tuple(float(value) for value in row)))
        found.sort(key=lambda face: face.width, reverse=True)
        samples.append(Sample(float(time), image, tuple(found)))
    return samples


def find(media) -> list:
    """The sampled frames of `media` with the faces in each. A missing model is remembered, so one video asks once."""
    def make():
        try:
            return _detect(media)
        except models.ModelUnavailable as error:
            return str(error)
    result = media.cached("faces", make)
    if isinstance(result, str):
        raise models.ModelUnavailable(result)
    return result


class Recognizer:
    def __init__(self):
        self._model = _load("sface", "FaceRecognizerSF")

    def feature(self, image, face: Face):
        import numpy as np

        with _runs("sface"):
            aligned = self._model.alignCrop(image, np.array(face.row, np.float32))
            return np.array(self._model.feature(aligned), np.float32).reshape(-1)


def similarity(one, other) -> float:
    """Cosine similarity of two features: 1 for the same picture, about 0 for unrelated faces."""
    import numpy as np

    size = float(np.linalg.norm(one) * np.linalg.norm(other))
    return float(np.dot(one, other)) / size if size else 0.0

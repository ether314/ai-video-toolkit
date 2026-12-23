"""Cuts the subject out of a frame, so that a title can sit behind it.

    cut = Cutout()                        # one is enough, and all threads can share it
    mask = None
    for frame in shot:                    # start again with mask = None at every new shot
        mask = cut.mask(frame, previous=mask)
        frame = behind(frame, draw_title(frame.copy()), mask)

The models find the thing that stands out in the picture: a car, a person, a gauge cluster. Where nothing
clearly does, the mask comes back empty and the title simply stays on top. Each model is downloaded once, on
first use, into ~/.cache/editkit/models (or EDIT_MODELS), and runs on the CPU with onnxruntime.
"""
from __future__ import annotations

import hashlib
import os
import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import requests

_RELEASES = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/"


@dataclass(frozen=True)
class Model:
    file: str
    sha256: str
    megabytes: int
    license: str


MODELS = {
    # U^2-Net made smaller. The best mix of speed and quality here.
    "silueta": Model("silueta.onnx", "75da6c8d2f8096ec743d071951be73b4a8bc7b3e51d9a6625d63644f90ffeedb",
                     44, "Apache-2.0 (U^2-Net)"),
    # tiny and about four times faster, but it misses more subjects
    "u2netp": Model("u2netp.onnx", "309c8469258dda742793dce0ebea8e6dd393174f89934733ecc8b14c76f4ddd8",
                    5, "Apache-2.0 (U^2-Net)"),
}
DEFAULT = "silueta"
_SIZE = 320                  # both networks look at a square this big

_DOWNLOADING = threading.Lock()


def available() -> str | None:
    """None if cutouts can be made, else one line saying what to do about it."""
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        return "putting titles behind the subject needs onnxruntime: pip install onnxruntime"
    except Exception as exc:                         # installed but broken, such as a missing DLL on Windows
        return f"onnxruntime will not load ({exc}): pip install --force-reinstall onnxruntime"
    return None


def model_path(model: str = DEFAULT) -> Path:
    """Where the file for `model` is kept, whether or not it has been downloaded yet."""
    if model not in MODELS:
        raise ValueError(f"unknown cutout model {model!r}: choose from {', '.join(MODELS)}")
    folder = os.environ.get("EDIT_MODELS") or Path.home() / ".cache" / "editkit" / "models"
    return Path(folder) / MODELS[model].file


def _fetch(model: str, say) -> Path:
    path = model_path(model)
    spec = MODELS[model]
    url = _RELEASES + spec.file
    with _DOWNLOADING:
        if path.is_file():
            return path
        path.parent.mkdir(parents=True, exist_ok=True)
        say(f"Downloading the {spec.megabytes} MB cutout model '{model}' (only this once) to {path}")
        part = path.with_name(f"{path.name}.{os.getpid()}.part")
        by_hand = f"You can also download {url} yourself and save it as {path}"
        try:
            digest = hashlib.sha256()
            with requests.get(url, stream=True, timeout=60) as response, part.open("wb") as out:
                response.raise_for_status()
                for block in response.iter_content(1 << 20):
                    digest.update(block)
                    out.write(block)
            if digest.hexdigest() != spec.sha256:
                raise RuntimeError(f"the download of the cutout model was damaged or changed. {by_hand}")
            part.replace(path)
        except (requests.RequestException, OSError) as exc:
            raise RuntimeError(f"could not download the cutout model: {exc}. {by_hand}") from exc
        finally:
            part.unlink(missing_ok=True)
    return path


class Cutout:
    """Makes subject masks. `mask` is safe to call from several threads, so share one object."""

    def __init__(self, model: str = DEFAULT, *, say=print):
        problem = available()
        if problem:
            raise RuntimeError(problem)
        import onnxruntime

        path = _fetch(model, say)
        options = onnxruntime.SessionOptions()
        options.log_severity_level = 3
        # the renderer and ffmpeg want the same cores, so idle threads should sleep rather than spin
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])

    def mask(self, frame_bgr: np.ndarray, previous: np.ndarray | None = None) -> np.ndarray:
        """HxW uint8, 255 = subject. Pass the mask of the frame before, from the same shot, to stop flicker."""
        rough = self._predict(frame_bgr)
        strength = _confidence(rough)
        if strength > 0:
            mask = np.rint(_refine(frame_bgr, rough) * (255 * strength)).astype(np.uint8)
        else:
            mask = np.zeros(frame_bgr.shape[:2], np.uint8)
        if previous is not None and previous.shape == mask.shape:
            mask = _steady(mask, previous)
        return mask

    def _predict(self, frame: np.ndarray) -> np.ndarray:
        picture = cv2.resize(frame, (_SIZE, _SIZE), interpolation=cv2.INTER_AREA)
        picture = cv2.cvtColor(picture, cv2.COLOR_BGR2RGB).astype(np.float32)
        picture /= max(float(picture.max()), 1.0)
        picture = (picture - np.float32([0.485, 0.456, 0.406])) / np.float32([0.229, 0.224, 0.225])
        feed = {self.session.get_inputs()[0].name: picture.transpose(2, 0, 1)[None]}
        return self.session.run([self.session.get_outputs()[0].name], feed)[0][0, 0].astype(np.float32)


def _confidence(rough: np.ndarray) -> float:
    """0 to 1: whether the network saw a subject at all, or only a faint ghost of one.

    Faint masks would leave the title half see-through in patches, so they are dropped. The step from dropped
    to kept is short on purpose: a half-strength subject looks like a mistake.
    """
    sure = rough > 0.5
    if sure.mean() < 0.005:
        return 0.0
    return float(np.clip((rough[sure].mean() - 0.74) / 0.06, 0.0, 1.0))


def _refine(frame: np.ndarray, rough: np.ndarray) -> np.ndarray:
    """Scale the network's small mask up to the frame, snapping its edges to the edges in the picture.

    This is a guided filter with a colour guide, solved on a small copy of the frame and applied at full size.
    Returns float32 in 0..1.
    """
    height, width = frame.shape[:2]
    small_w = min(width, 540)
    small = (small_w, max(1, round(height * small_w / width)))
    guide = cv2.resize(frame, small, interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    target = cv2.resize(rough, small, interpolation=cv2.INTER_LINEAR)

    def mean(x: np.ndarray) -> np.ndarray:
        return cv2.boxFilter(x, cv2.CV_32F, (13, 13))

    colour = [guide[:, :, c] for c in range(3)]
    means = [mean(c) for c in colour]
    target_mean = mean(target)
    with_target = [mean(c * target) - m * target_mean for c, m in zip(colour, means)]

    # the 3x3 colour covariance at every pixel, inverted by hand
    def covariance(i: int, j: int) -> np.ndarray:
        return mean(colour[i] * colour[j]) - means[i] * means[j] + (1e-3 if i == j else 0.0)

    bb, bg, br = covariance(0, 0), covariance(0, 1), covariance(0, 2)
    gg, gr, rr = covariance(1, 1), covariance(1, 2), covariance(2, 2)
    i_bb, i_bg, i_br = gg * rr - gr * gr, br * gr - bg * rr, bg * gr - br * gg
    i_gg, i_gr, i_rr = bb * rr - br * br, bg * br - bb * gr, bb * gg - bg * bg
    det = bb * i_bb + bg * i_bg + br * i_br
    b, g, r = with_target
    slope = [(i_bb * b + i_bg * g + i_br * r) / det,
             (i_bg * b + i_gg * g + i_gr * r) / det,
             (i_br * b + i_gr * g + i_rr * r) / det]
    offset = target_mean - sum(s * m for s, m in zip(slope, means))

    def full(x: np.ndarray) -> np.ndarray:
        return cv2.resize(mean(x), (width, height), interpolation=cv2.INTER_LINEAR)

    out = full(offset)
    for channel, s in enumerate(slope):
        out += full(s) * (frame[:, :, channel].astype(np.float32) / 255)
    # drop the haze, firm up the middle, then feather by about a pixel
    out = np.clip((out - 0.35) / 0.3, 0.0, 1.0)
    out = out * out * (3 - 2 * out)
    return cv2.GaussianBlur(out, (0, 0), max(0.5, width / 1080))


def _steady(now: np.ndarray, before: np.ndarray) -> np.ndarray:
    """Lean on the frame before where little changed (flicker), and follow where much did (movement)."""
    current, old = now.astype(np.float32), before.astype(np.float32)
    keep = 0.6 - 0.45 * (np.abs(current - old) / 255)
    return np.rint(current + (old - current) * keep).astype(np.uint8)


def behind(frame_bgr: np.ndarray, titled_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """`titled_bgr` (the frame with text on it) with the subject laid back over the text. Returns a new array."""
    if not frame_bgr.shape == titled_bgr.shape or mask.shape != frame_bgr.shape[:2]:
        raise ValueError("the frame, the titled frame and the mask must be the same size")
    out = titled_bgr.copy()
    # only the part the title changed can differ from the titled frame
    x, y, w, h = cv2.boundingRect(cv2.absdiff(frame_bgr, titled_bgr).max(axis=2))
    if w and h:
        area = slice(y, y + h), slice(x, x + w)
        share = mask[area][:, :, None].astype(np.uint16)
        mixed = frame_bgr[area].astype(np.uint16) * share + titled_bgr[area].astype(np.uint16) * (255 - share)
        out[area] = ((mixed + 127) // 255).astype(np.uint8)
    return out


def hidden(frame_bgr: np.ndarray, titled_bgr: np.ndarray, mask: np.ndarray) -> float:
    """0 to 1: how much of the title the subject would cover.

    Check it on a title's first frame: past about 0.4 the words are hard to read, so draw them on top instead.
    """
    drawn = cv2.absdiff(frame_bgr, titled_bgr).max(axis=2).astype(np.float64)
    total = drawn.sum()
    return float((drawn * mask).sum() / (255 * total)) if total else 0.0

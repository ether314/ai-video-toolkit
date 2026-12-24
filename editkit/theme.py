"""Keeps the footage on theme. A picture-and-words model (CLIP) judges every moment against the theme's words.

    judge = Judge("night drive")                 # downloads the model once, about 155 MB
    shots, left_out = judge.review(shots)        # only the stretches that fit; {file name: why} for the rest
    problems = judge.check(plan)                 # [(shot number, file name, why)] for what a plan really shows

A moment has to pass two tests:

  time of day   for a theme that names one ("night", "midnight", "daytime", "sunny" ...). A night edit shows
                no daylight and no lit sky. A shot that fails this more than a quarter of the time is dropped
                whole, since the time of day does not change within a shot.
  subject       the picture has to look more like the theme than like any of a list of unrelated scenes.

The model is a judgment call, not a guarantee: look at sheet.jpg before posting.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from editkit.plan import source_times
from editkit.render import _decoder

_REPO = "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/6b7c523703ae26e39be4b03774966f8571c7f523/"
FILES = {   # name: (where, sha256). Weights by OpenAI (MIT license), converted for onnxruntime by Xenova.
    "clip-vision.onnx": ("onnx/vision_model_quantized.onnx",
                         "583fd1110a514667812fee7d684952aaf82a99b959760c8d7dca7e0ab9839299"),
    "clip-text.onnx": ("onnx/text_model_quantized.onnx",
                       "73baab855d406190da9faa498cfedf65f15cf309f4cc7385b7b032e6d08e5c3a"),
    "clip-tokenizer.json": ("tokenizer.json",
                            "f7f3b7af117d467b58374797691a6438d3e6b9e9cef800dfd5dced7f697a90cd"),
}

RATE = 2.0              # moments judged per second of footage
NIGHT_ENOUGH = 0.45     # how sure the model must be that a picture was taken at night
BRIGHT_SKY = 110        # mean brightness of the top third above which a picture is not night
MOST_OF_A_SHOT = 0.25   # a larger share of wrong time of day rules out the whole shot
SHORTEST = 0.9          # seconds: on-theme stretches shorter than this are not worth cutting from

_NIGHT = re.compile(r"\b(night(s|time|life)?|midnight|after dark|neon)\b")
_DAY = re.compile(r"\b(daytime|daylight|sunny|sunshine|morning|noon|midday|afternoon)\b")
_TIME_PAIRS = [("a photo taken at night", "a photo taken during the day"),
               ("a night scene", "a daytime scene"),
               ("a dark night outside", "bright daylight outside")]
# Scenes a moment is weighed against. One that shares a word with the theme is left out of the comparison.
_OTHERS = {
    "a sunny day at the beach": "beach sea ocean sand surf summer holiday vacation",
    "a forest or a garden with flowers": "forest garden flower tree nature hike hiking park spring",
    "a plate of food on a table": "food dinner lunch breakfast meal restaurant eating cooking kitchen recipe cafe coffee",
    "a person working in an office": "office work working desk job study business meeting computer coding",
    "a cute dog or cat": "dog puppy cat kitten pet animal",
    "a bedroom or living room": "bedroom room home house interior apartment cozy",
    "people exercising in a gym": "gym workout fitness exercise training lifting sport run running boxing",
    "a mountain landscape": "mountain hike hiking travel nature road trip roadtrip climbing",
    "a football or basketball game": "football soccer basketball game sport match stadium",
    "a classroom": "class classroom school student college university study",
    "a wedding or a birthday party": "wedding birthday party celebration friends club",
    "a snow covered landscape": "snow winter ski skiing snowboard christmas cold",
    "someone cooking in a kitchen": "cooking cook kitchen food recipe chef baking dinner",
    "the sea with boats": "sea ocean boat sailing beach fishing lake water",
    "a child playing": "child children kid baby family play",
}


def models_dir() -> Path:
    return Path(os.environ.get("EDIT_MODELS") or Path.home() / ".cache" / "editkit" / "models")


def downloaded() -> bool:
    return all((models_dir() / name).is_file() for name in FILES)


def _fetch(say) -> Path:
    folder = models_dir()
    if downloaded():
        return folder
    import requests

    folder.mkdir(parents=True, exist_ok=True)
    say(f"Downloading the theme model (about 155 MB, only this once) to {folder}")
    for name, (where, sha256) in FILES.items():
        path = folder / name
        if path.is_file():
            continue
        part = path.with_name(f"{name}.{os.getpid()}.part")
        by_hand = f"you can also download {_REPO + where} yourself and save it as {path}"
        try:
            digest = hashlib.sha256()
            with requests.get(_REPO + where, stream=True, timeout=60) as response, part.open("wb") as out:
                response.raise_for_status()
                for block in response.iter_content(1 << 20):
                    digest.update(block)
                    out.write(block)
            if digest.hexdigest() != sha256:
                raise RuntimeError(f"the download of the theme model was damaged or changed; {by_hand}")
            part.replace(path)
        except (requests.RequestException, OSError) as exc:
            raise RuntimeError(f"could not download the theme model: {exc}; {by_hand}. "
                               "Or pass --theme none to skip the check.") from exc
        finally:
            part.unlink(missing_ok=True)
    return folder


class Clip:
    """The model itself: unit vectors for pictures and for words, comparable with each other."""

    def __init__(self, *, say=print):
        try:
            import onnxruntime
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise RuntimeError(f"checking the theme needs onnxruntime and tokenizers ({exc}): pip install -r "
                               "requirements-edit.txt, or pass --theme none to skip the check") from exc
        folder = _fetch(say)
        options = onnxruntime.SessionOptions()
        options.log_severity_level = 3
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self._vision, self._words = (onnxruntime.InferenceSession(str(folder / name), options,
                                                                  providers=["CPUExecutionProvider"])
                                     for name in ("clip-vision.onnx", "clip-text.onnx"))
        tokenizer = Tokenizer.from_file(str(folder / "clip-tokenizer.json"))
        self._tokens = tokenizer if hasattr(tokenizer, "encode") else tokenizer.compile()    # tokenizers 1.0

    @staticmethod
    def _unit(vector: np.ndarray) -> np.ndarray:
        return vector / np.linalg.norm(vector)

    def picture(self, frame_bgr: np.ndarray) -> np.ndarray:
        x = cv2.resize(frame_bgr, (224, 224), interpolation=cv2.INTER_AREA)[:, :, ::-1].astype(np.float32) / 255
        x = (x - np.float32([0.48145466, 0.4578275, 0.40821073])) / np.float32([0.26862954, 0.26130258, 0.27577711])
        return self._unit(self._vision.run(["image_embeds"], {"pixel_values": x.transpose(2, 0, 1)[None]})[0][0])

    def words(self, text: str) -> np.ndarray:
        ids = np.array([self._tokens.encode(text).ids[:77]], np.int64)
        return self._unit(self._words.run(["text_embeds"], {"input_ids": ids})[0][0])


@dataclass(frozen=True)
class Moment:
    night: float        # 0..1, how much the picture looks taken at night
    sky: float          # mean brightness of the top third, 0..255
    margin: float       # likeness to the theme minus likeness to the closest unrelated scene


def _stem(text: str) -> set[str]:
    return {word[:-1] if len(word) > 3 and word.endswith("s") else word for word in re.findall(r"\w+", text.lower())}


class Judge:
    def __init__(self, theme: str, *, model=None, say=print):
        self.theme = theme.strip()
        if not self.theme:
            raise ValueError("the theme is empty")
        self.model = model or Clip(say=say)
        low = self.theme.lower()
        self.time = "night" if _NIGHT.search(low) else "day" if _DAY.search(low) else None
        said = _stem(low)
        self._theme = self.model.words(self.theme) + self.model.words(f"a photo of {self.theme}")
        self._theme /= np.linalg.norm(self._theme)
        self._others = np.stack([self.model.words(scene) for scene, keys in _OTHERS.items() if not said & _stem(keys)])
        self._times = [(self.model.words(a), self.model.words(b)) for a, b in _TIME_PAIRS]

    def measure(self, frame_bgr: np.ndarray) -> Moment:
        e = self.model.picture(frame_bgr)
        night = np.mean([1 / (1 + math.exp(-100 * float(e @ a - e @ b))) for a, b in self._times])
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        return Moment(float(night), float(gray[: len(gray) // 3].mean()), float(e @ self._theme - (self._others @ e).max()))

    def wrong_time(self, moment: Moment) -> str | None:
        if self.time == "night" and (moment.night < NIGHT_ENOUGH or moment.sky > BRIGHT_SKY):
            return "daylight"
        if self.time == "day" and moment.night >= NIGHT_ENOUGH:
            return "night, not day"
        return None

    def why_not(self, moment: Moment) -> str | None:
        """None if the moment fits the theme."""
        return self.wrong_time(moment) or (None if moment.margin > 0 else "does not look like the theme")

    # ----------------------------------------------------------------------- footage
    def _moments(self, shot) -> list[Moment]:
        """One judgment every 1/RATE seconds from the start of the shot."""
        spec = {"clip": shot.path, "in": shot.start, "focus": shot.focus, "image": shot.is_image,
                "hdr": shot.hdr, "bt601": shot.bt601}
        wanted = 1 if shot.is_image else max(1, math.ceil((shot.end - shot.start) * RATE - 1e-6))
        stream = _decoder(spec, wanted / RATE, RATE, 270, 480)
        try:
            found = []
            for k in range(wanted):
                frame = stream.get(k)
                if stream.count <= k:           # the file ended a little early
                    break
                found.append(self.measure(np.ascontiguousarray(frame)))
            return found
        finally:
            stream.close()

    def _known(self, shot, cache: Path) -> list[Moment]:
        """_moments, remembered between runs for as long as the file, the crop and the theme stay the same."""
        stat = Path(shot.path).stat()
        key = json.dumps([1, self.theme.lower(), shot.path, stat.st_size, stat.st_mtime_ns, shot.start, shot.end,
                          shot.focus])
        note = cache / f"{hashlib.sha1(key.encode()).hexdigest()[:20]}.json"
        try:
            return [Moment(*values) for values in json.loads(note.read_text(encoding="utf-8"))]
        except (OSError, ValueError, TypeError):
            pass
        found = self._moments(shot)
        try:
            cache.mkdir(parents=True, exist_ok=True)
            note.write_text(json.dumps([dataclasses.astuple(m) for m in found]), encoding="utf-8")
        except OSError:
            pass                                # only a speed-up
        return found

    def review(self, shots: list, *, cache: Path | None = None) -> tuple[list, dict[str, str]]:
        """The stretches of footage that fit the theme, as shots, and {file name: why} for files left out
        altogether."""
        cache = cache or models_dir() / "judged"
        kept, reasons, used = [], {}, set()
        for shot in shots:
            moments = self._known(shot, cache)
            wrong = [self.wrong_time(m) for m in moments]
            if not moments or sum(map(bool, wrong)) > MOST_OF_A_SHOT * len(moments):
                reasons.setdefault(shot.path, next(filter(None, wrong), "no picture could be read"))
                continue
            faults = [self.why_not(m) for m in moments]
            if shot.is_image:
                stretches = [] if faults[0] else [shot]
            else:
                stretches = _stretches(shot, faults)
            if stretches:
                kept += stretches
                used.add(shot.path)
            else:
                reasons.setdefault(shot.path, next(filter(None, faults), "only very short moments fit"))
        return kept, {Path(path).name: why for path, why in reasons.items() if path not in used}

    # ----------------------------------------------------------------------- the finished plan
    def check(self, plan: dict) -> list[tuple[int, str, str]]:
        """Looks at what each shot of a plan actually shows, and returns those that stray from the theme."""
        bad = []
        for number, segment in enumerate(plan["segments"], 1):
            fps = plan["fps"]
            times, span = source_times(segment["frames"], fps, segment["speed"])
            count = 1 if segment.get("image") else max(2, math.ceil(span * 4) + 1)
            rate = 30.0
            stream = _decoder(segment, span + 0.2, rate, 270, 480)
            try:
                for t in np.linspace(0.0, float(times[-1]), count):
                    why = self.why_not(self.measure(np.ascontiguousarray(stream.get(int(round(t * rate))))))
                    if why:
                        bad.append((number, Path(segment["clip"]).name, why))
                        break
            finally:
                stream.close()
        return bad


def _stretches(shot, faults: list) -> list:
    """`shot` cut down to its runs of fitting moments. A moment stands for the half second that follows it,
    and that half second also has to end well."""
    step = 1 / RATE
    good = [not faults[k] and (k + 1 >= len(faults) or not faults[k + 1]) for k in range(len(faults))]
    out, k = [], 0
    while k < len(good):
        if not good[k]:
            k += 1
            continue
        last = k
        while last + 1 < len(good) and good[last + 1]:
            last += 1
        start = shot.start + k * step
        end = shot.end if last == len(good) - 1 else shot.start + (last + 1) * step
        whole = k == 0 and last == len(good) - 1
        if whole or end - start >= SHORTEST:
            a = int(round(k * step / 0.5))
            b = max(a + 1, int(math.ceil((end - shot.start) / 0.5 - 1e-6)))
            part = {name: getattr(shot, name)[a:b] or getattr(shot, name)[-1:] for name in ("motion", "blown", "detail")}
            out.append(dataclasses.replace(shot, start=round(start, 3), end=round(end, 3), **part))
        k = last + 1
    return out

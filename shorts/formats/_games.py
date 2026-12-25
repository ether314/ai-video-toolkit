"""What the round games (quiz, this_or_that, myth_vs_fact) share. Not a format itself: the "_" keeps the plugin
loader away.

The rounds are a small JSON, given inline or as a file: `--option rounds=rounds.json`. It is a list of rounds, or

    {"title": "...", "hook": "...", "prompt": "...", "hashtags": ["..."], "rounds": [...]}

--title, --text (the hook) and --option hook=, prompt=, hashtags= win over the file. A round's picture is named by
the file name (or path) of one of the --assets; rounds that name none take the other pictures and videos in an
order set by the seed, so name the picture whenever it matters. A video is shown from its start.

An audio asset becomes the music. Without one a quiet bed is synthesized, as are the tick, ding, buzz and pop:
no samples. They are kept in ~/.cache/shorts-sounds (or $SHORTS_SOUNDS) under names made from their content, and
listed in the meta as "generated" so they count as neither unrecorded nor AI-made material.

All timings, levels and length limits are guesses, none measured. The limits keep texts that are on screen
together from covering each other.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import random
import tempfile
import wave
from pathlib import Path

import numpy as np

from shorts.timeline import Clip, Text, Timeline, Track

RATE = 48000
MAX_ROUNDS = 10
COUNT = 3                  # the timer counts 3, 2, 1
STEP = 1.0                 # seconds per count
INTRO = 1.5                # the hook alone, before the first round
OUTRO = 2.5                # the comment prompt
MUSIC_DB = -8.0            # a song is turned down so the effects are heard over it
TOP, BOTTOM, FULL = (0.0, 0.0, 1.0, 0.5), (0.0, 0.5, 1.0, 0.5), (0.0, 0.0, 1.0, 1.0)
_SETTINGS = ("title", "hook", "prompt", "hashtags")
_LICENSE = "generated in code, no samples"


# --------------------------------------------------------------------------- the rounds
def load(options: dict, keys: tuple, required: tuple) -> tuple[list, dict]:
    """(rounds, settings). A key no round or file has is refused, so a typo is not dropped without a word."""
    given = options.get("rounds")
    if given is None:
        raise ValueError("give the rounds: --option rounds=rounds.json")
    data = given
    if isinstance(given, str):
        path = Path(given).expanduser()
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
        except OSError as error:
            raise ValueError(f"cannot read the rounds file {given}: {error.strerror}") from error
        except ValueError as error:
            raise ValueError(f"{path.name} is not valid JSON: {error}") from error
    if isinstance(data, list):
        data = {"rounds": data}
    if not isinstance(data, dict) or not isinstance(data.get("rounds"), list):
        raise ValueError('the rounds must be a list, or an object with a "rounds" list')
    unknown = sorted(set(data) - {"rounds", *_SETTINGS})
    if unknown:
        raise ValueError(f"the rounds file has unknown keys: {', '.join(unknown)}")
    rounds = data["rounds"]
    if not 1 <= len(rounds) <= MAX_ROUNDS:
        raise ValueError(f"give 1 to {MAX_ROUNDS} rounds, not {len(rounds)}")
    for number, item in enumerate(rounds, 1):
        if not isinstance(item, dict):
            raise ValueError(f"round {number} must be an object")
        unknown = sorted(set(item) - set(keys))
        if unknown:
            raise ValueError(f"round {number} has unknown keys: {', '.join(unknown)}; there are: {', '.join(keys)}")
        missing = [key for key in required if item.get(key) in (None, "")]
        if missing:
            raise ValueError(f"round {number} needs {' and '.join(missing)}")
    settings = {key: data[key] for key in _SETTINGS if data.get(key) not in (None, "")}
    settings.update({key: options[key] for key in _SETTINGS if options.get(key) not in (None, "")})
    if options.get("text") not in (None, ""):
        settings["hook"] = options["text"]
    return rounds, settings


def words(value, what: str, limit: int) -> str:
    """One line of on-screen text, at most `limit` characters."""
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise ValueError(f"{what} must be text")
    text = " ".join(str(value).split())
    if not text:
        raise ValueError(f"{what} is empty")
    if len(text) > limit:
        raise ValueError(f"{what} is {len(text)} characters long; at most {limit} fit: {text[:40]!r}...")
    return text


def hold_for(options: dict, rounds: int, fixed: float, default: float, low: float, high: float) -> float:
    """How long each round stays after its timer. --seconds stretches this, and only this."""
    wanted = options.get("seconds")
    if wanted is None:
        return default
    each = (float(wanted) - fixed) / rounds
    if not low - 1e-6 <= each <= high + 1e-6:
        raise ValueError(f"with {rounds} round(s) the video can be {fixed + rounds * low:g} to "
                         f"{fixed + rounds * high:g} seconds long, not {float(wanted):g}")
    return round(each, 3)


class Pictures:
    """Which asset each round shows."""

    def __init__(self, assets: list, named: list, seed: int):
        self.visual = [a for a in assets if a.kind in ("image", "video")]
        if not self.visual:
            raise ValueError("this format needs at least one image or video asset")
        claimed = {self.find(name).path for name in named if name not in (None, "")}
        self.pool = [a for a in self.visual if a.path not in claimed] or list(self.visual)
        random.Random(seed).shuffle(self.pool)
        self.taken = 0

    def find(self, name):
        if not isinstance(name, str):
            raise ValueError(f"a picture is named by its file name, not {name!r}")
        path = os.path.abspath(os.path.expanduser(name))
        found = ([a for a in self.visual if os.path.abspath(a.path) == path]
                 or [a for a in self.visual if Path(a.path).name == name])
        if len(found) != 1:
            why = "more than one asset is" if found else "no image or video in --assets is"
            raise ValueError(f"{why} called {name!r}" + ("; give its path" if found else ""))
        return found[0]

    def get(self, name=None, *, avoid=None):
        """The named picture, or the next one dealt, which is `avoid` only if there is no other."""
        if name not in (None, ""):
            return self.find(name)
        for _ in self.pool:
            asset = self.pool[self.taken % len(self.pool)]
            self.taken += 1
            if avoid is None or asset.path != avoid.path:
                break
        else:                                  # the pool holds nothing else: take a named one instead
            asset = next((a for a in self.visual if a.path != avoid.path), asset)
        return asset


# --------------------------------------------------------------------------- sounds
def _times(seconds: float) -> np.ndarray:
    return np.arange(round(seconds * RATE)) / RATE


def _tone(t: np.ndarray, partials, decay: float) -> np.ndarray:
    wave_ = sum(level * np.sin(2 * np.pi * hz * t) for hz, level in partials)
    return wave_ * np.minimum(1.0, t / 0.003) * np.exp(-t / decay)


def _effect(name: str) -> np.ndarray:
    if name == "tick":
        return 0.5 * _tone(_times(0.07), ((1500, 1.0), (3000, 0.3)), 0.014)
    if name == "ding":
        return 0.35 * _tone(_times(0.8), ((880, 1.0), (1320, 0.5), (2637, 0.25)), 0.22)
    if name == "buzz":
        t = _times(0.45)
        square = sum(np.sin(2 * np.pi * 140 * k * t) / k for k in (1, 3, 5, 7))
        return 0.3 * square * np.minimum(1.0, np.minimum(t / 0.005, (t[-1] - t) / 0.08))
    t = _times(0.16)                                                    # "pop": a short upward sweep
    return 0.5 * np.sin(2 * np.pi * (300 * t + 2000 * t * t)) * np.minimum(1.0, t / 0.003) * np.exp(-t / 0.045)


def _bed(seconds: float) -> np.ndarray:
    """A quiet chord with a soft pulse twice a second, so the video is never silent between effects."""
    t = _times(seconds)
    chord = sum(np.sin(2 * np.pi * hz * t) for hz in (220.0, 277.18, 329.63))
    beat = np.mod(t, 0.5)
    pulse = np.sin(2 * np.pi * 110 * beat) * np.minimum(1.0, beat / 0.004) * np.exp(-beat / 0.09)
    return (0.03 * chord + 0.12 * pulse) * np.minimum(1.0, np.minimum(t / 0.05, (seconds - t) / 0.3).clip(0))


def _write(name: str, samples: np.ndarray) -> str:
    """The samples as a mono 16-bit WAV in the sound cache; the same samples give the same path."""
    data = io.BytesIO()
    with wave.open(data, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(RATE)
        handle.writeframes((np.clip(samples, -1.0, 1.0) * 32767).astype("<i2").tobytes())
    content = data.getvalue()
    folder = Path(os.environ.get("SHORTS_SOUNDS") or Path.home() / ".cache" / "shorts-sounds").resolve()
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}-{hashlib.sha256(content).hexdigest()[:12]}.wav"
    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as part:       # never a half-written file
        part.write(content)
    os.replace(part.name, path)
    return str(path)


# --------------------------------------------------------------------------- the video
class Game:
    """Collects the clips, texts and sounds of the rounds; `now` is where the next part starts."""

    def __init__(self, ident: str):
        self.format = ident
        self.clips, self.texts, self.tracks, self.said, self.now = [], [], [], [], 0.0
        self._effects: dict[str, str] = {}

    def picture(self, asset, seconds: float, *, start: float | None = None, region=FULL, transition: str = "cut",
                motion: str = "zoom_in") -> None:
        self.clips.append(Clip(asset.path, start=self.now if start is None else start, duration=round(seconds, 3),
                               region=region, transition=transition,
                               motion=motion if asset.kind == "image" else "none"))

    def text(self, value: str, start: float, seconds: float, role: str, position: str, *,
             lit: bool = False) -> None:
        start, seconds = round(start, 3), round(seconds, 3)
        # one "word" covering the whole text is drawn in the highlight color
        timed = [[value, start, round(start + seconds, 3)]] if lit else []
        self.texts.append(Text(value, start, seconds, role=role, position=position, style="box", words=timed))

    def sound(self, name: str, at: float) -> None:
        if name not in self._effects:
            self._effects[name] = _write(name, _effect(name))
        self.tracks.append(Track(self._effects[name], role="sfx", start=round(at, 3)))

    def countdown(self, start: float, position: str) -> float:
        """3, 2, 1 with a tick each. Returns the time the timer ends."""
        for i in range(COUNT):
            self.text(str(COUNT - i), start + i * STEP, STEP, "title", position)
            self.sound("tick", start + i * STEP)
        return round(start + COUNT * STEP, 3)

    def prompt(self, value: str, position: str) -> None:
        """The comment prompt, over the last OUTRO seconds of the last round's pictures."""
        self.text(value, self.now, OUTRO, "cta", position)
        self.sound("pop", self.now)
        self.said.append(value)
        self.now = round(self.now + OUTRO, 3)

    def finish(self, assets: list, options: dict, settings: dict, prompt: str, hashtags: tuple) -> Timeline:
        generated = list(self._effects.values())
        songs = [a for a in assets if a.kind == "audio"]
        if songs:
            song = random.Random(options.get("seed", 0)).choice(songs)
            self.tracks.append(Track(song.path, role="music", duration=self.now, gain_db=MUSIC_DB))
        else:
            bed = _write("bed", _bed(self.now))
            generated.append(bed)
            self.tracks.append(Track(bed, role="music"))
        tags = settings.get("hashtags", list(hashtags))
        if not isinstance(tags, (list, str)):
            raise ValueError("hashtags must be a list of tags or a string")
        meta = {"format": self.format, "caption": prompt, "hashtags": tags, "say": "\n".join(self.said), "generated": generated,
                "credits": [{"path": path, "source": "synthesized", "credit": "sounds synthesized in code",
                             "license": _LICENSE} for path in generated]}
        if settings.get("title"):
            meta["title"] = words(settings["title"], "the title", 100)
        return Timeline(clips=self.clips, texts=self.texts, tracks=self.tracks, meta=meta)

"""Text to speech on this computer: one WAV per line, each with the length it really has.

    spoken = tts.speak(["First line.", "Second line."], Path("narration"), tts.backend("phonon"))
    spoken.lines[1].start, spoken.lines[1].duration     # seconds, from the samples in the file
    spoken.add_to(timeline, at=1.0)                     # "voice" tracks, and the AI flag, for the renderer

speak() writes line-001.wav, line-002.wav, ... (mono, 16 bit), a <name>.meta.json beside each (so `make` and the
library keep the AI flag) and lines.json with the text, start and duration of every line. Every line is spoken
before any is written: one the engine cannot say, or that comes out silent, stops the run and leaves the folder as
it was. A folder's earlier lines are replaced, and a file of the same name that lines.json does not list is never
overwritten. A <name>.meta.json describes every media file of that name, so a folder with another one (a line-001.mp3
beside where line-001.wav goes, or went) is refused: its details would be written over or removed. The new files are
written aside first (a .say-* folder inside), then moved into place. While they are
moved, lines.json says "incomplete" and lists every file of both runs, so a run that stops there can be run again;
and no WAV stands without its own .meta.json.

The engine is a TTSBackend, so it can be swapped: subclass it and add the class to BACKENDS.

    phonon  Phonon 31M through the `ptts` package (pip install ptts). Weights Apache-2.0, runtime MIT/Apache-2.0,
            English only, 24 kHz. Only the 31M: the other Phonon sizes may not be used commercially. ptts downloads
            MODEL once from huggingface.co into the Hugging Face cache, not ~/.cache/shorts-models: the commit in
            MODEL pins what is fetched, in place of a SHA-256. SHORTS_OFFLINE makes it read that cache only. Only
            the voices that come with the model are taken: ptts would look any other name up in a separate voice
            catalog, whose terms have not been read. Voice cloning is not offered. The Linux wheel of ptts needs a
            processor with AVX2.
    tone    NOT SPEECH: one beep per word, for tests and for trying out timing without the model.

Without the package or the model the answer is TTSUnavailable, which a caller reports as skipped.

Nothing here has an ear. What is measured is how long each line is and that it is not silent, never that the words
were said, or said right: listen before you post. A line spoken faster than MOST_WORDS_PER_S is warned about as
possibly cut short; that number is a guess.
"""
from __future__ import annotations

import json
import math
import os
import re
import tempfile
import unicodedata
import wave
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from shorts.assets import kind_of
from shorts.timeline import Timeline, Track

MODEL = "hf://gradium/phonon-31m-en@92741c5b07d085ff840e26fea8ce43110b87852f"    # the one ptts 0.10.2 names
GAP_S = 0.25                 # the pause between one line and the next
SILENT_PEAK = 0.001          # -60 dBFS
MOST_WORDS_PER_S = 6.0       # a guess: people speak 2 to 4
FEWEST_WORDS = 4             # too few words to tell a rate from
MANIFEST = "lines.json"
_OURS = re.compile(r"line-\d{3,}\.wav")


class TTSUnavailable(RuntimeError):
    """The engine cannot run here: its package or its model is missing."""


class TTSFailed(RuntimeError):
    """The engine ran and did not give usable sound."""


class TTSWriteFailed(RuntimeError):
    """The files could not be written. The message says whether the folder was changed."""


class TTSBackend:
    name = ""
    speech = True            # False: a stand-in that makes sound, not words
    ai_generated = True      # whether what it makes is an AI voice

    def __init__(self, voice: str | None = None):
        self.voice = voice

    def refuse(self, text: str) -> str:
        """Why this engine cannot say the line, or "" when it can. Asked before anything is loaded."""
        return ""

    def load(self) -> None:
        """Get ready to speak. TTSUnavailable when it cannot here, ValueError when the voice is unknown."""

    def synth(self, text: str) -> tuple:
        """(mono float samples from -1 to 1, samples per second)."""
        raise NotImplementedError


@contextmanager
def _offline():
    """Keeps the Hugging Face download off while SHORTS_OFFLINE is set."""
    if not os.environ.get("SHORTS_OFFLINE"):
        yield
        return
    before = os.environ.get("HF_HUB_OFFLINE")
    os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        yield
    finally:
        if before is None:
            del os.environ["HF_HUB_OFFLINE"]
        else:
            os.environ["HF_HUB_OFFLINE"] = before


class Phonon(TTSBackend):
    name = "phonon"
    _model = None

    def refuse(self, text: str) -> str:
        foreign = sorted({c for c in text if c.isalpha() and unicodedata.category(c) != "Lm"
                          and "LATIN" not in unicodedata.name(c, "")})
        return f"has letters an English voice cannot read: {' '.join(foreign[:8])}" if foreign else ""

    def load(self) -> None:
        if self._model is not None:
            return
        try:
            import ptts
        except ImportError as error:
            raise TTSUnavailable(f"Phonon needs the ptts package (pip install ptts): {error}") from error
        try:
            with _offline():
                model = ptts.TTS(MODEL, lang="en")
        except Exception as error:      # ptts raises its own types
            raise TTSUnavailable(f"the Phonon 31M model could not be loaded: {error}") from error
        if self.voice is not None and self.voice not in model.voices:
            raise ValueError(f"the Phonon model has no voice {self.voice!r}; it has: {', '.join(model.voices)}")
        self._model = model

    def synth(self, text: str) -> tuple:
        self.load()
        return self._model.synth(text, voice=self.voice), self._model.sample_rate


class Tone(TTSBackend):
    name = "tone"
    speech = False
    ai_generated = False
    RATE = 24000
    BEEP_S = 0.24
    PAUSE_S = 0.06

    def load(self) -> None:
        if self.voice is not None:
            raise ValueError("the tone stand-in has no voices")

    def synth(self, text: str) -> tuple:
        import numpy as np

        self.load()
        at = np.arange(int(self.RATE * self.BEEP_S)) / self.RATE
        beep = np.concatenate([0.25 * np.sin(2 * np.pi * 440 * at), np.zeros(int(self.RATE * self.PAUSE_S))])
        return np.tile(beep, len(text.split())).astype(np.float32), self.RATE


BACKENDS = {backend.name: backend for backend in (Phonon, Tone)}


def backend(name: str, voice: str | None = None) -> TTSBackend:
    if name not in BACKENDS:
        raise ValueError(f"no speech engine called {name!r}; there are: {', '.join(sorted(BACKENDS))}")
    return BACKENDS[name](voice)


@dataclass(frozen=True)
class Line:
    text: str
    path: Path
    start: float             # seconds from the start of the narration
    duration: float          # of the sound in the file, silence at its ends included


@dataclass(frozen=True)
class Spoken:
    lines: tuple
    warnings: tuple
    manifest: Path
    ai_generated: bool

    @property
    def duration(self) -> float:
        return round(self.lines[-1].start + self.lines[-1].duration, 3)

    def add_to(self, timeline: Timeline, at: float = 0.0) -> None:
        """Put the lines on `timeline` as "voice" tracks, the first one `at` seconds in. An AI voice marks the
        timeline AI-made: the renderer reads timeline.meta, not the .meta.json beside a track."""
        timeline.tracks += [Track(str(line.path), role="voice", start=round(at + line.start, 3),
                                  duration=line.duration) for line in self.lines]
        if self.ai_generated:
            timeline.meta["ai_generated"] = True


def _meta_of(wav: str) -> str:
    return Path(wav).with_suffix(".meta.json").name


def _earlier(folder: Path) -> list:
    """The sound files an earlier run wrote here, as its lines.json lists them. ValueError when a lines.json is there
    that speak() did not write."""
    manifest = folder / MANIFEST
    if not os.path.lexists(manifest):      # a link that leads nowhere is not ours to replace
        return []
    try:
        record = json.loads(manifest.read_text(encoding="utf-8"))
        lines = record["lines"]
        # speak() always lists a line, and names its engine or (while it moves the files) says "incomplete"
        if not (isinstance(lines, list) and lines and ("engine" in record or record.get("incomplete") is True)):
            raise ValueError("speak() did not write it")
        names = [line["file"] for line in lines]
        if not all(isinstance(name, str) and _OURS.fullmatch(name) for name in names):
            raise ValueError("it lists other files")
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ValueError(f"{manifest} is not a list of spoken lines ({type(error).__name__}): "
                         "choose another folder, or move it away") from error
    return names


def _shares_meta(folder: Path, wavs: set) -> Path | None:
    """A media file in `folder`, not one of `wavs`, that the .meta.json of one of them describes too. Letter case is
    ignored: on some disks the two names are one file."""
    if not folder.is_dir():
        return None
    metas = {_meta_of(wav).casefold() for wav in wavs}
    return next((other for other in sorted(folder.iterdir())
                 if other.name not in wavs and kind_of(other) and not other.is_dir()
                 and _meta_of(other.name).casefold() in metas), None)


def _sound(engine: TTSBackend, number: int, text: str) -> tuple:
    """(16-bit samples, rate) of one line, or TTSFailed."""
    import numpy as np

    try:
        samples, rate = engine.synth(text)
        samples, rate = np.asarray(samples, dtype=np.float32), int(rate)
    except Exception as error:
        raise TTSFailed(f"line {number} could not be spoken: {error}") from error
    if samples.ndim != 1 or not len(samples) or rate <= 0:
        raise TTSFailed(f"line {number} came back with no sound")
    if not np.isfinite(samples).all():
        raise TTSFailed(f"line {number} came back as damaged sound (not numbers)")
    peak = float(np.abs(samples).max())
    if peak < SILENT_PEAK:
        raise TTSFailed(f"line {number} came out silent: {text!r}")
    return (samples / max(1.0, peak) * 32767).astype("<i2"), rate


def speak(texts: list, folder: str | Path, engine: TTSBackend, *, gap: float = GAP_S) -> Spoken:
    """Say each text as one line into `folder`. ValueError: the request is wrong. TTSUnavailable: the engine cannot
    run here. TTSFailed: a line gave no usable sound. In all three, nothing is written. TTSWriteFailed: the files
    could not be written."""
    folder = Path(folder).expanduser().resolve()
    texts = [" ".join(str(text).split()) for text in texts]
    if not texts:
        raise ValueError("there are no lines to say")
    if not (math.isfinite(gap) and gap >= 0):
        raise ValueError(f"the gap between lines is 0 seconds or more, not {gap}")
    for number, text in enumerate(texts, 1):
        if not any(c.isalnum() for c in text):
            raise ValueError(f"there is nothing to say in line {number}: {text!r}")
        why = engine.refuse(text)
        if why:
            raise ValueError(f"line {number} {why}")

    names = [f"line-{number:03}.wav" for number in range(1, len(texts) + 1)]
    earlier = _earlier(folder)
    ours = {name for wav in earlier for name in (wav, _meta_of(wav))}
    for name in (name for wav in names for name in (wav, _meta_of(wav))):
        if name not in ours and os.path.lexists(folder / name):
            raise ValueError(f"{folder / name} is already there and {MANIFEST} does not list it: "
                             "choose another folder, or move it away")
    other = _shares_meta(folder, {*names, *earlier})
    if other:
        raise ValueError(f"{other} goes by {_meta_of(other.name)}, which this run would write or remove: "
                         "choose another folder, or move it away")

    engine.load()
    sounds = [_sound(engine, number, text) for number, text in enumerate(texts, 1)]

    lines, warnings, at = [], [], 0.0
    for number, (text, name, (pcm, rate)) in enumerate(zip(texts, names, sounds), 1):
        duration = len(pcm) / rate
        words = len(text.split())
        if engine.speech and words >= FEWEST_WORDS and words / duration > MOST_WORDS_PER_S:
            warnings.append(f"line {number} is {duration:.1f} s for {words} words, too fast for speech: it may be "
                            "cut short (judged from its length only), listen to it")
        lines.append(Line(text, folder / name, round(at, 3), round(duration, 3)))
        at += duration + gap

    spoken = Spoken(tuple(lines), tuple(warnings), folder / MANIFEST, engine.ai_generated)
    record = {"engine": engine.name, "model": MODEL if engine.name == Phonon.name else None, "voice": engine.voice,
              "speech": engine.speech, "ai_generated": engine.ai_generated, "gap_s": gap,
              "duration": spoken.duration, "warnings": warnings,
              "lines": [{"text": line.text, "file": line.path.name, "start": line.start, "duration": line.duration}
                        for line in lines]}
    _write(folder, earlier, spoken, sounds, engine, record)
    return spoken


def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _write(folder: Path, earlier: list, spoken: Spoken, sounds: list, engine: TTSBackend, record: dict) -> None:
    """Write everything aside, then move it into place (the module docstring says what a stop leaves)."""
    folder.mkdir(parents=True, exist_ok=True)
    changed = False
    try:
        with tempfile.TemporaryDirectory(prefix=".say-", dir=folder) as temporary:
            stage = Path(temporary)
            for line, (pcm, rate) in zip(spoken.lines, sounds):
                details = {"ai_generated": engine.ai_generated, "source": "tts", "engine": engine.name,
                           "narration": line.text, "tags": ["narration" if engine.speech else "tone"]}
                _write_json(stage / _meta_of(line.path.name), details)
                with wave.open(str(stage / line.path.name), "wb") as out:
                    out.setnchannels(1)
                    out.setsampwidth(2)
                    out.setframerate(rate)
                    out.writeframes(pcm.tobytes())
            _write_json(stage / MANIFEST, record)

            new = {line.path.name for line in spoken.lines}
            every = sorted(new.union(earlier))
            _write_json(stage / "pending.json", {"incomplete": True, "lines": [{"file": wav} for wav in every]})
            os.replace(stage / "pending.json", spoken.manifest)
            changed = True
            for wav in every:
                (folder / wav).unlink(missing_ok=True)      # first: a WAV never stands beside another one's meta
                if wav in new:
                    os.replace(stage / _meta_of(wav), folder / _meta_of(wav))
                    os.replace(stage / wav, folder / wav)
                else:
                    (folder / _meta_of(wav)).unlink(missing_ok=True)
            os.replace(stage / MANIFEST, spoken.manifest)
    except OSError as error:
        state = f"{folder} is now incomplete, run it again" if changed else "nothing was written"
        raise TTSWriteFailed(f"the files could not be written, {state}: {error}") from error

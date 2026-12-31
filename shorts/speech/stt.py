"""Speech to text with word timings, on this computer: faster-whisper (MIT) with a tiny English model.

    from shorts.speech import stt
    heard = stt.transcribe(path)                  # any video or sound file; model="tiny.en" or "base.en"
    heard.words                                   # (Word(text, start, end, probability), ...), seconds
    lined = stt.align(heard, script_text)         # the script's own words, with the times they were said

Times are on the file's own timeline: a sound track that starts late is counted from the start of the file.

faster-whisper is optional (requirements-shorts.txt) and its model is downloaded on first use, from the pinned
commit in shorts/models.py. Without either, transcribe() raises models.ModelUnavailable: the caller says
skipped. A silent file has no words and needs neither. The model's voice activity filter is on, so that it is
not asked to make words out of music or noise; it can still do so.

Only ENGLISH is transcribed. These models cannot tell which language they hear, so other speech comes out as
English-looking words. The one sign of it is a low probability: under `UNSURE` on average (a guess, not
calibrated) the transcript carries a warning.

Alignment matches the script's words to the heard ones in order (vlogkit/align.py). Hyphenated and dashed
words are compared part by part, unless the other side writes them as one word. A script word that was not
matched to a heard word gets a time guessed from its neighbors and is marked heard=False; it may have been said
and spelled differently (a number in digits, heard as words). The sound is taken not to be the script, and no
times are given, when fewer than `MIN_MATCH` of the script's words are matched, or when the matches are spread
thin: under `MIN_DENSITY` of what was heard from the first match to the last. Both limits are guesses.
"""
from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from shorts import models
from shorts.media import Media
from shorts.speech import vad
from vlogkit import align as script_align
from vlogkit import playbook

SIZES = ("tiny.en", "base.en")
UNSURE = 0.5
MIN_MATCH = 0.6
MIN_DENSITY = 0.5
SHORT_S = 0.5            # this much less sound than the file says it has is a warning
_DASHES = re.compile(r"[-\u2010-\u2015/]+")
_BRACKETED = re.compile(r"\[[^\]]*\]|[\[\]]")          # a cue, or a bracket left without its pair


@dataclass(frozen=True)
class Word:
    text: str
    start: float
    end: float
    probability: float | None = None      # the model's own, 0 to 1; None for an aligned script word
    heard: bool = True                    # False: the time is guessed


@dataclass(frozen=True)
class Transcript:
    words: tuple
    duration: float                       # seconds of sound that were read
    model: str
    warnings: tuple = ()


@dataclass(frozen=True)
class Alignment:
    words: tuple                          # the script's words; empty when the sound does not match the script
    matched: float                        # the share of the script's words matched to heard ones, 0 to 1
    warnings: tuple = ()
    mismatch: str = ""                    # why there are no words


def _sound(media: Media):
    """(mono 16 kHz samples, warnings). ffmpeg goes on past damage and still exits 0, so what it says is kept."""
    import numpy as np

    out = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", str(media.path), "-map", "0:a:0",
                          "-af", "aresample=async=1:first_pts=0", "-ac", "1", "-ar", str(vad.RATE), "-f", "f32le",
                          "-"], capture_output=True)
    if out.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {out.stderr.decode(errors='replace').strip()[-400:]}")
    sound = np.frombuffer(out.stdout[:len(out.stdout) // 4 * 4], "<f4")
    if not len(sound):
        raise ValueError(f"no sound could be read from {media.path.name}")
    warnings = []
    if out.stderr.strip():
        warnings.append("the file has decoding errors, so words may be missing: "
                        + out.stderr.decode(errors="replace").strip().splitlines()[-1][-200:])
    stream = next(s for s in media.probe["streams"] if s.get("codec_type") == "audio")
    try:                                               # where the header says the sound ends
        late = float(stream.get("start_time", 0)) - float(media.probe["format"].get("start_time", 0))
        stated = max(late, 0.0) + float(stream["duration"])
    except (KeyError, ValueError):                     # not stated: nothing to compare with
        stated = 0.0
    seconds = len(sound) / vad.RATE
    if stated - seconds > SHORT_S:
        warnings.append(f"only {seconds:.1f}s of the {stated:.1f}s the file states could be read")
    return sound, warnings


def _words(sound, size: str) -> list:
    try:
        from faster_whisper import WhisperModel
    except ImportError as error:
        raise models.ModelUnavailable(f"speech to text needs faster-whisper "
                                      f"(pip install -r requirements-shorts.txt): {error}") from error
    folder = models.fetch_folder(f"whisper-{size}")
    seconds = len(sound) / vad.RATE
    words = []
    try:
        model = WhisperModel(str(folder), device="cpu", compute_type="int8", local_files_only=True)
        segments, _ = model.transcribe(sound, language="en", word_timestamps=True, vad_filter=True,
                                       condition_on_previous_text=False)
        for segment in segments:                       # lazy: the model runs while this is read
            for word in segment.words or ():
                if not word.word.strip():
                    continue
                start = min(max(float(word.start), 0.0), seconds)
                end = min(max(float(word.end), start), seconds)
                words.append(Word(word.word.strip(), round(start, 3), round(end, 3),
                                  round(float(word.probability), 3)))
    except Exception as error:      # ctranslate2 and onnxruntime raise their own types
        raise models.ModelUnavailable(f"faster-whisper cannot run the {size} model: {error}") from error
    return words


def transcribe(path: str | Path, *, model: str = "tiny.en") -> Transcript:
    """The words said in a file, with their times.

    Raises models.ModelUnavailable (no package or model), FileNotFoundError, ValueError (not a media file, or no
    sound in it) or RuntimeError (ffmpeg failed).
    """
    if model not in SIZES:
        raise ValueError(f"no speech model called {model!r}; there are: {', '.join(SIZES)}")
    media = Media(path)
    if media.audio is None:
        raise ValueError(f"{media.path.name} has no sound")
    sound, warnings = _sound(media)
    silent = float(abs(sound).max()) < vad.SILENT_PEAK
    words = [] if silent else _words(sound, model)
    if words:
        sure = sum(word.probability for word in words) / len(words)
        if sure < UNSURE:
            warnings.append(f"the model was unsure of these words (mean probability {sure:.2f}, under {UNSURE:g}): "
                            "music, noise, poor sound or a language other than English; check every word")
    return Transcript(tuple(words), round(len(sound) / vad.RATE, 3), model, tuple(warnings))


def _parts(text: str, whole: set) -> list:
    """The pieces of a hyphenated word, or the word itself when the other side writes it as one (in `whole`)."""
    if script_align.norm(text) in whole:
        return [text]
    return [part for part in _DASHES.split(text) if script_align.norm(part)]


def _heard(words: tuple) -> list:
    """The heard words, a piece that starts with a hyphen ("well", "-known") put back on the one before it, with
    the times of each piece kept."""
    joined = []
    for w in words:
        if joined and len(w.text) > 1 and _DASHES.match(w.text) and w.text[1].isalnum():
            joined[-1]["word"] += w.text
            joined[-1]["times"].append((w.start, w.end))
        elif script_align.norm(w.text):
            joined.append({"word": w.text, "times": [(w.start, w.end)]})
    return joined


def align(transcript: Transcript, script: str) -> Alignment:
    """The words of a known script, timed by what was heard. Cues in [brackets] are not words."""
    lines = [{"id": number, "text": _BRACKETED.sub(" ", text)} for number, text in enumerate(script.splitlines(), 1)]
    plan = {"lines": lines}
    wanted = script_align.script_words(plan)
    if not wanted:
        raise ValueError("the script has no words that can be matched (letters a to z, or digits)")
    warnings = []
    lost = [token for line in lines for token in playbook.spoken_text(line["text"]).split()
            if not script_align.norm(token) and any(c.isalnum() for c in token)]
    if lost:
        warnings.append(f"left out of the script, only English can be matched: {' '.join(lost[:8])}")
    joined = _heard(transcript.words)
    written = {script_align.norm(word["word"]) for word in wanted}
    said = {script_align.norm(word["word"]) for word in joined}
    heard = []
    for word in joined:
        parts, times = _parts(word["word"], written), word["times"]
        if len(parts) != len(times):          # not one heard time for each part: share the whole time evenly
            start = times[0][0]
            step = (times[-1][1] - start) / len(parts)
            times = [(start + k * step, start + (k + 1) * step) for k in range(len(parts))]
        heard += [{"word": part, "start": start, "end": end} for part, (start, end) in zip(parts, times)]
    pieces = {"lines": [{"id": number, "text": " ".join(_parts(word["word"], said))}
                        for number, word in enumerate(wanted)]}
    timed, _ = script_align.align(pieces, heard)
    grouped = [[] for _ in wanted]
    for piece in timed:
        grouped[piece["line_id"]].append(piece)
    found = [all(piece.get("heard") for piece in group) for group in grouped]      # none at all: no key
    hits = sum(found)
    matched = round(hits / len(wanted), 3)
    if matched < MIN_MATCH:
        return Alignment((), matched, tuple(warnings),
                         f"only {matched:.0%} of the script's words were matched to heard words, under {MIN_MATCH:.0%}")
    starts = {piece["start"] for piece in timed if piece["heard"]}
    places = [place for place, word in enumerate(heard) if word["start"] in starts]
    used = sum(piece["heard"] for piece in timed)
    density = used / (places[-1] - places[0] + 1)
    if density < MIN_DENSITY:
        return Alignment((), matched, tuple(warnings),
                         f"the matching words are scattered through other speech: they are {density:.0%} of what "
                         f"was heard from the first to the last of them, under {MIN_DENSITY:.0%}")
    words = []
    for word, group, was_heard in zip(wanted, grouped, found):
        start = min(max(group[0]["start"], 0.0), transcript.duration)
        end = min(max(group[-1]["end"], start), transcript.duration)
        words.append(Word(word["word"], round(start, 3), round(end, 3), heard=was_heard))
    if hits < len(words):
        warnings.append(f"{len(words) - hits} of {len(words)} script words were not matched to a heard word: "
                        "their times are guesses")
    if len(heard) > used:
        warnings.append(f"{len(heard) - used} heard word(s) are not matched to the script")
    return Alignment(tuple(words), matched, tuple(warnings))

"""Burned-in captions for a video that has speech and none: the heard words, a few to a line, lit one by one.

    text.captions   transcribes the sound (shorts/speech/stt.py, English only), groups the words into short lines and
                    draws them with the renderer's caption styles inside the platform's strict safe zone, clear of
                    other writing on screen. AAC sound is copied as it is, and the input file is not changed

Nothing is burned in, and `apply` returns False, when: the video has no picture or no sound, or is HDR; the plan has
captions of its own, or only music and effects tracks; fewer than 3 words are heard; the frames already show
MAX_SHOWN or more of the heard words (captioned, at least in part: more would double them); or the file says it was
captioned here before.

It raises, so `shorts.py fix` lists it as not used with the reason, when: a speech or text model or package is
missing (models.ModelUnavailable: without reading the frames it cannot tell whether there are captions already); the
transcript carries a warning (unsure words, decoding errors, sound cut short) or the meta names another language;
no place is free of other writing; or the picture cannot be decoded cleanly.

The words are the model's own and nobody has proofread them: a name or a number can come out wrong.

All numbers are guesses to tune on real results, overridable in platforms.json:

    text.captions   style "karaoke" (or "word_pop", "default", "box"), position "lower", model "tiny.en",
                    max_words 4, max_chars 24, max_gap_s 0.6 (a longer silence starts a new line), max_s 3.0

A line stays up for text.on_screen_time's min_s, and long enough to be read at text.reading_speed's max_cps, as far
as the next line and the end of the video leave room.
"""
from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

from shorts.checks import captions as checks
from shorts.fixes import fix
from shorts.render import _COLOR, draw
from shorts.speech import stt
from shorts.timeline import POSITIONS, Text

CAPTIONED = "shorts-captions"      # in the comment tag of a video that was captioned here
STYLES = ("karaoke", "word_pop", "default", "box")
PLACES = ("lower", "center", "upper", "bottom", "top")          # where else to go when other writing is in the way
MAX_SHOWN = 0.3                    # this share of the heard words already on screen means it has captions
MAX_WORDS, MAX_CHARS, MAX_GAP_S, MAX_S = 4, 24, 0.6, 3.0
NEAR_S = 0.5                       # how long before and after a line other writing still counts as in its way
HDR = ("smpte2084", "arib-std-b67")


# --------------------------------------------------------------------------- the lines

def group(words, *, max_words: int = MAX_WORDS, max_chars: int = MAX_CHARS, max_gap_s: float = MAX_GAP_S,
          max_s: float = MAX_S) -> list[list[tuple]]:
    """(text, start, end) words cut into short lines: at a pause, after a sentence, and by length and time. A piece
    that starts with a hyphen ("well", "-known") belongs to the word before it."""
    joined: list = []
    for word, start, end in words:
        if joined and len(word) > 1 and word[0] == "-" and word[1].isalnum():
            joined[-1] = (joined[-1][0] + word, joined[-1][1], end)
        else:
            joined.append((word, start, end))
    lines: list = []
    for word, start, end in joined:
        line = lines[-1] if lines else None
        if (line is None or len(line) >= max_words or start - line[-1][2] > max_gap_s or end - line[0][1] > max_s
                or line[-1][0].endswith((".", "!", "?"))
                or len(" ".join([*(w for w, _, _ in line), word])) > max_chars):
            lines.append([(word, start, end)])
        else:
            line.append((word, start, end))
    return lines


def timed(lines: list, *, total: float, min_s: float, max_cps: float) -> list[tuple]:
    """(start, end, line) of each line: long enough to be read where there is room, never over the next one."""
    found = []
    for i, line in enumerate(lines):
        start = line[0][1]
        room = min(total, lines[i + 1][0][1] if i + 1 < len(lines) else total)
        least = max(min_s, len(" ".join(word for word, _, _ in line)) / max_cps)
        end = min(max(line[-1][2], start + least), room)
        if end > start:
            found.append((start, end, line))
        elif found:                                    # no time of its own: shown with the line before
            begun, _, before = found[-1]
            found[-1] = (begun, min(total, max(before[-1][2], line[-1][2])), before + line)
    return found


# --------------------------------------------------------------------------- what is there already

def _heard(media) -> list[tuple]:
    """[(word, start, end, probability)] said in the video, only when the transcript can be trusted."""
    heard = stt.transcribe(media.path, model=media.spec.get("text.captions", "model", stt.SIZES[0]))
    if heard.warnings:
        raise ValueError("the words cannot be trusted, so none are burned in: " + "; ".join(heard.warnings))
    return [(w.text, w.start, w.end, w.probability) for w in heard.words if any(c.isalnum() for c in w.text)]


def _captioned(media, heard: list) -> bool:
    """Whether the frames already show what is said. A planned text that is not a caption (a hook, a title) does not
    count. Raises models.ModelUnavailable when the frames cannot be read."""
    planned = checks._planned(media)
    shown = [seen for seen in checks._on_screen(media)
             if not any(checks._holds(text.text, seen.text) and seen.start < text.end + checks.PLAN_SLACK
                        and text.start - checks.PLAN_SLACK < seen.end for text in planned)]
    return 1 - len(checks._missed(heard, shown)) / len(heard) >= MAX_SHOWN


def _writing(media) -> list[tuple]:
    """(time, box) of the writing read in two samples in a row: what a caption must not cover."""
    _, tracks = checks._read(media)
    return [(hit.time, hit.box) for track in tracks if len(track) >= 2 for hit in track if checks._readable(hit)]


# --------------------------------------------------------------------------- drawing

def _box(drawn, width: int, height: int) -> tuple:
    """(left, top, right, bottom) of a text's ink as fractions of the frame."""
    import numpy as np

    canvas = np.zeros((height, width, 3), np.uint8)
    drawn.draw(canvas, drawn.last - 1)
    rows, columns = np.nonzero(canvas.any(axis=2))
    if not len(rows):
        raise ValueError("a caption line draws nothing")
    return columns.min() / width, rows.min() / height, (columns.max() + 1) / width, (rows.max() + 1) / height


def _placed(media, lines: list, writing: list, width: int, height: int, fps: float) -> list:
    """The lines ready to draw, each at the first place that is free while it is up."""
    style = media.spec.get("text.captions", "style", "karaoke")
    if style not in STYLES:
        raise ValueError(f"no caption style called {style!r}; there are: {', '.join(STYLES)}")
    wanted = media.spec.get("text.captions", "position", "lower")
    if wanted not in POSITIONS:
        raise ValueError(f"no caption position called {wanted!r}; there are: {', '.join(POSITIONS)}")
    zone = media.spec.get("safe_zone", "strict", [120, 270, 940, 1248])

    placed = []
    for start, end, line in lines:
        near = [box for time, box in writing if start - NEAR_S <= time <= end + NEAR_S]
        for position in dict.fromkeys((wanted, *PLACES)):
            text = Text(" ".join(word for word, _, _ in line), start, end - start, position=position, style=style,
                        words=[list(word) for word in line])
            drawn = draw._Text(text, fps, width, height, zone)
            if near:
                left, top, right, bottom = _box(drawn, width, height)
                if any(left < box[2] and box[0] < right and top < box[3] and box[1] < bottom for box in near):
                    continue
            placed.append(drawn)
            break
        else:
            raise ValueError(f"other writing leaves no free place for the caption at {start:.1f}s")
    return placed


def _burn(media, out: Path, texts: list, width: int, height: int, fps: float, comment: str) -> None:
    """Write the video with `texts` drawn on it. Raises RuntimeError, and leaves no file, when ffmpeg reports
    anything: a damaged picture is never handed on as a whole one."""
    import numpy as np

    matrix = "bt601" if media._stream("video").get("color_space") in ("smpte170m", "bt470bg") else "bt709"
    sound = ["-c:a", "copy"] if media.audio.codec == "aac" else ["-c:a", "aac", "-ar", "48000", "-b:a", "192k"]
    with tempfile.TemporaryFile() as read_errors, tempfile.TemporaryFile() as write_errors:
        decoder = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-nostdin", "-i", str(media.path), "-map", "0:v:0", "-vf",
             f"fps={fps:.6f}:start_time=0,scale={width}:{height}:flags=bicubic:in_color_matrix={matrix},format=bgr24",
             "-f", "rawvideo", "-"], stdout=subprocess.PIPE, stderr=read_errors)
        encoder = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
             "-r", f"{fps:.6f}", "-i", "pipe:0", "-i", str(media.path), "-map", "0:v:0", "-map", "1:a:0",
             "-map_metadata", "1", "-vf", _COLOR, "-c:v", "libx264", "-preset", "medium", "-crf", "18",
             "-maxrate", "16M", "-bufsize", "32M", "-colorspace", "bt709", "-color_primaries", "bt709",
             "-color_trc", "bt709", "-color_range", "tv", *sound, "-metadata", f"comment={comment}",
             "-movflags", "+faststart", "-f", "mp4", str(out)], stdin=subprocess.PIPE, stderr=write_errors)

        def said(errors) -> str:
            errors.seek(0)
            return errors.read().decode(errors="replace").strip()[-400:]

        done = False
        try:
            number, size = 0, width * height * 3
            try:
                while len(data := decoder.stdout.read(size)) == size:
                    canvas = np.frombuffer(data, np.uint8).reshape(height, width, 3).copy()
                    for text in texts:
                        if text.first <= number < text.last:
                            text.draw(canvas, number)
                    encoder.stdin.write(canvas.data)
                    number += 1
                encoder.stdin.close()
            except BrokenPipeError:
                encoder.wait()
                raise RuntimeError(f"ffmpeg failed: {said(write_errors)}") from None
            if decoder.wait() != 0 or said(read_errors) or not number:
                raise RuntimeError(f"the picture cannot be read cleanly: {said(read_errors)}")
            if encoder.wait() != 0:
                raise RuntimeError(f"ffmpeg failed: {said(write_errors)}")
            done = True
        finally:
            for process in (decoder, encoder):
                if process.poll() is None:
                    process.kill()
                    process.wait()
            decoder.stdout.close()
            if not encoder.stdin.closed:
                try:
                    encoder.stdin.close()
                except BrokenPipeError:
                    pass
            if not done:
                Path(out).unlink(missing_ok=True)


# --------------------------------------------------------------------------- the fix

@fix("text.captions", summary="Burn in word-by-word captions from the speech", order=62,
     addresses=("text.caption_coverage",))
def burn(media, out):
    if media.video is None or media.audio is None or media.video.color_transfer in HDR:
        return False
    tags = {key.lower(): value for key, value in media.probe.get("format", {}).get("tags", {}).items()}
    comment = str(tags.get("comment") or "")
    tracks = checks._records(checks._plan(media), "tracks")
    if (CAPTIONED in comment or checks.has_planned_captions(media)
            or (tracks and all(track.get("role") in ("music", "sfx") for track in tracks))):
        return False
    other = checks._other_language(media)
    if other:
        raise ValueError(other)
    heard = _heard(media)
    if len(heard) < checks.MIN_HEARD or _captioned(media, heard):
        return False

    width, height = media.video.width // 2 * 2, media.video.height // 2 * 2
    fps = media.video.fps or 30.0
    spec = media.spec
    lines = group([item[:3] for item in heard],
                  **{key: spec.get("text.captions", key, fallback) for key, fallback in
                     (("max_words", MAX_WORDS), ("max_chars", MAX_CHARS), ("max_gap_s", MAX_GAP_S), ("max_s", MAX_S))})
    lines = timed(lines, total=media.duration or heard[-1][2],
                  min_s=spec.get("text.on_screen_time", "min_s", checks.MIN_S),
                  max_cps=spec.get("text.reading_speed", "max_cps", checks.MAX_CPS))
    texts = _placed(media, lines, _writing(media), width, height, fps)
    _burn(media, out, texts, width, height, fps, f"{comment} {CAPTIONED}".strip())
    return True

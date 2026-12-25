"""Do the first three seconds stop the thumb? A strong first frame, something that moves or cuts early, sound
from the start, and a line of text that is up at once and quick to read (docs/research/platforms.md section 7).
hook.speech_start, in speech.py, is the matching check for the first spoken word.

All four only warn: every threshold is a guess to tune on real results (research confidence "heuristic", the 3 s for
the hook line from ads guidance), overridable in platforms.json.

    hook.first_frame    min_contrast 60 (of 255, between the darkest and the brightest 2% of the first frame)
                        min_detail 50 (variance of the Laplacian with the frame 270 px wide: low for blurred,
                        flat or softly graded pictures)
    hook.early_change   max_s 1.5; a change is at least min_area 0.02 (share of the pixels) differing from the
                        first frame by more than min_step 20 (of 255, in any color), so compression noise is not
                        one. Sampled ten times a second.
    hook.early_sound    max_start_s 0.5; floor_db -50 (dBFS over 10 ms: anything quieter is silence). A video with
                        no sound track has no sound, so it warns too.
    hook.text           max_start_s 0.5 (the first text); read_by_s 3.0; chars_per_s 20 (a subtitle convention)
                        min_height 0.015 and min_score 0.5, only for text read from the picture: smaller text
                        (share of the frame height) or a less sure reading does not count

hook.text reads the plan the video was drawn from (the "timeline" in its meta). The hook line is what starts by
max_start_s (or with the first text, when that is later): its "hook" texts, or all of them when none has that role.
It must be read by read_by_s and stay up long enough to be read.

Without a plan, or with a plan that puts no text on screen, the picture is read every half second with the OCR models
of shorts/vision/text.py. That cannot tell a hook line from a sign in the footage, counts all the text of the first
sample that has some, takes the time of that sample for its start, and does not judge how long it stays. When a
model is missing the check is skipped, never passed; a plan without text still warns, as that much is known.
"""
from __future__ import annotations

from shorts import models
from shorts.checks import check, failed, passed, skipped, warned
from shorts.media import SAMPLE_RATE
from shorts.vision import text

RATE = 10.0              # frames a second looked at in the opening
WIDTH = 270
MIN_CONTRAST = 60.0
MIN_DETAIL = 50.0
CHANGE_BY_S = 1.5
MIN_AREA = 0.02
MIN_STEP = 20
SOUND_BY_S = 0.5
FLOOR_DB = -50.0
TEXT_BY_S = 0.5
READ_BY_S = 3.0
CHARS_PER_S = 20.0
MIN_HEIGHT = 0.015
MIN_SCORE = 0.5
_SLACK = 1e-3


def _opening(media, seconds: float, *, rate: float = RATE, width: int = WIDTH):
    """(times, BGR frames) at 0, 1/rate, ... up to `seconds`: each frame is the one on screen at its time, so the
    first is the file's own first frame."""
    def make():
        import numpy as np

        info = media.video
        height = max(2, round(info.height * width / info.width / 2) * 2)
        filters = f"setpts=PTS-STARTPTS,fps={rate}:round=up,scale={width}:{height}:flags=area"
        raw = media._decode(["-i", str(media.path), "-map", "0:v:0", "-vf", filters, "-t", str(seconds + 0.5 / rate),
                             "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"])
        count = len(raw) // (width * height * 3)
        data = np.frombuffer(raw[: count * width * height * 3], np.uint8).reshape(count, height, width, 3)
        return np.arange(count) / rate, data
    return media.cached(("opening", seconds, rate, width), make)


def _not_decoded():
    return failed("no picture frames could be decoded, so the opening was not checked", expected="at least one frame")


@check("hook.first_frame", category="hook", summary="A first frame with contrast and detail")
def first_frame(media):
    import cv2
    import numpy as np

    contrast_floor = media.spec.get("hook.first_frame", "min_contrast", MIN_CONTRAST)
    detail_floor = media.spec.get("hook.first_frame", "min_detail", MIN_DETAIL)
    _, frames = _opening(media, CHANGE_BY_S)
    if not len(frames):
        return _not_decoded()
    gray = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)
    low, high = np.percentile(gray, (2, 98))
    contrast = round(float(high - low))
    detail = round(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
    measured = {"contrast": contrast, "detail": detail}
    expected = f"contrast >= {contrast_floor:g} and detail >= {detail_floor:g}"
    weak = [f"{name} {value}" for name, value, floor in
            (("little contrast", contrast, contrast_floor), ("little detail", detail, detail_floor)) if value < floor]
    if weak:
        return warned(f"the first frame is weak: {', '.join(weak)}", measured=measured, expected=expected)
    return passed(measured=measured, expected=expected)


@check("hook.early_change", category="hook", summary="Motion or a cut early on")
def early_change(media):
    import numpy as np

    latest = media.spec.get("hook.early_change", "max_s", CHANGE_BY_S)
    area = media.spec.get("hook.early_change", "min_area", MIN_AREA)
    step = media.spec.get("hook.early_change", "min_step", MIN_STEP)
    times, frames = _opening(media, latest)
    if not len(frames):
        return _not_decoded()
    expected = f"<= {latest:g} s"
    first = frames[0].astype(np.int16)
    for time, frame in zip(times[1:], frames[1:]):
        if np.mean(np.abs(frame - first).max(axis=2) > step) >= area:
            return passed(measured=round(float(time), 2), expected=expected)
    return warned(f"nothing moves or changes in the first {latest:g} s", expected=expected)


def _sound_delay(media) -> float:
    """How much later than the picture the sound track starts. The decoded samples do not carry this."""
    starts = {}
    for stream in media.probe.get("streams", []):
        if not stream.get("disposition", {}).get("attached_pic"):
            starts.setdefault(stream.get("codec_type"), float(stream.get("start_time") or 0.0))
    return starts.get("audio", 0.0) - starts.get("video", 0.0)


@check("hook.early_sound", category="hook", summary="Sound from the start")
def early_sound(media):
    import numpy as np

    latest = media.spec.get("hook.early_sound", "max_start_s", SOUND_BY_S)
    floor = media.spec.get("hook.early_sound", "floor_db", FLOOR_DB)
    expected = f"<= {latest:g} s"
    if media.audio is None:
        return warned("the video has no sound track", expected=expected)
    sound = media.samples()
    block = SAMPLE_RATE // 100
    power = np.zeros(-(-len(sound) // block) * block, np.float32)
    power[:len(sound)] = np.square(sound).mean(axis=1)
    loud = np.flatnonzero(power.reshape(-1, block).mean(axis=1) > 10 ** (floor / 10))
    if not loud.size:
        return warned(f"nothing in the sound track is louder than {floor:g} dBFS", expected=expected)
    start = round(max(0.0, float(loud[0]) * block / SAMPLE_RATE + _sound_delay(media)), 2)
    if start > latest:
        return warned(f"the sound starts at {start:.2f}s", measured=start, expected=expected)
    return passed(measured=start, expected=expected)


def _words(value) -> str:
    return " ".join(str(value).split())


def _planned(meta: dict):
    """(start, end, words, role) of each text of the video's plan, in order; None when there is no plan."""
    plan = meta.get("timeline")
    if plan is None:
        return None
    if not isinstance(plan, dict) or not isinstance(plan.get("texts", []), list):
        raise ValueError("the meta's timeline is not a plan")
    found = [(float(t["start"]), float(t["start"]) + float(t["duration"]), _words(t["text"]), t.get("role"))
             for t in plan.get("texts", [])]
    return sorted((item for item in found if item[2]), key=lambda item: item[0])


def _limits(media) -> tuple:
    latest = media.spec.get("hook.text", "max_start_s", TEXT_BY_S)
    read_by = media.spec.get("hook.text", "read_by_s", READ_BY_S)
    speed = media.spec.get("hook.text", "chars_per_s", CHARS_PER_S)
    return latest, read_by, speed


def _verdict(media, start: float, line: str, end: float | None = None):
    """The result for a hook line that shows from `start` (until `end`, when that is known)."""
    latest, read_by, speed = _limits(media)
    need = len(line) / speed
    problems = []
    if start > latest + _SLACK:
        problems.append(f"the first text comes at {start:.1f}s")
    if start + need > read_by + _SLACK:
        problems.append(f"{len(line)} characters take {need:.1f}s to read: not read by {read_by:g}s")
    elif end is not None and end - start + _SLACK < need:
        problems.append(f"the text is gone after {end - start:.1f}s and takes {need:.1f}s to read")
    measured = {"start": round(start, 2), "chars": len(line)}
    expected = f"text by {latest:g} s, read by {read_by:g} s at {speed:g} characters/s"
    if problems:
        return warned(f"{'; '.join(problems)}: {line[:40]!r}", measured=measured, expected=expected)
    return passed(measured=measured, expected=expected)


def _from_plan(media, texts: list):
    until = max(_limits(media)[0], texts[0][0]) + _SLACK
    opening = [item for item in texts if item[0] <= until]
    hook = [item for item in opening if item[3] == "hook"] or opening
    return _verdict(media, hook[0][0], " ".join(item[2] for item in hook), max(item[1] for item in hook))


class _Opening:
    """The first seconds of a video, in the shape shorts.vision.text.find takes a video."""

    def __init__(self, media, seconds: float):
        self.media, self.seconds, self.video = media, seconds, media.video

    def cached(self, key, make):
        return self.media.cached(("opening", self.seconds, key), make)

    def frames(self, fps: float, width: int):
        return _opening(self.media, self.seconds, rate=fps, width=width)


def _from_picture(media):
    latest, read_by, speed = _limits(media)
    least = media.spec.get("hook.text", "min_height", MIN_HEIGHT)
    sure = media.spec.get("hook.text", "min_score", MIN_SCORE)
    try:
        samples = text.find(_Opening(media, read_by))
    except models.ModelUnavailable as error:
        message = str(error)
        media.cached("text", lambda: message)       # how text.find remembers it: the other text checks do not retry
        raise
    if not samples:
        return _not_decoded()
    reader, unread = None, []
    for sample in samples:
        boxes = [box for box in sample.boxes if box.height >= least]
        if not boxes:
            continue
        reader = reader or text.Reader()
        lines = [reader.read(sample.image, box) for box in boxes]
        words = [_words(line.text) for line in lines
                 if line.score >= sure and sum(character.isalnum() for character in line.text) >= 2]
        if words:
            # Something unreadable that was there in time may have been the hook: then the start is not known.
            if sample.time > latest + _SLACK and any(time <= latest + _SLACK for time in unread):
                break
            return _verdict(media, sample.time, " ".join(words))
        unread.append(sample.time)
    if any(time <= latest + _SLACK for time in unread):
        return skipped("something like text is on screen at the start, but it cannot be read")
    if unread:
        return skipped(f"no text was read by {latest:g} s; something like text shows later, but it cannot be read")
    return warned(f"no legible text in the first {read_by:g} s", expected=f"text by {latest:g} s")


@check("hook.text", category="hook", summary="Hook text at once, short enough to read")
def hook_text(media):
    texts = _planned(media.meta)
    if texts:
        return _from_plan(media, texts)
    try:
        return _from_picture(media)
    except models.ModelUnavailable as error:
        if texts is None:
            return skipped(str(error))
        return warned(f"the video's plan puts no text on screen (the picture was not read: {error})",
                      expected=f"text by {_limits(media)[0]:g} s")

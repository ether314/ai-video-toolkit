"""Can the captions be read, and do they say what is spoken? Letter height, contrast, reading speed, time on
screen, spoken words captioned, and garbled writing (docs/research/platforms.md, "text" rows).

Where the words come from. When the video's meta has a timeline with texts, those are the captions: what they say
and when is taken from the plan, and only reading speed and time on screen need no model. Otherwise, and for
everything that is measured in the picture, the text is found and read by shorts/vision/text.py (skipped, never
passed, when a model is missing). With a plan, size and contrast judge only the writing in the frames that reads
as one of its texts, so a sign in the footage is not judged; when one of those texts is up for a sample or more
and was measured in none, they warn instead of passing. Without one, the checks cannot tell a caption from
writing in the footage, so size, contrast, reading speed and time on screen only warn, and only judge writing
with at least two letters (a clock or a counter is not a caption); size and contrast also need it in two samples
in a row, in a box at least 1.5% of the frame high.

How things are measured, all of it estimates:
- Letter height (px on a 1080 wide frame): the height of the separate shapes of ink in a text's box, the tall ones
  (capitals and ascenders) counting; writing made of small letters only is scaled up to the capitals it implies.
  Joined letters count as one shape, and where the picture behind is as light as light letters, their outline is
  what is measured, up to about 30% larger than they are, so small text on a light background can pass.
- Contrast (the WCAG ratio): the ink against the ring of pixels just around it, which is the outline or the box
  where there is one.
- Time on screen without a plan: frames are compared 8 times a second against the letters as they were read. Text
  is only found when one of the two samples a second shows it, and a fade or a flash over the text shortens what is
  measured.

Coverage compares the words heard in the sound, transcribed by faster-whisper tiny.en (English only, word
timestamps), with the captions on screen at that moment. Only a model already on this computer is used: nothing is
downloaded from here. To fetch it once:
    python3 -c "from faster_whisper import WhisperModel; WhisperModel('tiny.en')"
Without it, a video with a "voice" track is held against the script in its meta (script, narration or say); that
can warn or fail, but never pass, since the sound itself was not read. A plan with only music and effects tracks is
skipped: words heard there are a song's. A video whose meta names another language ("language" or "lang") is not
transcribed, and one whose captions or script are mostly not in Latin letters is skipped. Coverage only fails
against a plan's texts, and only on words heard with some confidence: captions read in the frames are sampled twice
a second, so short ones are missed, and it only warns. A plan whose texts hold no caption (a hook, a title) does
not say what else is on screen, so the frames are read too: captions burned in after the plan was drawn
(shorts/fixes/captions.py) count. They can only lift the verdict, to a pass or a warning, when with them the share
reaches fail_below_share.

Garbled writing fails for broken encoding (a replacement character, "Ã©") in the plan's texts. In the frames, text
that the reader cannot make out, or words no language would spell, only warn: the reader knows Latin, Chinese and
Japanese, so other writing looks unreadable to it, and writing in the footage itself is judged like a caption.

All thresholds are guesses to tune on real results, overridable in platforms.json. 40 px, 4.5:1, 20 characters a
second and 95% come from docs/research/platforms.md, which calls them heuristics.

    text.size               min_px 40 (smaller warns), fail_below_px 28
    text.contrast           min_ratio 4.5 (less warns), fail_below_ratio 3.0
    text.reading_speed      max_cps 20 (faster warns), fail_cps 30
    text.on_screen_time     min_s 0.7 (a shorter text of several words warns), flash_s 0.2 (shorter fails)
    text.caption_coverage   min_share 0.95 (less warns), fail_below_share 0.7
    text.garbled            min_score 0.6 (the reader's confidence), min_height 0.02 (of the frame height)
"""
from __future__ import annotations

import difflib
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from functools import wraps

from shorts import models
from shorts.checks import check, failed, passed, skipped, warned
from shorts.vision import text

MIN_PX, FAIL_PX = 40, 28
MIN_RATIO, FAIL_RATIO = 4.5, 3.0
MAX_CPS, FAIL_CPS = 20, 30
MIN_S, FLASH_S = 0.7, 0.2
MIN_SHARE, FAIL_SHARE = 0.95, 0.7
UNSURE, GARBLE_HEIGHT = 0.6, 0.02

READABLE = 0.5              # the reader's confidence below which what it read is not taken as the words
LEAST_HEIGHT = 0.008        # of the frame height: smaller boxes are specks, not writing
UNPLANNED_HEIGHT = 0.015    # the same without a plan, where smaller writing is taken to be part of the footage
TIME_FPS, TIME_WIDTH = 8.0, 270
CLEAN_EDGE = 0.05           # the most of a box's edge that letters cover
EXTREME = 0.15              # how near the lightest or darkest pixel still counts as it, of the range between them
X_HEIGHT = 0.75             # of the capital height, in most fonts
SAME_GRAY = 48              # how far a pixel of a letter may move and still be the letter
PLAN_SLACK = 0.25           # seconds a sample may fall outside a planned text's time and still show it
WORD_SLACK = 0.5            # seconds a caption may lead or lag the word it shows
STT_MODEL = "tiny.en"
STT_FETCH = f"python3 -c \"from faster_whisper import WhisperModel; WhisperModel('{STT_MODEL}')\""
UNSURE_HEARD = 0.5          # mean word probability below which what was heard does not fail a video
MIN_HEARD = 3               # fewer words than this are as likely noise as speech


# --------------------------------------------------------------------------- words

def _key(value: str) -> str:
    return "".join(c for c in value.casefold() if c.isalnum())


def _tidy(value: str) -> str:
    """The words as drawn: single spaces, and no emoji (the renderer leaves them out)."""
    kept = "".join(c for c in value if not "\ufe00" <= c <= "\ufe0f"
                   and not (c >= "\u2600" and c != "\ufffd" and unicodedata.category(c) == "So"))
    return " ".join(kept.split())


def _holds(whole: str, part: str) -> bool:
    """Whether `part` (a line as the reader saw it) is writing out of `whole` (a text as planned)."""
    wanted, have = _key(part), _key(whole)
    if not wanted or not have:
        return False
    if len(wanted) < 4:
        # two letters are inside many words: a short line has to be whole words of the text (run together when the
        # reader lost a space), except in writing that puts no spaces between words
        words = [_key(word) for word in whole.split()]
        if any("".join(words[i:j]) == wanted for i in range(len(words)) for j in range(i + 1, len(words) + 1)):
            return True
        return wanted in have and all(unicodedata.east_asian_width(c) in ("W", "F") for c in wanted)
    if wanted in have:
        return True
    matcher = difflib.SequenceMatcher(None, wanted, have, autojunk=False)
    return sum(block.size for block in matcher.get_matching_blocks() if block.size >= 2) >= 0.75 * len(wanted)


@dataclass(frozen=True)
class Shown:
    """A text on screen for a stretch of time."""
    text: str
    start: float
    end: float


def _plan(media) -> dict:
    plan = media.meta.get("timeline")
    if plan is None:
        return {}
    if not isinstance(plan, dict):
        raise ValueError("meta timeline must be an object")
    return plan


def _records(plan: dict, key: str) -> list:
    value = plan.get(key) or []
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise ValueError(f"meta timeline {key} must be a list of records")
    return value


def _planned(media) -> list[Shown]:
    """The plan's texts as they are drawn, in the order they appear."""
    found = []
    for item in _records(_plan(media), "texts"):
        words = item.get("words")
        said = " ".join(str(word[0]) for word in words) if words else str(item.get("text") or "")
        start, length = float(item.get("start") or 0), float(item.get("duration") or 0)
        if _tidy(said) and length > 0:
            found.append(Shown(_tidy(said), start, start + length))
    return sorted(found, key=lambda shown: shown.start)


def has_planned_captions(media) -> bool:
    """Whether a text of the plan is a caption (the role a Text has when it names none)."""
    return any(item.get("role", "caption") == "caption" for item in _records(_plan(media), "texts"))


# --------------------------------------------------------------------------- what the frames show

@dataclass(frozen=True)
class Hit:
    """One line of text read in one sample."""
    index: int              # of the sample
    time: float
    box: tuple              # (left, top, right, bottom) as fractions of the frame
    text: str
    score: float


def _readable(hit: Hit) -> bool:
    return hit.score >= READABLE and sum(c.isalnum() for c in hit.text) >= 2


def _wordy(value: str) -> bool:
    """Whether writing found without a plan can be a caption: a clock or a counter is not."""
    return sum(c.isalpha() for c in value) >= 2


def _iou(one: tuple, other: tuple) -> float:
    wide = min(one[2], other[2]) - max(one[0], other[0])
    tall = min(one[3], other[3]) - max(one[1], other[1])
    if wide <= 0 or tall <= 0:
        return 0.0
    shared = wide * tall
    total = (one[2] - one[0]) * (one[3] - one[1]) + (other[2] - other[0]) * (other[3] - other[1]) - shared
    return shared / total


def _alike(one: str, other: str) -> bool:
    return difflib.SequenceMatcher(None, _key(one), _key(other), autojunk=False).ratio() >= 0.6


def _read(media):
    """(samples, tracks): every line read in the sampled frames, followed from one sample to the next. A track is a
    list of hits of one line in samples that follow each other. Cached on the Media."""
    def make():
        try:
            samples = text.find(media)
            reader, tracks, running = None, [], []
            for index, sample in enumerate(samples):
                now = []
                for box in sample.boxes:
                    if box.height < LEAST_HEIGHT:
                        continue
                    reader = reader or text.Reader()
                    line = reader.read(sample.image, box)
                    hit = Hit(index, sample.time, box.box, line.text.strip(), line.score)
                    track = next((t for t in running if t[-1].index == index - 1 and _iou(t[-1].box, hit.box) >= 0.5
                                  and _alike(t[-1].text, hit.text)), None)
                    if track is None:
                        track = []
                        tracks.append(track)
                    else:
                        running.remove(track)
                    track.append(hit)
                    now.append(track)
                running = now
            return samples, tracks
        except models.ModelUnavailable as error:
            return str(error)
    result = media.cached("captions.read", make)
    if isinstance(result, str):
        raise models.ModelUnavailable(result)
    return result


def _best(track: list) -> Hit:
    return max(track, key=lambda hit: (_readable(hit), hit.score, len(hit.text)))


# --------------------------------------------------------------------------- ink

def _border(mask) -> float:
    """The share of the box's edge that a mask covers: letters stay off it, what is behind them does not."""
    import numpy as np

    return float(np.concatenate((mask[0], mask[-1], mask[:, 0], mask[:, -1])).mean())


def _extent(mask) -> int:
    import numpy as np

    rows, columns = np.nonzero(mask)
    return int((rows.max() - rows.min() + 1) * (columns.max() - columns.min() + 1))


def _ink(crop):
    """Which pixels of a text's box are the letters (or their outline), or None when the box is all one color. The
    pixels are split in two along the color axis they differ most on; the side that owns the edge is behind. Over a
    busy picture neither side keeps off the edge, so there the lightest or the darkest pixels are taken instead,
    whichever do, and of two that do, the one lying inside the other: the fill inside its outline."""
    import cv2
    import numpy as np

    height, width = crop.shape[:2]
    if height < 4 or width < 4:
        return None
    pixels = crop.reshape(height * width, -1).astype(np.float64)
    centered = pixels - pixels.mean(axis=0)
    _, axes = np.linalg.eigh(centered.T @ centered)
    along = centered @ axes[:, -1]
    low, high = float(along.min()), float(along.max())
    if high - low < 16:
        return None
    scaled = ((along - low) * 255 / (high - low)).astype(np.uint8).reshape(height, width)
    _, split = cv2.threshold(scaled, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = split.astype(bool)
    if _border(mask) > 0.5:
        mask = ~mask
    if _border(mask) <= CLEAN_EDGE:
        return mask
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float64)
    reach = EXTREME * (gray.max() - gray.min())
    ends = [end for end in (gray >= gray.max() - reach, gray <= gray.min() + reach)
            if end.sum() >= 0.03 * gray.size and _border(end) <= CLEAN_EDGE]
    return min(ends, key=_extent) if ends else mask


def _crop(image, box: tuple):
    height, width = image.shape[:2]
    left, top = max(0, int(box[0] * width)), max(0, int(box[1] * height))
    right, bottom = min(width, int(round(box[2] * width))), min(height, int(round(box[3] * height)))
    return image[top:bottom, left:right]


def _letter_height(ink) -> float | None:
    """In pixels of the crop: the height of the taller shapes (85th percentile), dots and commas left aside."""
    import cv2
    import numpy as np

    count, _, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    shapes = [(int(y), int(h)) for x, y, w, h, area in stats[1:count] if area >= 4 and h >= 3]
    inside = [(y, h) for y, h in shapes if y > 0 and y + h < ink.shape[0]]       # not the background at the edges
    heights = [h for _, h in inside or shapes]
    if not heights:
        return None
    tall = [h for h in heights if h >= 0.4 * max(heights)]
    return float(np.percentile(tall, 85))


def _cap_scale(words: str) -> float:
    """What to multiply a measured height by: writing with only small letters (no capital, figure, ascender or
    descender) shows the x-height, about three quarters of the capitals the limit is meant for."""
    letters = [c for c in words if c.isalnum()]
    return 1 / X_HEIGHT if letters and all(c in "aceimnorsuvwxz" for c in letters) else 1.0


def _contrast(crop, ink) -> float | None:
    """The WCAG contrast ratio of the letters against the pixels right around them."""
    import cv2
    import numpy as np

    value = crop.astype(np.float64) / 255
    linear = np.where(value <= 0.04045, value / 12.92, ((value + 0.055) / 1.055) ** 2.4)
    light = linear @ (0.0722, 0.7152, 0.2126)                   # the frames are BGR
    kernel, mask = np.ones((3, 3), np.uint8), ink.astype(np.uint8)
    core = cv2.erode(mask, kernel).astype(bool)
    near = cv2.dilate(mask, kernel)                             # skipped: the letters' soft edge
    ring = cv2.dilate(near, kernel).astype(bool) & ~near.astype(bool)
    if not ink.any() or not ring.any():
        return None
    letters = float(np.median(light[core if core.sum() >= 5 else ink]))
    around = float(np.median(light[ring]))
    return (max(letters, around) + 0.05) / (min(letters, around) + 0.05)


# --------------------------------------------------------------------------- size and contrast

def _with_models(function):
    @wraps(function)
    def run(media):
        try:
            return function(media)
        except models.ModelUnavailable as error:
            return skipped(str(error))
    return run


def _says(shown: Shown, hit: Hit) -> bool:
    """Whether a line read in a sample is writing of this planned text, at its time."""
    return shown.start - PLAN_SLACK <= hit.time <= shown.end + PLAN_SLACK and _holds(shown.text, hit.text)


def _unmeasured(media, read: list) -> list:
    """The plan's texts that are up long enough for a sample to show them and were measured in none. A text of one
    character is never judged, so it is not expected."""
    def up(shown: Shown) -> float:
        return min(shown.end, media.duration or shown.end) - shown.start

    return [shown for shown in _planned(media)
            if len(_key(shown.text)) >= 2 and up(shown) >= 1 / text.FPS - 1e-6
            and not any(_says(shown, hit) for hit in read)]


def _unread(missed: list, measured: float, expected: str):
    return warned(f"{len(missed)} of the plan's texts could not be measured in the frames, the first at "
                  f"{missed[0].start:.1f}s: {missed[0].text[:40]!r}", measured=measured, expected=expected)


def _captions(media):
    """(samples, hit lists) to measure, or a string: why there is nothing to measure."""
    samples, tracks = _read(media)
    planned = _planned(media)
    found = []
    for track in tracks:
        hits = [hit for hit in track if _readable(hit)]
        if planned:
            hits = [hit for hit in hits if any(_says(shown, hit) for shown in planned)]
        else:
            hits = [hit for hit in hits if _wordy(hit.text) and hit.box[3] - hit.box[1] >= UNPLANNED_HEIGHT]
            if len(hits) < 2:
                continue
        if hits:
            found.append(hits)
    if found:
        return samples, found
    if planned:
        return "none of the plan's texts could be read in the sampled frames"
    return "no readable words were found in two samples in a row"


def _measured(media, measure):
    """([(value, words, time)] of each caption, the plan's texts that were not measured). A value is the middle one
    over the samples that show the caption, so that one frame caught in a transition does not decide. Or a string:
    why nothing was measured."""
    captions = _captions(media)
    if isinstance(captions, str):
        return captions
    samples, found = captions
    results, read = [], []
    for hits in found:
        values = []
        for hit in hits:
            image = samples[hit.index].image
            crop = _crop(image, hit.box)
            ink = _ink(crop)
            value = None if ink is None else measure(hit, image, crop, ink)
            if value is not None:
                values.append(value)
                read.append(hit)
        if values:
            results.append((sorted(values)[len(values) // 2], _best(hits).text, hits[0].time))
    if not results:
        return "the text found could not be told apart from what is behind it"
    return results, _unmeasured(media, read)


@check("text.size", category="text", summary="Caption letters are large enough to read on a phone")
@_with_models
def size(media):
    def height(hit, image, crop, ink):
        letters = _letter_height(ink)
        return None if letters is None else letters * _cap_scale(hit.text) * 1080 / min(image.shape[:2])

    found = _measured(media, height)
    if isinstance(found, str):
        return skipped(found)
    least = media.spec.get("text.size", "min_px", MIN_PX)
    bad = media.spec.get("text.size", "fail_below_px", FAIL_PX)
    results, missed = found
    pixels, words, time = min(results)
    expected = f"letters at least {least:g} px high on a 1080 wide frame"
    if pixels >= least:
        if missed:
            return _unread(missed, round(pixels), expected)
        return passed(measured=round(pixels), expected=expected)
    result = failed if pixels < bad and _planned(media) else warned
    return result(f"letters are about {pixels:.0f} px high at {time:.1f}s: {words[:40]!r}", measured=round(pixels),
                  expected=expected)


@check("text.contrast", category="text", summary="Caption letters stand out from what is behind them")
@_with_models
def contrast(media):
    found = _measured(media, lambda hit, image, crop, ink: _contrast(crop, ink))
    if isinstance(found, str):
        return skipped(found)
    least = media.spec.get("text.contrast", "min_ratio", MIN_RATIO)
    bad = media.spec.get("text.contrast", "fail_below_ratio", FAIL_RATIO)
    results, missed = found
    ratio, words, time = min(results)
    expected = f"a contrast of at least {least:g}:1 with the outline, box or background"
    if ratio >= least:
        if missed:
            return _unread(missed, round(ratio, 2), expected)
        return passed(measured=round(ratio, 2), expected=expected)
    result = failed if ratio < bad and _planned(media) else warned
    return result(f"text has a contrast of only {ratio:.1f}:1 at {time:.1f}s: {words[:40]!r}",
                  measured=round(ratio, 2), expected=expected)


# --------------------------------------------------------------------------- time

def _stretch(media, samples, track: list) -> Shown:
    """From when to when the line of a track is on screen: its letters are looked for frame by frame on both sides
    of the samples that showed it."""
    import cv2
    import numpy as np

    times, frames = media.frames(fps=TIME_FPS, width=TIME_WIDTH)
    best = _best(track)
    seen = Shown(best.text, track[0].time, track[-1].time + 1 / text.FPS)
    first, last = (min(len(frames) - 1, round(hit.time * TIME_FPS)) for hit in (track[0], track[-1]))
    model = min(len(frames) - 1, round(best.time * TIME_FPS))
    if model < 0:
        return seen

    def gray(index):
        return cv2.cvtColor(_crop(frames[index], best.box), cv2.COLOR_BGR2GRAY).astype(np.int16)

    ink = _ink(_crop(frames[model], best.box))
    if ink is None or not ink.any():
        return seen
    letters = gray(model)[ink]

    def there(index) -> bool:
        return float((np.abs(gray(index)[ink] - letters) <= SAME_GRAY).mean()) >= 0.75

    if not (there(first) and there(last)):
        return seen
    while first > 0 and there(first - 1):
        first -= 1
    while last < len(frames) - 1 and there(last + 1):
        last += 1
    end = (last + 1) / TIME_FPS
    return Shown(best.text, float(times[first]), min(end, media.duration or end))


def _on_screen(media):
    """The captions read in the frames, with when each is up. Cached on the Media."""
    def make():
        samples, tracks = _read(media)
        found = []
        for track in tracks:
            if not _readable(_best(track)):
                continue
            box, shown = _best(track).box, _stretch(media, samples, track)
            # One place shows one text at a time: two tracks that stretch over the same time there are one caption,
            # split by a sample that was read wrong.
            twin = next((i for i, (other, was) in enumerate(found)
                         if _iou(box, other) >= 0.5 and min(shown.end, was.end) - max(shown.start, was.start)
                         > 0.5 * min(shown.end - shown.start, was.end - was.start)), None)
            if twin is None:
                found.append((box, shown))
            elif shown.end - shown.start > found[twin][1].end - found[twin][1].start:
                found[twin] = (box, shown)
        return sorted((shown for _, shown in found), key=lambda shown: shown.start)
    return media.cached("captions.on_screen", make)


def _timed(media):
    """(captions, planned): the plan's texts, or else those read in the frames."""
    planned = _planned(media)
    if planned:
        return planned, True
    return _on_screen(media), False


def _judged(media):
    """(captions, planned) whose time can be judged."""
    captions, planned = _timed(media)
    return (captions if planned else [shown for shown in captions if _wordy(shown.text)]), planned


def _together(captions: list) -> list:
    """Texts that come and go together are read as one: the lines of one caption."""
    groups: list[Shown] = []
    for shown in captions:
        for i, group in enumerate(groups):
            if abs(group.start - shown.start) <= PLAN_SLACK and abs(group.end - shown.end) <= PLAN_SLACK:
                groups[i] = Shown(f"{group.text} {shown.text}", group.start, max(group.end, shown.end))
                break
        else:
            groups.append(shown)
    return groups


@check("text.reading_speed", category="text", summary="Captions stay long enough to be read through")
@_with_models
def reading_speed(media):
    captions, planned = _judged(media)
    if not captions:
        return skipped("no readable text was found in the sampled frames")
    most = media.spec.get("text.reading_speed", "max_cps", MAX_CPS)
    bad = media.spec.get("text.reading_speed", "fail_cps", FAIL_CPS)
    rate, shown = max(((len(c.text) / max(c.end - c.start, 1 / TIME_FPS), c) for c in _together(captions)),
                      key=lambda item: item[0])
    expected = f"at most {most:g} characters a second"
    if rate <= most:
        return passed(measured=round(rate, 1), expected=expected)
    result = failed if rate > bad and planned else warned
    return result(f"{rate:.0f} characters a second at {shown.start:.1f}s: {shown.text[:40]!r}",
                  measured=round(rate, 1), expected=expected)


@check("text.on_screen_time", category="text", summary="No text only flashes past")
@_with_models
def on_screen_time(media):
    captions, planned = _judged(media)
    if not captions:
        return skipped("no readable text was found in the sampled frames")
    least = media.spec.get("text.on_screen_time", "min_s", MIN_S)
    flash = media.spec.get("text.on_screen_time", "flash_s", FLASH_S)
    expected = f"at least {least:g} s on screen, {flash:g} s for a single word"

    def short(shown: Shown) -> bool:
        length = shown.end - shown.start
        return length < flash - 1e-6 or (len(shown.text.split()) > 1 and length < least - 1e-6)

    shortest = min(shown.end - shown.start for shown in captions)
    found = [shown for shown in captions if short(shown)]
    if not found:
        return passed(measured=round(shortest, 2), expected=expected)
    worst = min(found, key=lambda shown: shown.end - shown.start)
    length = worst.end - worst.start
    result = failed if length < flash - 1e-6 and planned else warned
    return result(f"text is up for only {length:.2f} s at {worst.start:.1f}s: {worst.text[:40]!r}",
                  measured=round(length, 2), expected=expected)


# --------------------------------------------------------------------------- coverage

def _transcribe(media) -> list:
    """[(word, start, end, probability)] heard in the sound."""
    try:
        from faster_whisper import WhisperModel
    except ImportError as error:
        raise models.ModelUnavailable("speech to text needs faster-whisper "
                                      "(pip install -r requirements-shorts.txt)") from error
    try:
        model = WhisperModel(STT_MODEL, device="cpu", compute_type="int8", local_files_only=True)
    except Exception as error:      # it raises whatever the download library and CTranslate2 raise
        raise models.ModelUnavailable(f"the faster-whisper {STT_MODEL} model is not on this computer; fetch it once "
                                      f"with: {STT_FETCH}") from error
    sound = media.samples(16000).mean(axis=1)
    if not len(sound):
        return []
    try:
        segments, _ = model.transcribe(sound, language="en", word_timestamps=True, vad_filter=True)
        return [(word.word.strip(), float(word.start), float(word.end), float(getattr(word, "probability", 1.0)))
                for segment in segments if getattr(segment, "no_speech_prob", 0.0) <= 0.6
                for word in segment.words or ()]
    except Exception as error:
        raise models.ModelUnavailable(f"faster-whisper could not transcribe the sound: {error}") from error


def _word_shown(word: str, near: list) -> bool:
    """Whether the captions `near` in time to a heard word have it: as a word, nearly so, or run into its
    neighbors (the reader can lose spaces)."""
    wanted = _key(word)
    for shown in near:
        for other in shown.text.split():
            have = _key(other)
            if have == wanted or (len(wanted) >= 4 and difflib.SequenceMatcher(None, wanted, have).ratio() >= 0.75):
                return True
        if len(wanted) >= 4 and wanted in _key(shown.text):
            return True
    return False


def _run_together(said: list, index: int, captions: list) -> bool:
    """Whether word `index` of `said` (keys, in order) stands with its neighbors as one unbroken run in a word of the
    captions: the reader can lose spaces, and short words are too common to look for on their own."""
    tokens = [_key(other) for shown in captions for other in shown.text.split()]
    for first in range(max(0, index - 2), index + 1):
        for last in range(max(index, first + 1), min(len(said), index + 3)):
            run = "".join(said[first:last + 1])
            if any(run == token or (len(run) >= 4 and run in token) for token in tokens):
                return True
    return False


def _missed(heard: list, captions: list) -> list:
    """(word, start) of each heard (word, start, end, probability) that no caption near its time shows."""
    said = [_key(item[0]) for item in heard]
    missed = []
    for index, (word, start, end, _) in enumerate(heard):
        near = [c for c in captions if c.start - WORD_SLACK < end and start < c.end + WORD_SLACK]
        if not (_word_shown(word, near) or _run_together(said, index, near)):
            missed.append((word, start))
    return missed


def _other_language(media) -> str:
    """Why the sound is not to be transcribed by an English-only model, or ""."""
    for name in ("language", "lang"):
        value = media.meta.get(name)
        if isinstance(value, str) and value.strip() and not value.strip().casefold().startswith("en"):
            return f"the meta says the language is {value.strip()[:20]!r}, and {STT_MODEL} only knows English"
    return ""


def _latin(words: list) -> bool:
    """False for writing mostly in other letters, which is not speech an English-only model can be held against."""
    letters = [c for word in words for c in word if c.isalpha()]
    return 2 * sum("LATIN" in unicodedata.name(c, "") for c in letters) >= len(letters)


def _script(media) -> list:
    """The words to be said, when the plan has a voice to say them."""
    if not any(track.get("role") == "voice" for track in _records(_plan(media), "tracks")):
        return []
    for name in ("script", "narration", "say"):
        value = media.meta.get(name)
        if isinstance(value, str) and value.strip():
            return [_key(word) for word in value.split() if _key(word)]
    return []


@check("text.caption_coverage", category="text", summary="Spoken words are captioned", needs=("video", "audio"),
       weight=1.5)
@_with_models
def caption_coverage(media):
    tracks = _records(_plan(media), "tracks")
    if tracks and all(track.get("role") in ("music", "sfx") for track in tracks):
        return skipped("the plan has only music and effects tracks: no voice to caption")
    least = media.spec.get("text.caption_coverage", "min_share", MIN_SHARE)
    bad = media.spec.get("text.caption_coverage", "fail_below_share", FAIL_SHARE)
    expected = f"at least {least:.0%} of the spoken words captioned"
    foreign = "the captions or script are mostly not in Latin letters: speech is only transcribed in English"
    script = _script(media)
    if not _latin([shown.text for shown in _planned(media)] + script):
        return skipped(foreign)
    heard, unheard = [], _other_language(media)
    if not unheard:
        try:
            heard = [item for item in _transcribe(media) if _key(item[0])]
        except models.ModelUnavailable as error:
            unheard = str(error)
    if unheard and not script:
        return skipped(unheard)
    if not unheard and len(heard) < MIN_HEARD:
        return skipped("too few spoken words were heard to judge")
    captions, planned = _timed(media)
    if not _latin([shown.text for shown in captions]):
        return skipped(foreign)
    # captions read in the frames are sampled, so one that is missing may only have been up between two samples
    seen = "" if planned else f"; captions were read {text.FPS:g} times a second, so short ones may be missed"

    if unheard:
        written = Counter(_key(word) for shown in captions for word in shown.text.split())
        found = 0
        for index, word in enumerate(script):
            if written[word] > 0:
                written[word] -= 1
                found += 1
            elif _run_together(script, index, captions):
                found += 1
        share = found / len(script)
        how = f"the sound was not transcribed: {unheard}"
        if share >= least:
            return skipped(f"the captions have {share:.0%} of the script's words, but {how}")
        result = failed if share < bad and planned else warned
        return result(f"the captions have only {share:.0%} of the script's words ({how}){seen}",
                      measured=round(share, 3), expected=expected)

    missed = _missed(heard, captions)
    if planned and missed and not has_planned_captions(media):
        try:
            also = _missed(heard, captions + _on_screen(media))
        except models.ModelUnavailable:
            also = missed                                   # the frames cannot be read: the plan alone decides
        if len(also) < len(missed) and 1 - len(also) / len(heard) >= bad:
            missed, planned = also, False
            seen = f"; captions were read {text.FPS:g} times a second, so short ones may be missed"
    share = 1 - len(missed) / len(heard)
    if share >= least:
        return passed(measured=round(share, 3), expected=expected)
    sure = sum(item[3] for item in heard) / len(heard) >= UNSURE_HEARD
    result = failed if share < bad and planned and sure else warned
    words = " ".join(word for word, _ in missed[:6])
    doubt = "" if sure else "; the words were heard with little confidence"
    return result(f"only {share:.0%} of the words heard (transcribed as English) are captioned; missing from "
                  f"{missed[0][1]:.1f}s: {words[:60]!r}{doubt}{seen}", measured=round(share, 3), expected=expected)


# --------------------------------------------------------------------------- garbled

# UTF-8 read as Latin-1 or Windows-1252, and characters that stand for "could not be decoded"
_MOJIBAKE = re.compile("\ufffd|\u00c3[\u0080-\u00bf\u20ac\u201a\u0192\u201e\u2026\u2020\u2021\u02c6\u2030\u0160"
                       "\u2039\u0152\u017d\u2018\u2019\u201c\u201d\u2022\u2013\u2014\u02dc\u2122\u0161\u203a\u0153"
                       "\u017e\u0178]|\u00c2[\u00a0-\u00bf]|\u00e2\u20ac|\u00f0\u0178")


# a capital Ã before closing punctuation is how Portuguese in capitals ends a word ("MAÇÃ…"), not broken encoding
_FINAL_A = re.compile("\u00c3(?=[\u00bb\u2013\u2014\u2018\u2019\u201c\u201d\u2026]+(?![^\\W\\d_]))")


def _broken(value: str) -> bool:
    value = _FINAL_A.sub(lambda found: "A" if found.string[:found.start()][-1:].isupper() else found[0], value)
    return bool(_MOJIBAKE.search(value)) or any(unicodedata.category(c) in ("Cc", "Co", "Cn") and not c.isspace()
                                                for c in value)


def _nonsense(value: str) -> str:
    """A word of the text that no language would spell, or ""."""
    for word in re.findall(r"(?<![^\W\d_])[A-Za-z]{5,}(?![^\W\d_])", value):
        low = word.lower()
        if len(set(low)) < 3:           # "Brrrr", "Shhhh"
            continue
        if not re.search("[aeiouy]", low) or re.search("[b-df-hj-np-tv-xz]{7}", low):
            return word
    return ""


@check("text.garbled", category="text", summary="No broken or gibberish writing on screen")
def garbled(media):
    planned = _planned(media)
    broken = next((shown for shown in planned if _broken(shown.text)), None)
    if broken:
        return failed(f"a text of the plan is broken at {broken.start:.1f}s: {broken.text[:40]!r}",
                      expected="text that was decoded right")
    try:
        samples, tracks = _read(media)
    except models.ModelUnavailable as error:
        return skipped(str(error))
    sure = media.spec.get("text.garbled", "min_score", UNSURE)
    least = media.spec.get("text.garbled", "min_height", GARBLE_HEIGHT)
    judged, found = 0, []
    for track in tracks:
        best = _best(track)
        height, width = samples[best.index].image.shape[:2]
        left, top, right, bottom = best.box
        if len(track) < 2 or bottom - top < least or not _wordy(best.text) or sum(c.isalnum() for c in best.text) < 3:
            continue
        judged += 1
        if any(_holds(shown.text, best.text) for shown in planned) and best.score >= sure:
            continue
        if best.score < sure:
            if (right - left) * width >= 2 * (bottom - top) * height:       # shaped like writing
                found.append((track[0].time, f"cannot be read (garbled, or writing the model does not know): "
                                             f"{best.text[:40]!r}"))
        elif _broken(best.text) or _nonsense(best.text):
            found.append((track[0].time, f"reads as gibberish: {best.text[:40]!r}"))
    if found:
        time, what = min(found)
        return warned(f"text at {time:.1f}s {what}", measured=len(found), expected="writing that can be read")
    if not judged:
        return skipped("no text large enough to judge was found in two samples in a row")
    return passed(measured=0, expected="writing that can be read")

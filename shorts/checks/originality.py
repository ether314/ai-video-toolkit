"""Would a platform see this as posted before, mass-produced or someone else's?

The platforms' rules are in docs/research/platforms.md section 3. All thresholds are guesses to tune on real
results, overridable in platforms.json, except reuse's 50%, which is the figure in that document.

    originality.reuse       max_share 0.5 (more of the running time than this already delivered fails)
    originality.narrative   min_words 12 (different words of on-screen text that count as a story)
                            min_speech_s 2.0 (speech that counts as narration), still_share 0.8 (this much of the
                            running time on still pictures makes a slideshow), level "fail" on shorts, else "warn"
    originality.watermark   edge 30 (of 255: how sharp a mark's outline is), survive 0.35 (share of the cuts it
                            has to stay through, and two where there are two or more), share 0.45 (of the outlines
                            where it is, those that stay: a busy picture keeps a few of its own by chance)

`reuse` compares with the history of delivered videos (shorts/originality.py: `shorts.py delivered add`). It is
skipped, never passed, when there is no earlier post to compare with. The share is of the frames that can be
recognized; flat ones (black, one color) do not count either way.

`narrative` judges slideshows only. With a plan (the timeline in the video's meta) a slideshow is one whose clips are
still pictures; its words are the plan's texts (not the call to action), and are read off the picture only where a
format painted a card itself (meta "generated"). Without a plan it is two or more held pictures, zoomed or panned at
most, filling the video, and the words are read off the picture. Narration is a voice track in the plan, or speech
heard in the sound (singing too, where no plan says it is music). A script in the meta that nobody speaks does not
count. A word is a run of letters and their marks, so vowel signs do not break it. Skipped, never passed, when a
model needed to hear or read is missing, when most of the lines on screen are read with little certainty (writing
the reader does not know), or when the plan's text is in a script written without spaces (Thai, Lao, Khmer,
Burmese) and too few words are counted. YouTube names slideshows with little
narrative as not monetizable, so it fails for shorts and warns elsewhere.

`watermark` looks in the four corners (outside where this pipeline draws its own words) for sharp outlines that are
at the same place on both sides of cuts between different pictures. It cannot read whose mark it is: your own logo
in a corner is found too (`--skip originality.watermark`). A mark that moves from corner to corner is found where it
stays through a cut. A cut is not counted when the light alone changed, or when outlines stay in more than the one
corner that keeps the most (`SAME_VIEW` of what could stay): that is one fixed viewpoint, so a video with a held
caption or marks in two corners at once may be skipped. Things that stay in one corner only, with nothing else of
the background staying, look like a mark. Without a countable cut it is skipped, never passed. It does not see a mark that is very faint, in
the middle of the picture, on a very busy background, or inside footage that was letterboxed into the frame.
"""
from __future__ import annotations

import math
import os
import re
import unicodedata

from shorts import models, originality
from shorts.assets import kind_of
from shorts.checks import check, failed, passed, skipped, warned
from shorts.speech import vad
from shorts.vision import text

CUT = 22.0              # of 255: mean change from one sample to the next that is a cut
SHOT_FPS = 4.0
MIN_WORDS = 12
MIN_SPEECH_S = 2.0
STILL_SHARE = 0.8
MARK_WIDTH = 270        # frames are searched for a mark this wide
MARK_EDGE = 30.0
MARK_SURVIVE = 0.35
MARK_PIXELS = 30        # of outline, at MARK_WIDTH
MARK_SHARE = 0.45
MARK_ALIKE = 0.35       # two outlines are one when their gradients differ by less than this share of the steeper
MARK_SHADE = 48.0       # of 255, and their brightness by less than this
SAME_VIEW = 0.25        # of the outlines beyond one corner, those that stay through a cut at one viewpoint
# (name, left, top, right, bottom) as shares of the frame: above and below the strict safe zone, where text is drawn
CORNERS = (("top left", 0.0, 0.0, 0.45, 0.14), ("top right", 0.55, 0.0, 1.0, 0.14),
           ("bottom left", 0.0, 0.70, 0.45, 1.0), ("bottom right", 0.55, 0.70, 1.0, 1.0))
# Chinese, Japanese and Korean are written without spaces, so each sign counts as a word
_SIGN = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")
# Thai, Lao, Burmese and Khmer are too, but their signs are letters: the words in them cannot be counted here
_UNSPACED = re.compile(r"[\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff]")


# ------------------------------------------------------------------ shots
def _grays(media):
    import numpy as np

    _, frames = media.frames(fps=SHOT_FPS, width=135)
    weights = np.array([0.114, 0.587, 0.299], np.float32)
    return [frame.astype(np.float32) @ weights for frame in frames]


def shots(grays: list) -> list:
    """(first, end) sample numbers of each stretch between cuts."""
    import numpy as np

    starts = [0] + [i for i in range(1, len(grays)) if np.abs(grays[i] - grays[i - 1]).mean() > CUT]
    return list(zip(starts, starts[1:] + [len(grays)]))


def _held(before, after) -> bool:
    """Whether the second picture is the first one, moved or zoomed at most."""
    import cv2
    import numpy as np

    if (np.abs(before - after) > 24).mean() < 0.01:
        return True
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        _, warp = cv2.findTransformECC(before, after, warp, cv2.MOTION_AFFINE,
                                       (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 60, 1e-5), None, 5)
    except cv2.error:           # it did not settle: not the same picture
        return False
    height, width = before.shape
    moved = cv2.warpAffine(after, warp, (width, height), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                           borderMode=cv2.BORDER_REPLICATE)
    y, x = height // 10, width // 10
    return bool((np.abs(before - moved)[y:-y, x:-x] > 24).mean() < 0.02)


def _held_pictures(media) -> tuple[int, float]:
    """(how many held pictures, their share of the video)."""
    grays = _grays(media)
    held, frames, total = 0, 0, 0
    for first, end in shots(grays):
        if end - first < 2:          # a single sample: the middle of a transition
            continue
        total += end - first
        still = [_held(grays[i - 1], grays[i]) for i in range(first + 1, end)]
        if sum(still) >= 0.8 * len(still):
            held, frames = held + 1, frames + end - first
    return held, frames / total if total else 0.0


# ------------------------------------------------------------------ slideshow, words and voice
def _plan(media) -> dict:
    plan = media.meta.get("timeline")
    return plan if isinstance(plan, dict) else {}


def _items(plan: dict, key: str) -> list:
    value = plan.get(key) or []
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise ValueError(f"meta timeline {key} must be a list of records")
    return value


def _slideshow(media, share: float) -> tuple[bool, float]:
    """(whether this is a slideshow, the share of it on still pictures)."""
    clips = [c for c in _items(_plan(media), "clips") if c.get("src")]
    if clips:
        total = sum(float(c.get("duration") or 0) for c in clips)
        still = sum(float(c.get("duration") or 0) for c in clips if kind_of(str(c["src"])) == "image")
        found = still / total if total else 0.0
        return found >= share, found
    held, found = _held_pictures(media)
    return held >= 2 and found >= share, found


def words(texts) -> set:
    """The different words: signs of Chinese, Japanese and Korean, else runs of two or more letters and marks."""
    found: set = set()
    for line in map(str, texts):
        found.update(_SIGN.findall(line))
        # \w leaves out combining marks, which would cut Hindi or Tamil words to pieces; U+200C/D join letters
        runs = "".join(c if c in "\u200c\u200d" or unicodedata.category(c)[0] in "LM" else " "
                       for c in _SIGN.sub(" ", line))
        found.update(word.casefold() for word in runs.split() if len(word) >= 2)
    return found


def _painted(media) -> bool:
    """A format drew one of the pictures itself, so words may be in it that the plan does not list."""
    made = {os.path.basename(str(path)) for path in media.meta.get("generated") or []}
    return any(os.path.basename(str(c.get("src"))) in made for c in _items(_plan(media), "clips"))


def _read(media, enough: int) -> tuple[set, bool]:
    """(the words on screen, read until there are enough of them; whether most lines could not be read)."""
    found: set = set()
    samples = text.find(media)
    if not any(sample.boxes for sample in samples):
        return found, False
    reader = text.Reader()
    sure, unsure = 0, 0
    for sample in samples:
        for box in sample.boxes:
            line = reader.read(sample.image, box)
            if line.score >= 0.5:
                sure += 1
                found |= words([line.text])
            else:
                unsure += 1
            if len(found) >= enough:
                return found, False
    return found, unsure > sure


def _narrated(media, least: float) -> bool:
    roles = [track.get("role") for track in _items(_plan(media), "tracks")]
    if "voice" in roles:
        return True
    if media.audio is None or (roles and all(role in ("music", "sfx") for role in roles)):
        return False
    return vad.find(media).seconds >= least


@check("originality.narrative", category="content", summary="A slideshow tells something: narration or story text")
def narrative(media):
    spec = media.spec
    share = spec.get("originality.narrative", "still_share", STILL_SHARE)
    enough = spec.get("originality.narrative", "min_words", MIN_WORDS)
    least = spec.get("originality.narrative", "min_speech_s", MIN_SPEECH_S)
    if not _items(_plan(media), "clips") and not len(media.frames(fps=SHOT_FPS, width=135)[0]):
        return skipped("no picture frames could be decoded")
    slideshow, still = _slideshow(media, share)
    if not slideshow:
        return passed("not a slideshow", measured=round(still, 2))

    plan = _plan(media)
    planned = [str(item.get("text", "")) for item in _items(plan, "texts") if item.get("role") != "cta"]
    written = words(planned)
    expected = f"at least {enough} different words of on-screen text, or a spoken voice"
    if len(written) >= enough:
        return passed(f"a slideshow with {len(written)} words of text", measured=len(written), expected=expected)
    unknown = []
    try:
        if _narrated(media, least):
            return passed("a narrated slideshow", measured=len(written), expected=expected)
    except models.ModelUnavailable as error:
        unknown.append(str(error))
    if not _items(plan, "clips") or _painted(media):
        try:
            read, unread = _read(media, enough)
            written |= read
            if unread:
                unknown.append("text is on screen but could not be read")
        except models.ModelUnavailable as error:
            unknown.append(str(error))
        if len(written) >= enough:
            return passed(f"a slideshow with {len(written)} words of text", measured=len(written), expected=expected)
    if any(_UNSPACED.search(line) for line in planned):
        unknown.append("the words of writing without spaces cannot be counted")
    if unknown:
        return skipped(f"a slideshow, but whether it is narrated or captioned cannot be told: {unknown[0]}")
    level = spec.get("originality.narrative", "level", "fail" if spec.name == "shorts" else "warn")
    result = failed if level == "fail" else warned
    return result(f"a slideshow with no narration and only {len(written)} word(s) of text: platforms treat this "
                  "as mass-produced", measured=len(written), expected=expected)


@check("originality.reuse", category="content", summary="Mostly footage you have not posted before", weight=1.5)
def reuse(media):
    posts = originality.earlier(media)
    if not posts:
        return skipped(f"no earlier post to compare with in {originality.history_path()} "
                       "(record posted videos with `shorts.py delivered add`)")
    limit = media.spec.get("originality.reuse", "max_share", 0.5)
    found = originality.compare(media, posts)
    expected = f"<= {limit:.0%} of the running time already posted"
    if found.same_file:
        return failed(f"this very file was delivered on {found.source.date} as {found.source.name}: "
                      "posting it again is a re-upload", measured=1.0, expected=expected)
    if not found.frames:
        return skipped("no frame has enough in it to be recognized")
    share = round(found.share, 3)
    if found.source is None:
        return passed(measured=share, expected=expected)
    message = (f"{found.share:.0%} of the picture was posted before, most of it in {found.source.name} "
               f"({found.source.date})")
    if found.share > limit:
        return failed(message, measured=share, expected=expected)
    return passed(message, measured=share, expected=expected)


# ------------------------------------------------------------------ watermark
def _outlines(picture, edge: float):
    """(gradient, shape (2, h, w), and where it is sharp)."""
    import numpy as np

    gradient = np.stack([np.diff(picture, axis=1, prepend=picture[:, :1]),
                         np.diff(picture, axis=0, prepend=picture[:1])])
    return gradient, np.hypot(*gradient) > edge


def _different(before, after) -> bool:
    """Whether most of the lit picture changed by more than the light did: else it is one scene, and whatever
    stays may belong to it."""
    import numpy as np

    lit = np.maximum(before, after) > 24
    if not lit.any():
        return False
    change = (before - after)[lit]
    return float((np.abs(change - np.median(change)) < 12).mean()) < 0.5


def _lines(mask):
    """The long straight lines of a mask (0 and 1), a little widened."""
    import cv2
    import numpy as np

    height, width = mask.shape
    lines = (cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((1, width // 2), np.uint8))
             | cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((height // 5, 1), np.uint8)))
    return cv2.dilate(lines, np.ones((3, 3), np.uint8))


def _areas(height: int, width: int) -> list:
    return [(slice(int(top * height), int(bottom * height)), slice(int(left * width), int(right * width)))
            for _, left, top, right, bottom in CORNERS]


def _same_view(stayed, sharp, also) -> bool:
    """Whether outlines stay through the cut beyond the one corner that keeps the most: the background of a fixed
    camera does, a mark does not."""
    import numpy as np

    # letterbox edges and progress bars stay between any two pictures
    free = 1 - _lines(stayed.astype(np.uint8))
    stayed = stayed & (free > 0)
    best = max(_areas(*stayed.shape), key=lambda area: stayed[area].sum())
    beyond = np.ones(stayed.shape, bool)
    beyond[best] = False
    count = int((stayed & beyond).sum())
    could = min(int((sharp & beyond & (free > 0)).sum()), int((also & beyond & (free > 0)).sum()))
    return count >= MARK_PIXELS and count >= SAME_VIEW * could


def _lasting(media, edge: float, survive: float):
    """(the outlines that stay through cuts, how often each pixel is an outline at all), or None without a cut to
    tell by."""
    import numpy as np

    _, frames = media.frames(fps=SHOT_FPS, width=MARK_WIDTH)
    weights = np.array([0.114, 0.587, 0.299], np.float32)
    small = [frame[::2, ::2].astype(np.float32) @ weights for frame in frames]
    # one picture per shot: what moves in it is blurred away, what is laid over it stays sharp
    stills = [np.median(frames[first:end].astype(np.float32) @ weights, axis=0)
              for first, end in shots(small) if end - first >= 2]
    outlines = [_outlines(still, edge) for still in stills]
    votes, cuts = 0, 0
    for i in range(len(stills) - 1):
        if not _different(stills[i], stills[i + 1]):
            continue
        (one, sharp), (two, also) = outlines[i], outlines[i + 1]
        # the same outline in about the same shade, not merely an outline in both: textures cross by chance
        alike = np.hypot(*(one - two)) < MARK_ALIKE * np.maximum(np.hypot(*one), np.hypot(*two))
        if _same_view(sharp & also & alike, sharp, also):
            continue
        alike &= np.abs(stills[i] - stills[i + 1]) < MARK_SHADE
        votes, cuts = votes + (sharp & also & alike).astype(np.int32), cuts + 1
    if not cuts:
        return None
    return votes >= max(min(2, cuts), math.ceil(survive * cuts)), np.mean([sharp for _, sharp in outlines], axis=0)


def _marked(lasting, seen, share: float) -> list[str]:
    """The corners that hold something the size of a mark."""
    import cv2
    import numpy as np

    height, width = lasting.shape
    mask = lasting.astype(np.uint8)
    # letterbox edges, dividers and progress bars are long straight lines; letters are not
    mask &= 1 - _lines(mask)
    found = []
    for (name, *_), area in zip(CORNERS, _areas(height, width)):
        part = mask[area]
        # letters of one word, and a logo beside it, count together
        count, labels = cv2.connectedComponents(cv2.dilate(part, np.ones((7, 9), np.uint8)))
        for label in range(1, count):
            rows, columns = np.nonzero((labels == label) & (part > 0))
            if not (len(rows) >= MARK_PIXELS and np.ptp(columns) >= 0.05 * width
                    and 0.01 * height <= np.ptp(rows) <= 0.12 * height):
                continue
            around = seen[area][rows.min():rows.max() + 1, columns.min():columns.max() + 1]
            if len(rows) >= share * around.sum():
                found.append(name)
                break
    return found


@check("originality.watermark", category="content", summary="No mark in a corner that stays through cuts")
def watermark(media):
    edge = media.spec.get("originality.watermark", "edge", MARK_EDGE)
    survive = media.spec.get("originality.watermark", "survive", MARK_SURVIVE)
    share = media.spec.get("originality.watermark", "share", MARK_SHARE)
    outlines = _lasting(media, edge, survive)
    if outlines is None:
        return skipped("no cut between different viewpoints: a mark cannot be told from the scene")
    found = _marked(*outlines, share)
    expected = "nothing in a corner that stays through cuts"
    if found:
        return failed(f"a mark stays in the {' and '.join(found)} corner through cuts: another platform's "
                      "watermark or handle keeps a video from being recommended (a fixed object of the scene can look "
                      "the same)", measured=found, expected=expected)
    return passed(measured=[], expected=expected)

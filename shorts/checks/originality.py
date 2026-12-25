"""Would a platform see this as posted before, mass-produced or someone else's?

The platforms' rules are in docs/research/platforms.md section 3. All thresholds are guesses to tune on real
results, overridable in platforms.json, except reuse's 50%, which is the figure in that document.

    originality.reuse       max_share 0.5 (more of the running time than this already delivered fails)
    originality.narrative   min_words 12 (different words of on-screen text that count as a story)
                            min_speech_s 2.0 (speech that counts as narration), still_share 0.8 (this much of the
                            running time on still pictures makes a slideshow), level "fail" on shorts, else "warn"

`reuse` compares with the history of delivered videos (shorts/originality.py: `shorts.py delivered add`). It is
skipped, never passed, when there is no earlier post to compare with. The share is of the frames that can be
recognized; flat ones (black, one color) do not count either way.

`narrative` judges slideshows only. With a plan (the timeline in the video's meta) a slideshow is one whose clips are
still pictures; its words are the plan's texts (not the call to action), and are read off the picture only where a
format painted a card itself (meta "generated"). Without a plan it is two or more held pictures, zoomed or panned at
most, filling the video, and the words are read off the picture. Narration is a voice track in the plan, or speech
heard in the sound (singing too, where no plan says it is music). A script in the meta that nobody speaks does not
count. Skipped, never passed, when a model needed to hear or read is missing. YouTube names slideshows with little
narrative as not monetizable, so it fails for shorts and warns elsewhere.
"""
from __future__ import annotations

import os
import re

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
# a word of two letters or more; Chinese, Japanese and Korean are written without spaces, so each sign counts
_WORD = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]|[^\W\d_\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]{2,}")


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
    return {word.casefold() for line in texts for word in _WORD.findall(str(line))}


def _painted(media) -> bool:
    """A format drew one of the pictures itself, so words may be in it that the plan does not list."""
    made = {os.path.basename(str(path)) for path in media.meta.get("generated") or []}
    return any(os.path.basename(str(c.get("src"))) in made for c in _items(_plan(media), "clips"))


def _read(media, enough: int) -> set:
    """The words on screen, read until there are enough of them."""
    found: set = set()
    samples = text.find(media)
    if not any(sample.boxes for sample in samples):
        return found
    reader = text.Reader()
    for sample in samples:
        for box in sample.boxes:
            line = reader.read(sample.image, box)
            if line.score >= 0.5:
                found |= words([line.text])
            if len(found) >= enough:
                return found
    return found


def _narrated(media, least: float) -> bool:
    roles = [track.get("role") for track in _items(_plan(media), "tracks")]
    if "voice" in roles:
        return True
    if media.audio is None or (roles and all(role in ("music", "sfx") for role in roles)):
        return False
    return vad.find(media).seconds >= least


@check("originality.narrative", category="compliance", summary="A slideshow tells something: narration or story text")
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
    written = words(item.get("text", "") for item in _items(plan, "texts") if item.get("role") != "cta")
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
            written |= _read(media, enough)
        except models.ModelUnavailable as error:
            unknown.append(str(error))
        if len(written) >= enough:
            return passed(f"a slideshow with {len(written)} words of text", measured=len(written), expected=expected)
    if unknown:
        return skipped(f"a slideshow, but whether it is narrated or captioned cannot be told: {unknown[0]}")
    level = spec.get("originality.narrative", "level", "fail" if spec.name == "shorts" else "warn")
    result = failed if level == "fail" else warned
    return result(f"a slideshow with no narration and only {len(written)} word(s) of text: platforms treat this "
                  "as mass-produced", measured=len(written), expected=expected)


@check("originality.reuse", category="compliance", summary="Mostly footage you have not posted before", weight=1.5)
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

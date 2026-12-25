"""The post kit: one folder per finished video, with everything needed to post it by hand.

    <out>/<date>-<format>-<slug>/
        video.mp4  video.meta.json      the video, and what is known about it (the AI flag travels with it)
        thumbnail.jpg                   a sharp, well-exposed frame, with the title when there is one
        contact_sheet.jpg               frames across the whole video, to look it over at a glance
        post.md                         title, what to say, caption and hashtags per platform, notes, credits
        report.md                       the quality checks, and what the kit trimmed or left out

The words come from <video>.meta.json (title, caption, hashtags, format, ai_generated, say, credits, timeline) or
from what the caller passes. Nothing is made up: a missing title or caption is named as missing. Captions, titles,
hashtags and mentions are cut to the "post" limits of shorts/data/platforms.json. A kit is never written over an
older one.

The AI marks are those the compliance checks count: ai_generated, a true ai_persona, and the asset and credit
records. The kit's video.meta.json keeps everything those checks read, with local paths cut to file names ("1/name",
"2/name" where different files share one) and a timeline file written out as the plan it holds, so checking the kit's
video again gives the same answers. An AI-made video whose meta says nothing of ai_disclosure gets it recorded as true,
because post.md says to turn the label on. A plan file that cannot be read is left out, and when some AI data could not
be read no "not AI-made" mark travels on. One exception to the same answers:
compliance.post_limits is judged in the kit on the text as fitted to the report's platform, which is what gets posted,
while video.meta.json keeps the words whole.

The thumbnail's frame score and the posting notes are conventions and heuristics, not platform rules
(sources: docs/research/platforms.md).
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import unicodedata
import uuid
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from shorts import platforms
from shorts.checks import compliance
from shorts.media import Media
from shorts.report import Report, run_checks
from shorts.timeline import Timeline

NAMES = {"tiktok": "TikTok", "reels": "Instagram Reels", "shorts": "YouTube Shorts"}
_TITLED = ("shorts",)                 # platforms with a title field of its own
_SAMPLES = 24                         # frames looked at for the thumbnail and the contact sheet
_JPEG_MAX = 2 * 1000 * 1000
_TAG = re.compile(r"(?<![\w/&#])#(?![\ufe0f\u20e3])([^\s#@.,;:!?()\[\]{}\"'<>/\\|+=*&^%$~`\-–—…“”‘’«»、。，！？]+)")
_MENTION = re.compile(r"(?<![\w.@/])@(?=\w)")
_PATH_KEYS = ("path", "src", "file", "filename")      # where a record or a timeline names a file
_EMPTY = (None, "", [])


# --------------------------------------------------------------------------- the words
@dataclass
class Post:
    title: str = ""
    caption: str = ""
    hashtags: list = field(default_factory=list)     # without "#"
    say: str = ""
    say_from: str = ""                               # "script" or "screen"
    format: str = ""
    ai_generated: bool | None = None                 # None: unknown
    ai_unread: bool = False                          # data that may hold the flag was not read or understood
    credits: list = field(default_factory=list)      # lines of text
    credit_records: list = field(default_factory=list)     # as given, with file names instead of local paths
    carried: dict = field(default_factory=dict)      # what else the compliance checks read, as the kit keeps it
    notes: list = field(default_factory=list)


def _text(value) -> str:
    if isinstance(value, (list, tuple)):
        return "\n".join(_text(v) for v in value).strip()
    return "" if value is None else str(value).strip()


def _flag(value) -> bool | None:
    word = str(value).strip().lower()
    return True if word in ("true", "yes", "1") else False if word in ("false", "no", "0") else None


def clean_tags(value) -> list[str]:
    """Hashtags from a list or a string, without "#" and punctuation, the first spelling of each kept."""
    items = re.split(r"[\s,#]+", value) if isinstance(value, str) else [str(v) for v in _as_list(value)]
    seen: dict[str, str] = {}
    for item in items:
        tag = "".join(c for c in item if c == "_" or unicodedata.category(c)[0] in "LMN"
                      and not ("\ufe00" <= c <= "\ufe0f" or c == "\u20e3"))    # marks that only dress an emoji
        if tag:
            seen.setdefault(tag.casefold(), tag)
    return list(seen.values())


def _credit(item) -> str:
    if not isinstance(item, dict):
        return str(item).strip()
    who = item.get("credit") or Path(str(item.get("path") or item.get("src") or "")).name or "unnamed asset"
    return "; ".join(str(part) for part in
                     (who, item.get("license") or "license not stated", item.get("url")) if part)


def _name(path: str) -> str:
    return re.split(r"[/\\]", path.rstrip("/\\"))[-1]


def _portable(item, names: dict):
    """A record with each local path cut to the name it travels under. URLs stay as they are."""
    if isinstance(item, dict):
        cut = {}
        for key, value in item.items():
            if key in _PATH_KEYS and isinstance(value, str) and value in names:
                cut[key] = names[value]
            elif key in ("path", "src") and isinstance(value, str):
                cut[key] = _name(value)
            else:
                cut[key] = _portable(value, names)
        return cut
    if isinstance(item, list):
        return [_portable(value, names) for value in item]
    if isinstance(item, str):
        text = item.strip()
        root = re.match(r"file://|~[/\\]|[A-Za-z]:[/\\]|\\\\|/(?!/)", text)
        if root and "://" not in text[root.end():]:
            return _name(text)
    return item


def _without_no(records):
    """The records without the marks that say "not AI-made". What is not a list of records stays as it is."""
    if not isinstance(records, list):
        return records
    return [{k: v for k, v in r.items() if k != "ai_generated" or _flag(v) is not False} if isinstance(r, dict) else r
            for r in records]


def _unvouched(data: dict) -> dict:
    """A meta without any "not AI-made" mark: its own, and those of its asset and credit records."""
    cut = _without_no([data])[0]
    for key in ("assets", "credits"):
        if key in cut:
            cut[key] = _without_no(cut[key])
    return cut


def _plan_files(plan) -> list[str]:
    """The files a timeline draws or plays, each once, from whatever of it can be read."""
    if not isinstance(plan, dict):
        return []
    items = [*_as_list(plan.get("clips")), *_as_list(plan.get("tracks"))]
    return list(dict.fromkeys(str(item["src"]) for item in items if isinstance(item, dict) and item.get("src")))


def _travel_names(used: list, records: list, folder: Path) -> dict:
    """Each local path -> what the kit calls it: its file name, or "1/name", "2/name" where different files share
    one, so that a record still stands for the file it was about and no other."""
    pathed = [value for record in records for key in _PATH_KEYS
              if isinstance(value := record.get(key), str) and re.search(r"[/\\]", value)
              and not re.match(r"(?!file:)\w{2,}://", value)]
    files: dict = {}                                   # name -> {the whole path: its spellings}
    for path in (*used, *pathed):
        whole = os.path.normpath(os.path.join(folder, path))
        files.setdefault(_name(path), {}).setdefault(whole, []).append(path)
    names = {}
    for name, found in files.items():
        beside = os.path.normpath(os.path.join(folder, name))       # the one next to the video keeps its name
        others = [whole for whole in found if whole != beside]
        for whole, spellings in found.items():
            kept = whole == beside or len(found) == 1
            names.update(dict.fromkeys(spellings, name if kept else f"{others.index(whole) + 1}/{name}"))
    return names


def _portable_plan(plan, names: dict):
    """The timeline with its files renamed. Its on-screen texts are words, not paths, and stay as they are."""
    if not isinstance(plan, dict):
        return _portable(plan, names)                  # not a plan: the checks say so
    return {key: _portable(value, names) if key in ("clips", "tracks", "meta") else value
            for key, value in plan.items()}


def _timeline(value, folder: Path) -> Timeline | None:
    if not value:
        return None
    return Timeline.from_dict(value) if isinstance(value, dict) else Timeline.load(folder / str(value))


def read_post(meta: dict, folder: Path, given: dict | None = None) -> Post:
    """What `given` says wins over the video's meta, which wins over its timeline. The AI flag only ever sticks:
    any one of them, or any asset or credit record, saying something is AI-made is enough, and so is an AI persona.
    Records say "not AI-made" only together: all of them, with one for every file the timeline uses."""
    if not isinstance(meta, dict):
        raise ValueError("the video's meta.json must hold a JSON object")
    given = {k: v for k, v in (given or {}).items() if v not in (None, "", [])}
    post = Post()
    try:
        timeline = _timeline(meta.get("timeline"), folder)
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
        timeline = None
        post.notes.append(f"SKIPPED the timeline could not be read ({type(error).__name__})")
    planned = timeline.meta if timeline else {}
    layers = (given, meta, planned)

    def first(key):
        return next((layer[key] for layer in layers if layer.get(key) not in (None, "", [])), None)

    post.title = " ".join(_text(first("title")).split())
    post.caption = _text(first("caption"))
    post.hashtags = clean_tags(first("hashtags"))
    post.format = _text(first("format"))
    post.say = _text(first("say") or first("script"))
    if post.say:
        post.say_from = "script"
    elif timeline:
        spoken = sorted((t for t in timeline.texts if t.role in ("hook", "title", "caption", "cta")),
                        key=lambda t: t.start)
        post.say = "\n".join(t.text.strip() for t in spoken if t.text.strip())
        post.say_from = "screen" if post.say else ""

    credits = [item for layer in layers for item in _as_list(layer.get("credits"))]
    listed = [layer.get("assets") for layer in layers]
    records = [r for r in (*(a for value in listed for a in _as_list(value)), *credits) if isinstance(r, dict)]
    odd = any(value not in _EMPTY and not (isinstance(value, list) and all(isinstance(a, dict) for a in value))
              for value in listed)
    plan = meta.get("timeline")
    if isinstance(plan, str) and timeline:
        plan = timeline.to_dict()                      # the file it names does not travel with the kit
    used = _plan_files(plan)
    names = _travel_names(used, records, folder)
    post.credit_records = [_portable(item, names) for item in credits]
    post.credits = list(dict.fromkeys(line for line in map(_credit, post.credit_records) if line))

    marks = [("ai_generated", item.get("ai_generated")) for item in (*layers, *records)]
    marks += [("ai_persona", layer.get("ai_persona")) for layer in layers]
    garbled = sorted({key for key, value in marks if value not in _EMPTY and _flag(value) is None})
    persona = any(_flag(layer.get("ai_persona")) for layer in layers)
    declared = any(_flag(layer.get("ai_generated")) is False for layer in layers)
    unplanned = bool(meta.get("timeline")) and timeline is None
    # the records the kit keeps: what compliance will have to go by when the kit's video is checked again
    kept = [{**r, "ai_generated": _flag(r.get("ai_generated"))}
            for r in (*_as_list(meta.get("assets")), *credits) if isinstance(r, dict)]
    vouched = not (odd or unplanned) and compliance.recorded_clean(kept, used, folder)
    post.ai_generated = (True if any(_flag(value) for _, value in marks) else
                         False if declared or vouched else None)
    post.notes += [f"SKIPPED an {key} value was not understood (use true or false)" for key in garbled]
    if odd:
        post.notes.append("SKIPPED the asset records were not understood (use a list of records)")
    post.ai_unread = bool(garbled) or odd or unplanned
    post.carried = {"assets": _portable(meta.get("assets"), names),
                    # a plan file that could not be read is left out (post.md says so)
                    "timeline": None if isinstance(plan, str) else _portable_plan(plan, names),
                    "ai_persona": True if persona else meta.get("ai_persona"),
                    "ai_disclosure": meta.get("ai_disclosure"), "narration": meta.get("narration"),
                    # a script that is the words written as "say" travels once; any other is still checked
                    "script": meta.get("script") if _text(meta.get("script")) != post.say else None}
    if post.ai_generated and _flag(given.get("ai_generated")) is False:
        post.notes.append("the video's own data says it is AI-made, so the AI label stays on")
    return post


def _as_list(value) -> list:
    return value if isinstance(value, list) else [value] if value else []


# --------------------------------------------------------------------------- per platform
def units(text: str) -> int:
    """Length in UTF-16 units, the strictest way the platforms count (an emoji is two)."""
    return len(text.encode("utf-16-le", "surrogatepass")) // 2


def shorten(text: str, limit: int) -> str:
    """At most `limit` units, cut between words and marked with an ellipsis."""
    if units(text) <= limit:
        return text
    used, end = 0, 0
    for char in text:
        used += units(char)
        if used > limit - 1:                  # one unit for the ellipsis
            break
        end += 1
    cut = text[:end]
    if end < len(text) and not text[end].isspace():
        words = cut.rsplit(None, 1)
        if len(words) == 2:
            cut = words[0]
        elif cut.startswith(("#", "@")):      # half a tag or a name is another tag or name
            cut = ""
    cut = cut.rstrip()
    return cut + "…" if cut else ""


def _is_tag(word: str) -> bool:
    return all(map(compliance.is_tag, clean_tags(word)))


def _tags(text: str) -> list[str]:
    return [word for word in _TAG.findall(text) if _is_tag(word)]


def _keep_first(pattern: re.Pattern, text: str, allowed: int, counts=lambda match: True) -> str:
    """Matches beyond the `allowed` first lose their "#" or "@" and stay as words. A match that does not count
    is left as it is."""
    count = 0

    def one(match):
        nonlocal count
        if not counts(match):
            return match.group(0)
        count += 1
        return match.group(0) if count <= allowed else match.group(0)[1:]
    return pattern.sub(one, text)


@dataclass
class Fitted:
    platform: str
    title: str                    # "" for a platform without a title field
    text: str                     # caption and hashtags, ready to paste
    hashtags: list
    notes: list


def fit(post: Post, platform: str) -> Fitted:
    """The caption, hashtags and title cut to what `platform` takes."""
    spec = platforms.load(platform)
    max_chars = spec.get("post", "max_caption_chars", 2200)
    max_tags = spec.get("post", "max_hashtags", 5)
    max_mentions = spec.get("post", "max_mentions")
    notes = []
    title = ""
    if platform in _TITLED:
        title = shorten(post.title, spec.get("post", "max_title_chars", 100))
        if title != post.title:
            notes.append("title shortened")
    quota = max(0, max_tags - len(_tags(title)))

    body = _keep_first(_TAG, post.caption, quota, lambda match: _is_tag(match.group(1)))
    if max_mentions is not None:
        body = _keep_first(_MENTION, body, max_mentions)
        if len(_MENTION.findall(post.caption)) > max_mentions:
            notes.append(f"mentions cut to {max_mentions}")

    listed = clean_tags(_tags(post.caption) + post.hashtags)
    wanted = [tag for tag in listed if compliance.is_tag(tag)]
    if len(wanted) < len(listed):
        left = " ".join("#" + tag for tag in listed if tag not in wanted)
        notes.append(f"{left} left off: a short number is not a hashtag")

    def extras() -> list[str]:
        found = _tags(body)
        inline = {t.casefold() for t in clean_tags(found)}        # "#fun" with an emoji on it is still "fun"
        return [t for t in wanted if t.casefold() not in inline][:max(0, quota - len(found))]

    def joined(tags) -> str:
        return "\n\n".join(part for part in (body, " ".join("#" + t for t in tags)) if part)

    tags = extras()
    full = body
    while body and units(joined(tags)) > max_chars:
        room = max_chars - (units(" ".join("#" + t for t in tags)) + 2 if tags else 0)
        body = shorten(body, max(0, min(room, units(body) - 1)))
        tags = extras()
    while tags and units(joined(tags)) > max_chars:
        tags.pop()
    if body != full:
        notes.append(f"caption shortened to fit {max_chars} characters")
    used = clean_tags(_tags(body) + tags)
    if len(used) < len(wanted):
        notes.append(f"hashtags cut from {len(wanted)} to {len(used)}")
    low, high = spec.get("post", "good_hashtags", [0, max_tags])
    if not low <= len(used) <= high:
        notes.append(f"{len(used)} hashtags; {low}-{high} usually works better")
    return Fitted(platform, title, joined(tags), used, notes)


# --------------------------------------------------------------------------- the pictures
def _write_jpeg(path: Path, image) -> None:
    import cv2

    for quality in (92, 85, 75, 60, 45):
        ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            raise RuntimeError(f"could not encode {path.name}")
        if len(data) <= _JPEG_MAX:
            break
    path.write_bytes(data.tobytes())


def _samples(media: Media):
    """(times, frames) spread over the picture, frames[i] being the one on screen at times[i]. Not Media.frames:
    with ffmpeg's default rounding it returns the frame from half an interval after the time it names."""
    def make():
        import numpy as np

        width = 270
        height = max(2, math.floor(media.video.height * width / media.video.width / 2 + 0.5) * 2)
        rate = _SAMPLES / max(media.duration, 0.1)
        raw = media._decode(["-i", str(media.path), "-map", "0:v:0", "-vf",
                             f"fps={rate}:start_time=0:round=up,scale={width}:{height}:flags=area",
                             "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"])
        count = len(raw) // (width * height * 3)
        if not count:
            raise ValueError(f"no picture could be read from {media.path.name}")
        frames = np.frombuffer(raw[: count * width * height * 3], np.uint8).reshape(count, height, width, 3)
        return np.arange(count) / rate, frames
    return media.cached("postkit_samples", make)


def pick_time(media: Media) -> float:
    """The sharp, well-exposed, contrasty moment, away from the very start and end."""
    import cv2

    times, frames = _samples(media)

    def score(index: int) -> float:
        gray = cv2.cvtColor(frames[index], cv2.COLOR_BGR2GRAY)
        exposure = max(0.0, 1.0 - abs(float(gray.mean()) - 128) / 128)
        detail = 1 + float(cv2.Laplacian(gray, cv2.CV_64F).var()) ** 0.5
        return detail * exposure * (1 + float(gray.std()) / 64)

    inside = [i for i, t in enumerate(times) if 0.05 * media.duration <= t <= 0.9 * media.duration]
    return float(times[max(inside or range(len(times)), key=score)])


def _last_frame_time(media: Media) -> float:
    """When the last picture starts, from the packet times: the sound may run on well past it."""
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time",
                          "-of", "csv=p=0", str(media.path)],
                         capture_output=True, encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL)
    stamps = [float(stamp) for stamp in re.findall(r"-?\d+\.\d+", out.stdout)]
    start = float(media.probe.get("format", {}).get("start_time") or 0)
    return max(0.0, max(stamps, default=start) - start)


def _still(media: Media, at: float, width: int, height: int):
    """The frame on screen at `at`, whole, on a blurred copy of itself where its shape is not the target's.
    Returns (image, the second it was taken from): `at`, or an earlier one when the picture has ended by then.
    The fps filter picks it, as in _samples, so a scored frame and the one written are the same."""
    import numpy as np

    def decode(moment: float):
        stamp = math.ceil(moment * 1000 - 1e-6) / 1000          # up, so a frame starting at `moment` counts
        graph = (f"[0:v:0]fps=1000:start_time={stamp:.3f}:round=up,trim=end_frame=1,"   # one frame, however long held
                 f"scale='trunc(iw*sar/2)*2':ih,setsar=1,split[a][b];"
                 f"[a]scale={width}:{height}:force_original_aspect_ratio=increase,"
                 f"crop={width}:{height},boxblur=24[bg];"
                 f"[b]scale={width}:{height}:force_original_aspect_ratio=decrease[fg];"
                 f"[bg][fg]overlay=(W-w)/2:(H-h)/2[v]")
        raw = media._decode(["-i", str(media.path), "-filter_complex", graph, "-map", "[v]",
                             "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"])
        if len(raw) != width * height * 3:
            return None
        return np.frombuffer(raw, np.uint8).reshape(height, width, 3).copy()

    image = decode(at)
    if image is not None:
        return image, at
    for fallback in (lambda: _last_frame_time(media), lambda: float(_samples(media)[0][-1])):
        moment = fallback()
        image = decode(moment)
        if image is not None:
            return image, moment
    raise ValueError(f"no picture could be read from {media.path.name}")


def draw_title(image, title: str, box: tuple):
    """`title` in at most three lines inside `box` [left, top, right, bottom]. Returns (image, "", what was left
    out of the title) or (the image unchanged, why the text was left off, [])."""
    try:
        import numpy as np
        from PIL import Image, ImageDraw, ImageFont

        from editkit.effects import EMOJI, find_font
    except ImportError as error:
        return image, f"{error.name or 'Pillow'} is not installed", []
    words = EMOJI.sub("", title).split()
    if not words:
        return image, "the title has no letters", []
    face = find_font()

    def load(size: int):
        return ImageFont.truetype(face, size) if face else ImageFont.load_default(size)

    probe = load(48)

    def shape(char: str):
        mask = probe.getmask(char)
        return mask.size, bytes(mask)

    missing = shape("\U0010ffff")
    if any(shape(c) == missing for c in set("".join(words)) if unicodedata.category(c)[0] in "LN"):
        return image, "no installed font has the title's letters (set EDIT_FONT to one that does)", []
    left, top, right, bottom = box

    def wrap(font, items):
        lines = [""]
        for word in items:
            trial = f"{lines[-1]} {word}".strip()
            if font.getlength(trial) <= right - left - 24:
                lines[-1] = trial
            elif font.getlength(word) <= right - left - 24:
                lines.append(word)
            else:
                return None
        return [line for line in lines if line]

    def fits(size: int, items):
        lines = wrap(load(size), items)
        return lines if lines and len(lines) <= 3 and len(lines) * size * 1.2 <= bottom - top else None

    size = 140
    while size > 56 and not fits(size, words):
        size -= 6
    lines = fits(size, words)
    shortened = not lines
    kept = list(words)
    while not lines and kept:                 # too long even when small: keep the first words
        if len(kept) > 1:
            kept.pop()
            lines = fits(size, [*kept[:-1], kept[-1] + "…"])
        else:
            word = kept.pop()
            while len(word) > 1 and not lines:
                word = word[:-1]
                lines = fits(size, [word + "…"])
    if not lines:
        return image, "the title does not fit", []
    canvas = Image.fromarray(np.ascontiguousarray(image[:, :, ::-1]))
    draw = ImageDraw.Draw(canvas)
    step = size * 1.2
    y = (top + bottom - step * len(lines)) / 2 + step / 2
    for line in lines:
        draw.text(((left + right) / 2, y), line, font=load(size), anchor="mm", fill="white",
                  stroke_width=max(3, size // 14), stroke_fill="black")
        y += step
    changes = ["title shortened on the thumbnail"] if shortened else []
    # EMOJI also takes invisible joiners, which some scripts use: only a lost symbol is worth a note
    if any(unicodedata.category(c) in ("So", "Cn") for run in EMOJI.findall(title) for c in run):
        changes.append("emoji and symbols left off the thumbnail title")
    return np.asarray(canvas)[:, :, ::-1].copy(), "", changes


def thumbnail(media: Media, path: Path, title: str = "", at: float | None = None) -> tuple[float, str, list]:
    """Writes the cover picture. Returns the moment used, why there is no title on it ("" when there is) and
    notes on what differs from what was asked for."""
    width = media.spec.get("delivery.frame", "width", 1080)
    height = media.spec.get("delivery.frame", "height", 1920)
    if at is None:
        at = pick_time(media)
    elif not 0 <= at < media.duration:
        raise ValueError(f"the thumbnail time must be between 0 and {media.duration:.1f} s")
    asked = at
    image, at = _still(media, at, width, height)
    notes = [] if at == asked else [f"no picture at {asked:.2f} s: the thumbnail is the frame at {at:.2f} s"]
    why = "no title was given"
    if title:
        left, top, right, bottom = media.spec.get("safe_zone", "strict", [120, 270, 940, 1248])
        top = max(top, (height - width) // 2)          # feeds crop the cover to the middle square
        image, why, changes = draw_title(image, title, (left, top, right, bottom))
        notes += changes
    _write_jpeg(path, image)
    return at, why, notes


def contact_sheet(media: Media, path: Path, columns: int = 4, rows: int = 3) -> None:
    """Frames from start to end, each with its time."""
    import cv2
    import numpy as np

    times, frames = _samples(media)
    picks = np.unique(np.linspace(0, len(frames) - 1, columns * rows).round().astype(int))
    h, w = frames.shape[1:3]
    used = -(-len(picks) // columns)
    sheet = np.zeros((used * (h + 8) + 8, columns * (w + 8) + 8, 3), np.uint8)
    for cell, index in enumerate(picks):
        tile = frames[index].copy()
        label = f"{times[index]:.1f}s"
        for color, thickness in (((0, 0, 0), 4), ((255, 255, 255), 1)):
            cv2.putText(tile, label, (6, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, thickness, cv2.LINE_AA)
        row, column = divmod(cell, columns)
        y, x = 8 + row * (h + 8), 8 + column * (w + 8)
        sheet[y:y + h, x:x + w] = tile
    _write_jpeg(path, sheet)


# --------------------------------------------------------------------------- post.md and report.md
def _block(text: str) -> str:
    longest = max((len(run) for run in re.findall(r"`+", text)), default=0)
    fence = "`" * max(3, longest + 1)
    return f"{fence}text\n{text}\n{fence}"


def _disclosure(ai: bool | None, unread: bool = False) -> str:
    if ai:
        return ("**YES, this video has AI-made content.** Turn on the AI content label on every platform when you "
                "upload. If the account regularly shows an AI person, Meta also asks for the AI profile label.")
    if ai is None:
        return ("**UNKNOWN. Decide before posting.** If any picture, voice or music is AI-made and could pass as "
                "real, turn on the AI content label.")
    if unread:
        return ("**CHECK BEFORE POSTING.** The video was declared not AI-made, but some of its data could not be "
                "read or understood and may say otherwise (report.md names it). If any picture, voice or music is "
                "AI-made and could pass as real, turn on the AI content label.")
    return "Declared as not AI-made. No label needed unless that is wrong."


def _posting_notes(platform: str, seconds: float, cover_at: float) -> list[str]:
    cover = f"the frame at {cover_at:.1f} s"
    return {
        "tiktok": [f"Set the cover to {cover} (thumbnail.jpg shows it).",
                   "3 to 5 hashtags that match the video is the usual advice (no official number)."],
        "reels": ["Upload thumbnail.jpg as the cover. The profile grid crops it to 3:4.",
                  "Keep it to 5 hashtags or fewer."],
        "shorts": [f"Pick {cover} as the cover, or upload thumbnail.jpg if your account offers custom thumbnails.",
                   "Vertical and up to 3 minutes counts as a Short.",
                   *(["Over 1 minute: a Short with a Content ID music claim is blocked worldwide. Check the music."]
                     if seconds > 60 else [])],
    }.get(platform, [])


def post_markdown(post: Post, fitted: list, report: Report, cover_at: float, seconds: float) -> str:
    lines = [f"# {post.title or 'Untitled video'}", ""]
    if report.verdict not in ("pass", "warn"):
        failed = ", ".join(report.ids("fail", "error")) or "nothing could be checked"
        lines += [f"> **NOT READY TO POST.** The quality checks did not pass: {failed}. See report.md.", ""]
    missing = [name for name, value in (("a title", post.title), ("a caption", post.caption),
                                        ("hashtags", any(f.hashtags for f in fitted))) if not value]
    if missing:
        lines += [f"**Still to write:** {', '.join(missing)}.", ""]
    lines += ["## AI disclosure", "", _disclosure(post.ai_generated, post.ai_unread), "",
              "## Title", "", _block(post.title) if post.title else "No title was given.", "",
              "## What to say", ""]
    if post.say_from == "screen":
        lines += ["The words on screen, in order (your voice-over, if you narrate it):", ""]
    lines += [_block(post.say) if post.say else "No script was given.", ""]
    for item in fitted:
        lines += [f"## {NAMES.get(item.platform, item.platform.title())}", ""]
        if item.title:
            lines += ["Title:", "", _block(item.title), ""]
        lines += ["Caption:", "", _block(item.text) if item.text else "Nothing to paste yet.", ""]
        lines += [f"- {note}" for note in _posting_notes(item.platform, seconds, cover_at)]
        lines += [f"- Kit: {note}" for note in item.notes]
        lines.append("")
    lines += ["## Before and after posting", "",
              "- Watch it once with sound on, on a phone.",
              "- Post only footage and music you have the right to use; add your own take, not a repost.",
              "- There is no official best time to post. Compare each post with your own analytics.", "",
              "## Credits", ""]
    if post.credits:
        lines += [*(f"- {line}" for line in post.credits), "",
                  "Put a credit in the caption where the license asks for it."]
    else:
        lines.append("None recorded. Check where the footage and music came from before posting.")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- the folder
def slug(text: str, limit: int = 60) -> str:
    """Lowercase words joined by "-", safe as a file name, at most `limit` bytes."""
    kept = "".join(c if unicodedata.category(c)[0] in "LMN" else " "
                   for c in unicodedata.normalize("NFC", text).lower())
    result = "-".join(kept.split()).encode("utf-8")[:limit]
    return result.decode("utf-8", "ignore").strip("-")


def _copy_video(media: Media, dest: Path) -> None:
    if media.path.suffix.lower() in (".mp4", ".m4v"):
        shutil.copyfile(media.path, dest)
        return
    picture = ["copy"] if media.video.codec == "h264" else ["libx264", "-crf", "18", "-pix_fmt", "yuv420p"]
    sound = "copy" if media.audio and media.audio.codec == "aac" else "aac"
    media._decode(["-i", str(media.path), "-map", "0:v:0", "-map", "0:a:0?", "-c:v", *picture, "-c:a", sound,
                   "-movflags", "+faststart", str(dest)])


def _claim(staging: Path, out: Path, name: str) -> Path:
    number = 1
    while True:
        folder = out / (name if number == 1 else f"{name}-{number}")
        if not folder.exists():
            try:
                staging.rename(folder)
                return folder
            except OSError:
                if not folder.exists():
                    raise
        number += 1


@dataclass
class Kit:
    folder: Path
    report: Report
    post: Post
    notes: list

    @property
    def ready(self) -> bool:
        return self.report.verdict in ("pass", "warn")


def build(video: Path, out: Path, *, platform: str = "default", given: dict | None = None,
          day: date | None = None, thumb_at: float | None = None) -> Kit:
    """Write the kit for `video` under `out`. The video itself is not changed. A folder appears only when it is
    complete. `platform` is the one the quality checks run for; the post text covers every platform."""
    source = Media(video, platform)
    if source.video is None:
        raise ValueError(f"{source.path.name} has no video stream")
    meta = source.meta
    post = read_post(meta, source.path.parent, given)
    name = "-".join([(day or date.today()).isoformat(), slug(post.format, 40) or "video",
                     slug(post.title) or slug(source.path.stem) or "untitled"])
    out.mkdir(parents=True, exist_ok=True)
    staging = out / f".kit-{uuid.uuid4().hex}"
    staging.mkdir()
    try:
        target = staging / "video.mp4"
        _copy_video(source, target)
        known = {"title": post.title, "caption": post.caption, "hashtags": post.hashtags, "format": post.format,
                 "ai_generated": post.ai_generated, "credits": post.credit_records, **post.carried}
        if post.ai_unread and not post.ai_generated:
            known = _unvouched(known)             # an unchecked "no" must not travel on as a plain one,
            plan = known.get("timeline")          # not in the plan's meta either: a later kit reads it
            if isinstance(plan, dict) and isinstance(plan.get("meta"), dict):
                known["timeline"] = {**plan, "meta": _unvouched(plan["meta"])}
        if post.say_from == "script":
            known["say"] = post.say
        known = {k: v for k, v in known.items() if v not in _EMPTY}
        if post.ai_generated and "ai_disclosure" not in meta:
            known["ai_disclosure"] = True         # post.md says to turn the AI label on
        (staging / "video.meta.json").write_text(json.dumps(known, indent=1, ensure_ascii=False), encoding="utf-8")
        # the compliance checks see only what is written, so their answers hold for the kit's video
        seen = {**{k: v for k, v in meta.items() if k not in compliance.META_KEYS}, **known}
        media = Media(target, platform, seen)
        report = run_checks(media)
        limits = "compliance.post_limits"         # judged on the text that will be posted, not the whole of it
        if limits in report.results:
            shown = fit(post, platform)
            posted = {**seen, "title": shown.title, "caption": shown.text}
            if "hashtags" in posted:
                posted["hashtags"] = []           # they are in the caption now
            report.results[limits] = run_checks(Media(target, platform, posted), only=[limits]).results[limits]
        report.path = "video.mp4"                 # the folder travels; this computer's paths stay here
        at, why, changed = thumbnail(media, staging / "thumbnail.jpg", post.title, thumb_at)
        contact_sheet(media, staging / "contact_sheet.jpg")
        fitted = [fit(post, p) for p in platforms.names() if p != "default"]

        notes = list(post.notes)
        notes.append(f"SKIPPED title on the thumbnail: {why}" if why else "title drawn on the thumbnail")
        notes += changed
        notes += [f"{NAMES.get(f.platform, f.platform)}: {note}" for f in fitted for note in f.notes]
        if post.ai_generated is None:
            notes.append("AI disclosure is unknown")
        if not post.credits:
            notes.append("no credits or licenses recorded")
        (staging / "post.md").write_text(post_markdown(post, fitted, report, at, media.duration), encoding="utf-8")
        (staging / "report.md").write_text(
            report.to_markdown() + "\n## The kit\n\n" + "".join(f"- {note}\n" for note in notes), encoding="utf-8")
        folder = _claim(staging, out, name)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return Kit(folder, report, post, notes)

"""Your own analytics exports, joined to the post kits you made and ranked against the account's own numbers.

    python shorts.py analytics export.csv [...] --kits outbox        (shorts/commands/analytics.py)

Exports   CSV files downloaded by hand from TikTok Studio, YouTube Studio or Meta Business Suite (column names as
          in docs/research/platforms.md section 6). Nothing is fetched. Headers are matched by alias, in English;
          a column that is not known is reported, never guessed at (`--column` names one). A value that cannot be
          read is reported and left out. Slashed dates are read as month/day/year unless one in the same file can
          only be day/month/year. A daily overview (one row per day, not per video) is left out, and so is an export with
          a `Date` column that repeats a video over several dates.
Join      A row is a kit's when its title or caption is the kit's (whole, or cut short, or with more added after
          it) and it was not published before the kit was made. Among several, the day recorded by
          `shorts.py delivered add` decides; if that does not, the row stays unjoined (`--link` says which).
Ranking   Per platform, two numbers per video: retention (average percentage viewed, else average watch time over
          the video's length) and shares per view. Each becomes a percentile among the account's own videos in the
          exports; the score is the mean of the percentiles a video has. Nobody publishes benchmarks, so none is used.
          A YouTube video known to be longer than a Short (SHORT_MAX seconds) is not ranked among the Shorts.

MIN_VIEWS, MIN_VIDEOS, CUT_TEXT and SLACK_DAYS are guesses, not platform rules. The first two have options.
"""
from __future__ import annotations

import csv
import io
import json
import re
import statistics
import unicodedata
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

from shorts import originality, postkit
from shorts.assets import sha256
from shorts.media import Media

PLATFORMS = ("tiktok", "shorts", "reels")
MIN_VIEWS = 100          # below this a share rate or a retention figure is mostly chance
MIN_VIDEOS = 5           # fewer values than this give no percentile
CUT_TEXT = 25            # characters: the shortest beginning that may stand for a whole title or caption
SLACK_DAYS = 1           # time zones: an export's day may differ from the local one by this much
SHORT_MAX = 180          # seconds: a longer YouTube video is not a Short

ALIASES = {
    "id": ("content", "post id", "video id", "media id", "id"),
    "link": ("video link", "permalink", "link", "url"),
    "title": ("video title", "video name", "title"),
    "caption": ("description", "caption"),
    "published": ("video publish time", "publish time", "published", "post time", "posted time", "date posted",
                  "timestamp"),
    "duration": ("duration", "video duration", "duration (s)", "duration (sec)", "duration (seconds)"),
    "views": ("views", "video views", "total views", "total video views"),
    "engaged_views": ("engaged views",),
    "reach": ("reach", "accounts reached"),
    "likes": ("likes", "total likes"),
    "comments": ("comments", "total comments", "comments added"),
    "shares": ("shares", "total shares"),
    "saves": ("saves", "saved", "add to favorites", "favorites"),
    "follows": ("follows", "new followers", "subscribers"),
    "avg_watch": ("average view duration", "avg watch time", "average watch time", "avg. watch time",
                  "ig_reels_avg_watch_time"),
    "avg_percent": ("average percentage viewed (%)", "average percentage viewed"),
    "total_watch": ("total play time", "total watch time", "watch time (hours)", "ig_reels_video_view_total_time"),
    "impressions": ("impressions", "thumbnail impressions"),
    "click_rate": ("impressions click-through rate (%)", "thumbnail click-through rate (%)"),
    "skip_rate": ("reels_skip_rate",),
    "interactions": ("total_interactions",),
    "day": ("date",),
}
FIELDS = tuple(ALIASES)
_COUNTS = ("views", "engaged_views", "reach", "likes", "comments", "shares", "saves", "impressions", "interactions")
_PERCENTS = ("avg_percent", "click_rate", "skip_rate")
_TIMES = ("duration", "avg_watch")
_MILLISECONDS = ("ig_reels_avg_watch_time",)          # the Instagram API counts these in milliseconds
_MARKS = {                                            # column names that give a platform away
    "shorts": {"content", "video publish time", "average view duration", "average percentage viewed (%)",
               "average percentage viewed", "engaged views", "thumbnail impressions",
               "impressions click-through rate (%)"},
    "tiktok": {"video title", "video name", "video link", "total play time", "avg watch time", "new followers",
               "total views", "total likes", "total shares", "total comments"},
    "reels": {"description", "permalink", "reach", "saves", "saved", "follows", "ig_reels_avg_watch_time",
              "ig_reels_video_view_total_time", "reels_skip_rate"},
}
_HOSTS = {"tiktok.com": "tiktok", "instagram.com": "reels", "youtube.com": "shorts", "youtu.be": "shorts"}
_NOTHING = ("", "-", "--", "n/a", "na", "none", "null", "—")


def header_key(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).replace("\ufeff", "").split()).casefold()


# --------------------------------------------------------------------------- values
def number(text: str) -> float:
    """"1,234", "45.3%", "1.2K". A comma that does not group thousands is not guessed at."""
    word = text.strip().rstrip("%").strip()
    scale = 1
    if word[-1:].lower() in ("k", "m", "b"):
        scale, word = {"k": 1e3, "m": 1e6, "b": 1e9}[word[-1].lower()], word[:-1].strip()
    if re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", word):
        word = word.replace(",", "")
    if not re.fullmatch(r"-?(\d+(\.\d*)?|\.\d+)", word):
        raise ValueError(text)
    return float(word) * scale


def seconds(text: str) -> float:
    """"83", "8.5s", "1:23", "0:01:23", "1h 2m 3s"."""
    word = text.strip().lower()
    if re.fullmatch(r"\d+(:\d{1,2}){1,2}(\.\d+)?", word):
        total = 0.0
        for part in word.split(":"):
            total = total * 60 + float(part)
        return total
    parts = re.fullmatch(r"(?:(\d+)\s*h)?\s*(?:(\d+)\s*m(?:in)?)?\s*(?:(\d+(?:\.\d+)?)\s*s(?:ec)?)?", word)
    if word and parts and any(parts.groups()):
        hours, minutes, secs = (float(p or 0) for p in parts.groups())
        return hours * 3600 + minutes * 60 + secs
    value = number(word)
    if value < 0 or word.endswith("%"):
        raise ValueError(text)
    return value


def day_of(text: str, day_first: bool = False) -> date:
    word = " ".join(text.split())
    iso = re.match(r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})(?!\d)", word)
    if iso:
        return date(*map(int, iso.groups()))
    slashed = re.match(r"(\d{1,2})/(\d{1,2})/(\d{4})(?!\d)", word)
    if slashed:
        first, second, year = map(int, slashed.groups())
        return date(year, second, first) if day_first else date(year, first, second)
    named = re.match(r"([A-Za-z]{3,9}\.? \d{1,2},? \d{4}|\d{1,2} [A-Za-z]{3,9}\.?,? \d{4})", word)
    if named:
        plain = named.group(1).replace(",", "").replace(".", "")
        for form in ("%b %d %Y", "%B %d %Y", "%d %b %Y", "%d %B %Y"):
            try:
                return datetime.strptime(plain, form).date()
            except ValueError:
                pass
    raise ValueError(text)


def _day_first(values: list[str]) -> bool:
    pairs = [m.groups() for v in values if (m := re.match(r"\s*(\d{1,2})/(\d{1,2})/\d{4}", v))]
    return any(int(a) > 12 for a, _ in pairs) and not any(int(b) > 12 for _, b in pairs)


# --------------------------------------------------------------------------- the exports
@dataclass
class Video:
    platform: str
    source: str                                   # the export it came from
    values: dict = field(default_factory=dict)    # field -> str, date or float; only what was read
    # filled by join() and rank()
    kit: "Kit | None" = None
    joined_by: str = ""
    join_note: str = ""
    retention: float | None = None                # percent
    share_rate: float | None = None               # shares per 1000 views
    percentiles: dict = field(default_factory=dict)
    score: float | None = None
    why_not: str = ""

    def get(self, name: str):
        return self.values.get(name)

    @property
    def label(self) -> str:
        text = self.get("title") or self.get("caption") or self.get("id") or self.get("link") or "(untitled)"
        text = " ".join(str(text).split())
        return text if len(text) <= 60 else text[:59] + "…"


@dataclass
class Export:
    path: Path
    platform: str | None                          # None only for a left-out file that does not tell
    videos: list
    unknown: list                                 # column names that were not understood
    notes: list


def _rows(path: Path) -> list[list[str]]:
    data = path.read_bytes()
    if data[:2] == b"PK":
        raise ValueError(f"{path.name} is a spreadsheet, not a CSV file: save it as CSV and give that")
    encoding = "utf-16" if data[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
    try:
        text = data.decode(encoding)
    except UnicodeError as error:
        raise ValueError(f"{path.name} is not UTF-8 or UTF-16 text: save it again as CSV UTF-8") from error
    head = next((line for line in text.splitlines() if line.strip()), "")
    delimiter = max(",\t;", key=head.count)
    try:
        rows = [row for row in csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
                if any(cell.strip() for cell in row)]
    except csv.Error as error:
        raise ValueError(f"{path.name} could not be read as CSV ({error})") from error
    if not rows:
        raise ValueError(f"{path.name} is empty")
    return rows


def _platform(headers: list[str], rows: list[list[str]], links: list[int]) -> str | None:
    hosts = set()
    for row in rows:
        for i in links:
            found = re.match(r"\s*(?:https?://)?(?:[\w-]+\.)*?(tiktok\.com|instagram\.com|youtube\.com|youtu\.be)/",
                             row[i] if i < len(row) else "")
            if found:
                hosts.add(_HOSTS[found.group(1)])
    if len(hosts) == 1:
        return hosts.pop()
    marks = {name: len(known.intersection(headers)) for name, known in _MARKS.items()}
    best = max(marks, key=marks.get)
    return best if marks[best] and list(marks.values()).count(marks[best]) == 1 else None


def read_export(path: str | Path, platform: str | None = None, columns: dict | None = None) -> Export:
    """One CSV export. `columns` maps a header to one of FIELDS and wins over the aliases."""
    path = Path(path)
    rows = _rows(path)
    names, rows = [name.strip() for name in rows[0]], rows[1:]
    headers = [header_key(name) for name in names]
    chosen = {header_key(name): value for name, value in (columns or {}).items()}
    known = {alias: name for name, aliases in ALIASES.items() for alias in aliases}
    where: dict[str, list[int]] = {}
    unknown = []
    for i, header in enumerate(headers):
        name = chosen.get(header) or known.get(header)
        if name:
            where.setdefault(name, []).insert(0 if header in chosen else len(where.get(name, [])), i)
        elif header:
            unknown.append(names[i])
    platform = platform or _platform(headers, rows, where.get("link", []))
    unsure = f"cannot tell which platform {path.name} is from: say --platform {'|'.join(PLATFORMS)}"
    export = Export(path, platform, [], unknown, [])
    if not any(name in where for name in ("id", "link", "title", "caption")):
        if not platform and "day" not in where:
            raise ValueError(unsure)
        export.notes.append("left out: no column names a video (a daily overview is not a per-video export)")
        return export

    day_first = _day_first([row[i] for row in rows for i in where.get("published", []) if i < len(row)])
    unread: dict[int, list[str]] = {}
    for row in rows:
        if any(cell.strip().casefold() in ("total", "totals") for cell in row[:1]):
            continue                                            # the sum line of YouTube Studio
        video = Video(platform, path.name)
        for name, indexes in where.items():
            for i in indexes:
                text = row[i].strip() if i < len(row) else ""
                if text.casefold() in _NOTHING:
                    continue
                try:
                    if name in _COUNTS:
                        value = number(text)
                        if value < 0:
                            raise ValueError(text)
                    elif name in _PERCENTS or name == "follows":
                        value = number(text)
                    elif name in _TIMES:
                        value = seconds(text)
                        if headers[i] in _MILLISECONDS or headers[i].endswith("(ms)"):
                            value /= 1000
                    elif name == "published":
                        value = day_of(text, day_first)
                    else:
                        value = text                            # total_watch comes in too many units to use
                except ValueError:
                    unread.setdefault(i, []).append(text)
                    continue
                video.values[name] = value
                break
        if any(video.get(name) for name in ("id", "link", "title", "caption")):
            export.videos.append(video)
    if _per_day(export.videos):
        export.videos = []
        export.notes.append("left out: a video is on several dates (a daily overview is not a per-video export)")
        return export
    if not platform:
        raise ValueError(unsure)
    export.notes += [f"{len(found)} value(s) in {names[i]!r} could not be read and were left out "
                     f"(first: {found[0][:40]!r})" for i, found in sorted(unread.items())]
    if not export.videos:
        export.notes.append("no video rows")
    return export


def _per_day(videos: list[Video]) -> bool:
    """Is one video on rows of different `Date`s: a row per video per day, not per video?"""
    days: dict = {}
    for video in videos:
        key = video.get("id") or video.get("link") or video.get("title")
        if key and video.get("day"):
            days.setdefault(key, set()).add(video.get("day"))
    return any(len(found) > 1 for found in days.values())


def merge(exports: list[Export]) -> list[Video]:
    """One entry per video when exports overlap; a later file's values win. Rows of one file are never folded."""
    merged: dict = {}
    for export in exports:
        seen: dict = {}
        for video in export.videos:
            key = video.get("id") or video.get("link") or (video.get("title"), video.get("caption"),
                                                           video.get("published"))
            seen[key] = seen.get(key, 0) + 1
            full = (video.platform, key, seen[key])
            if full in merged:
                merged[full].values.update(video.values)
                merged[full].source = video.source
            else:
                merged[full] = video
    return list(merged.values())


# --------------------------------------------------------------------------- the kits
@dataclass
class Kit:
    folder: Path
    format: str
    made: date | None
    delivered: date | None
    texts: dict                   # platform -> the titles and captions it may have been posted with

    @property
    def name(self) -> str:
        return self.folder.name


def _plain(text: str) -> str:
    text = " ".join(unicodedata.normalize("NFKC", str(text)).split()).casefold()
    return re.sub(r"(\s*(\.\.\.|…))+$", "", text)


def load_kits(folders: list[Path]) -> tuple[list[Kit], list[str]]:
    """The post kits that are, or lie directly in, `folders`, and what could not be read."""
    history = originality.load()                      # raises rather than pretend nothing was delivered
    found, notes = {}, []
    for folder in folders:
        if not folder.is_dir():
            notes.append(f"no kit folder at {folder}")
            continue
        for kit in (folder, *sorted(folder.iterdir())):
            if (kit / "post.md").is_file() and (kit / "video.mp4").is_file():
                found.setdefault(kit.resolve(), None)
    kits = []
    for folder in found:
        video = folder / "video.mp4"
        try:
            meta = json.loads((folder / "video.meta.json").read_text(encoding="utf-8"))
            post = postkit.read_post(meta, folder)
            texts = {}
            for platform in PLATFORMS:
                fitted = postkit.fit(post, platform)
                texts[platform] = {_plain(t) for t in (post.title, post.caption, fitted.title, fitted.text)} - {""}
            digest = sha256(video) if history else None
        except (OSError, ValueError) as error:
            notes.append(f"kit {folder.name} left out: it could not be read ({type(error).__name__})")
            continue
        stamp = re.match(r"\d{4}-\d{2}-\d{2}", folder.name)
        try:
            made = date.fromisoformat(stamp.group(0)) if stamp else None
        except ValueError:
            made = None
        days = [p.date for p in history if p.sha256 == digest or str(video) in p.paths]
        kits.append(Kit(folder, post.format, made, date.fromisoformat(min(days)) if days else None, texts))
    return kits, notes


def _closeness(video: Video, kit: Kit) -> int:
    """2: a title or caption is the same; 1: one begins the other; 0: neither."""
    best = 0
    for text in (_plain(video.get(name) or "") for name in ("title", "caption")):
        for other in kit.texts[video.platform]:
            if text and text == other:
                return 2
            short, long = sorted((text, other), key=len)
            if len(short) >= CUT_TEXT and long.startswith(short):
                best = 1
    return best


def _on_the_day(video: Video, kit: Kit) -> bool:
    day = video.get("published")
    return bool(day and kit.delivered and abs((day - kit.delivered).days) <= SLACK_DAYS)


def join(videos: list[Video], kits: list[Kit], links: dict | None = None) -> list[str]:
    """Set `kit` on the videos that can be told apart. `links` maps a video's id or link to a kit folder's name.
    Returns what was wrong with `links`."""
    by_name = {kit.name: kit for kit in kits}
    notes, used = [], set()
    for key, name in (links or {}).items():
        hit = [v for v in videos if key in (v.get("id"), v.get("link"))]
        if not hit or name not in by_name:
            notes.append(f"--link {key}={name}: there is no such {'video' if not hit else 'kit'}")
            continue
        for video in hit:
            video.kit, video.joined_by = by_name[name], "--link"
            used.add((video.platform, name))

    claims: dict = {}                                 # (platform, kit) -> [(strength, video)]
    for video in videos:
        if video.kit:
            continue
        day = video.get("published")
        candidates = [(c, kit) for kit in kits
                      if (video.platform, kit.name) not in used and (c := _closeness(video, kit))
                      and not (day and kit.made and (kit.made - day).days > SLACK_DAYS)]
        if candidates:
            best = max(c for c, _ in candidates)
            top = [kit for c, kit in candidates if c == best]
            if len(top) > 1:
                top = [kit for kit in top if _on_the_day(video, kit)] or top
            if len(top) == 1:
                claims.setdefault((video.platform, top[0].name), []).append((best, video))
            else:
                video.join_note = f"{len(top)} kits have these words: " + ", ".join(k.name for k in top)
    for (_, name), found in claims.items():
        kit = by_name[name]
        best = max(c for c, _ in found)
        top = [v for c, v in found if c == best]
        if len(top) > 1:
            top = [v for v in top if _on_the_day(v, kit)] or top
        for _, video in found:
            if len(top) == 1 and video is top[0]:
                video.kit = kit
                video.joined_by = "same words" if best == 2 else "same beginning"
            else:
                video.join_note = f"more than one video has the words of kit {name}"
    return notes


# --------------------------------------------------------------------------- the ranking
def _length(video: Video, cache: dict) -> float | None:
    if video.get("duration"):
        return video.get("duration")
    if not video.kit:
        return None
    path = video.kit.folder / "video.mp4"
    if path not in cache:
        try:
            cache[path] = Media(path).duration or None
        except (OSError, RuntimeError, ValueError):
            cache[path] = None
    return cache[path]


def percentile(value: float, values: list[float]) -> float:
    """Where `value` stands among `values` (itself one of them), 0-100; equal values share the middle."""
    below = sum(v < value for v in values)
    equal = sum(v == value for v in values)
    return 100.0 * (below + equal / 2) / len(values)


def rank(videos: list[Video], min_views: int = MIN_VIEWS, min_videos: int = MIN_VIDEOS) -> None:
    """Fill in `retention`, `share_rate`, `percentiles` and `score`, or `why_not`. Each platform is its own account."""
    cache: dict = {}
    for video in videos:
        views = video.get("views")
        if video.platform == "shorts" and (_length(video, cache) or 0) > SHORT_MAX:
            video.why_not = "longer than a Short"
            continue
        if not views:
            video.why_not = "no view count"
            continue
        if views < min_views:
            video.why_not = f"{views:g} views, fewer than {min_views}"
            continue
        if video.get("avg_percent") is not None:
            video.retention = video.get("avg_percent")
        elif video.get("avg_watch") is not None and (length := _length(video, cache)):
            video.retention = 100.0 * video.get("avg_watch") / length
        if video.get("shares") is not None:
            video.share_rate = 1000.0 * video.get("shares") / views
    for platform in PLATFORMS:
        own = [v for v in videos if v.platform == platform and not v.why_not]
        for metric in ("retention", "share_rate"):
            values = [getattr(v, metric) for v in own if getattr(v, metric) is not None]
            if len(values) < max(min_videos, 1):
                continue
            for video in own:
                if getattr(video, metric) is not None:
                    video.percentiles[metric] = percentile(getattr(video, metric), values)
        for video in own:
            if video.percentiles:
                video.score = statistics.fmean(video.percentiles.values())
            elif video.retention is None and video.share_rate is None:
                video.why_not = "neither retention nor shares are known (skipped)"
            else:
                video.why_not = f"fewer than {min_videos} videos to compare with (skipped)"


# --------------------------------------------------------------------------- the report
def _cell(value) -> str:
    return " ".join(str(value).split()).replace("|", "\\|")


def _figure(video: Video, metric: str, form: str) -> str:
    value = getattr(video, metric)
    if value is None:
        return "skipped"
    place = video.percentiles.get(metric)
    return form.format(value) + (f" (p{place:.0f})" if place is not None else " (not compared)")


def ranked(videos: list[Video], platform: str) -> list[Video]:
    return sorted((v for v in videos if v.platform == platform and v.score is not None),
                  key=lambda v: (-v.score, -len(v.percentiles), -v.get("views")))


def report(exports: list[Export], videos: list[Video], notes: list[str]) -> str:
    lines = ["# What your posts did", "",
             "Percentiles (p0-p100) are among your own videos on the same platform. The score is the mean of the "
             "percentiles known for a video; a video with one of the two is ranked on that one.", "",
             "## Files read", ""]
    for export in exports:
        lines.append(f"- {export.path.name}: {export.platform or 'unknown platform'}, {len(export.videos)} video row(s)")
        if export.unknown:
            lines.append(f"  - unknown columns, not used: {', '.join(map(_cell, export.unknown))}")
        lines += [f"  - {note}" for note in export.notes]
    lines += [f"- {note}" for note in notes]
    for platform in PLATFORMS:
        own = [v for v in videos if v.platform == platform]
        if not own:
            continue
        best = ranked(videos, platform)
        lines += ["", f"## {postkit.NAMES[platform]}", ""]
        if best:
            lines += ["| # | score | retention | shares per 1000 views | views | published | video | kit |",
                      "|---|---|---|---|---|---|---|---|"]
            lines += [f"| {i} | {v.score:.0f} | {_figure(v, 'retention', '{:.0f}%')} | "
                      f"{_figure(v, 'share_rate', '{:.1f}')} | {v.get('views'):.0f} | {v.get('published') or '?'} | "
                      f"{_cell(v.label)} | {_cell(v.kit.name) if v.kit else '-'} |" for i, v in enumerate(best, 1)]
        else:
            lines.append("Nothing could be ranked.")
        formats: dict = {}
        for video in best:
            if video.kit and video.kit.format:
                formats.setdefault(video.kit.format, []).append(video.score)
        if formats:
            lines += ["", "By format (median score of the ranked videos joined to a kit):", ""]
            lines += [f"- {_cell(name)}: {statistics.median(scores):.0f} from {len(scores)} video(s)"
                      for name, scores in sorted(formats.items(), key=lambda kv: -statistics.median(kv[1]))]
        left = [v for v in own if v.score is None]
        if left:
            lines += ["", "Not ranked:", ""] + [f"- {_cell(v.label)}: {v.why_not}" for v in left]
        unsure = [v for v in own if v.join_note]
        if unsure:
            lines += ["", "Not joined to a kit, to avoid guessing (--link ID_OR_LINK=KIT says which):", ""]
            lines += [f"- {_cell(v.label)} [{_cell(v.get('id') or v.get('link') or 'no id')}]: {v.join_note}"
                      for v in unsure]
        lines += ["", f"{sum(v.kit is not None for v in own)} of {len(own)} video(s) joined to a kit."]
    return "\n".join(lines) + "\n"


def to_dict(exports: list[Export], videos: list[Video], notes: list[str]) -> dict:
    return {
        "files": [{"name": e.path.name, "platform": e.platform, "rows": len(e.videos), "unknown_columns": e.unknown,
                   "notes": e.notes} for e in exports],
        "notes": notes,
        "videos": [{"platform": v.platform, "source": v.source,
                    "values": {k: x.isoformat() if isinstance(x, date) else x for k, x in v.values.items()},
                    "kit": v.kit.name if v.kit else None, "format": v.kit.format if v.kit else None,
                    "joined_by": v.joined_by or None, "retention": v.retention, "shares_per_1000_views": v.share_rate,
                    "percentiles": v.percentiles, "score": v.score, "not_ranked": v.why_not or None}
                   for v in videos],
    }

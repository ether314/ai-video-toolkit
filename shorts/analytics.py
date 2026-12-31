"""Your own analytics exports, read from CSV files you downloaded. Nothing is fetched or uploaded.

    export = read_export(path)              # one file -> Export (posts, columns not read, problems)
    posts, repeats = merge(export.posts)    # the same post in two exports is one post

Which files (docs/research/platforms.md section 6): YouTube Studio "Table data.csv", TikTok Studio's Content export,
Meta Business Suite's content export and rows from the Instagram insights API. Headers are matched by the aliases in
FIELDS, in English. Every column that is not read is named. A file without a post column (title, caption, link or
ID), without a metric column, or with one row per day is refused. XLSX is not read: save it as CSV.

A value that cannot be read is left empty and named, never taken as zero. A numeric date such as 03/04/2026 is read
month first unless another date of the same file shows the day comes first, and that reading is noted. The export
headers come from third-party descriptions, not from real samples: they are guesses to confirm.
"""
from __future__ import annotations

import csv
import io
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from urllib.parse import urlsplit

PLATFORMS = ("tiktok", "youtube", "instagram", "facebook")

# field -> the headers it is read from, the preferred one first
FIELDS = {
    "id": ("content", "video id", "post id", "media id", "ig id", "id"),
    "title": ("video title", "video name", "post title", "title"),
    "description": ("description", "caption", "post caption"),
    "link": ("permalink", "video link", "post link", "video url", "url", "link"),
    "published": ("video publish time", "publish time", "date posted", "post time", "publish date", "post date",
                  "published", "posted", "timestamp"),
    "duration": ("duration", "duration (sec)", "duration (seconds)", "duration (s)", "video duration"),
    "views": ("views", "video views", "total views", "plays"),
    "reach": ("reach", "accounts reached"),
    "shares": ("shares",),
    "likes": ("likes",),
    "comments": ("comments", "comments added"),
    "saves": ("saves", "saved"),
    "follows": ("follows", "new followers"),
    "percent_viewed": ("average percentage viewed (%)", "average percentage viewed"),
    "avg_watch": ("average view duration", "average watch time", "avg watch time", "avg. watch time",
                  "average time watched", "average watch time (sec)", "avg watch time (s)",
                  "average watch time (ms)", "ig reels avg watch time"),
}
_MILLISECONDS = ("average watch time (ms)", "ig reels avg watch time")
_COUNTS = ("views", "reach", "shares", "likes", "comments", "saves", "follows")
_BLANK = ("", "-", "--", "n/a", "na", "null", "none")
_MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
           "november", "december")
_HOSTS = {"tiktok.com": "tiktok", "instagram.com": "instagram", "youtube.com": "youtube", "youtu.be": "youtube",
          "facebook.com": "facebook", "fb.watch": "facebook"}


@dataclass
class Item:
    """One post as its export tells it. None means the export did not say, or said something unreadable."""
    platform: str                          # one of PLATFORMS, or "unknown (<file>)"
    source: str                            # the export's file name
    row: int                               # line of the header is 1
    id: str = ""
    title: str = ""
    description: str = ""
    link: str = ""
    published: date | None = None
    published_text: str = ""
    duration: float | None = None          # seconds
    views: int | None = None
    reach: int | None = None
    shares: int | None = None
    likes: int | None = None
    comments: int | None = None
    saves: int | None = None
    follows: int | None = None
    percent_viewed: float | None = None    # 0.5 is half the video; over 1 when it was replayed
    avg_watch: float | None = None         # seconds
    shares_per_view: float | None = None   # both taken from one row, so from one moment
    shares_per_reach: float | None = None

    @property
    def label(self) -> str:
        words = " ".join((self.title or self.description).split())
        return words or self.link or self.id or f"{self.source} row {self.row}"


@dataclass
class Export:
    path: Path
    platform: str
    posts: list
    not_read: list                                      # column headers, as written
    problems: list = field(default_factory=list)        # something was lost
    notes: list = field(default_factory=list)           # how it was read


def _header(name: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", name).replace("_", " ").casefold().split())


def parse_count(text: str) -> int | None:
    """A whole number, with or without comma thousands separators. ValueError for anything else."""
    if re.fullmatch(r"\d+(\.0+)?|\d{1,3}(,\d{3})+", text):
        return int(float(text.replace(",", "")))
    raise ValueError(text)


def parse_seconds(text: str) -> float:
    """"1:02:03", "0:23", "12.5", "12.5s" or "1m 5s"."""
    if re.fullmatch(r"(\d+:)?\d+:\d{1,2}(\.\d+)?", text):
        total = 0.0
        for part in text.split(":"):
            total = total * 60 + float(part)
        return total
    if re.fullmatch(r"\d+(\.\d+)?", text):
        return float(text)
    found = re.fullmatch(r"(?:(\d+)\s*h)?\s*(?:(\d+)\s*m)?\s*(?:(\d+(?:\.\d+)?)\s*s)?", text.lower())
    if found and any(found.groups()):
        hours, minutes, seconds = (float(part or 0) for part in found.groups())
        return hours * 3600 + minutes * 60 + seconds
    raise ValueError(text)


def parse_percent(text: str) -> float:
    found = re.fullmatch(r"(\d+(?:\.\d+)?)\s*%?", text)
    if not found:
        raise ValueError(text)
    return float(found.group(1)) / 100


def _month(word: str) -> int:
    word = word.lower().rstrip(".")
    for number, name in enumerate(_MONTHS, 1):
        if len(word) >= 3 and name.startswith(word):
            return number
    if word == "sept":
        return 9
    raise ValueError(word)


_NUMERIC = re.compile(r"(\d{1,2})[/.](\d{1,2})[/.](\d{4})(?!\d)")


def parse_date(text: str, day_first: bool = False) -> date:
    """The calendar day of an ISO stamp, "Dec 1, 2026", "1 December 2026" or "12/01/2026". ValueError otherwise."""
    if found := re.match(r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})(?!\d)", text):
        year, month, day = map(int, found.groups())
    elif found := re.match(r"([A-Za-z]+\.?) (\d{1,2}),? (\d{4})(?!\d)", text):
        month, day, year = _month(found.group(1)), int(found.group(2)), int(found.group(3))
    elif found := re.match(r"(\d{1,2}) ([A-Za-z]+\.?),? (\d{4})(?!\d)", text):
        day, month, year = int(found.group(1)), _month(found.group(2)), int(found.group(3))
    elif found := _NUMERIC.match(text):
        first, second, year = map(int, found.groups())
        day, month = (first, second) if day_first else (second, first)
    else:
        raise ValueError(text)
    return date(year, month, day)


def _day_order(values: list, notes: list, problems: list) -> bool:
    """Whether the numeric dates of one file are written day first."""
    pairs = [(int(f.group(1)), int(f.group(2))) for value in values if (f := _NUMERIC.match(value))]
    day_first = any(a > 12 for a, _ in pairs)
    month_first = any(b > 12 for _, b in pairs)
    if day_first and month_first:
        problems.append("the numeric dates mix day-first and month-first: those that do not fit month-first are "
                        "not read, and the others may be wrong")
        return False
    if pairs and not day_first and not month_first:
        notes.append("numeric dates such as 03/04 were read month first (nothing in the file shows the order)")
    return day_first


def _text_of(path: Path) -> str:
    data = path.read_bytes()
    if data.startswith(b"PK"):
        raise ValueError("this is an XLSX or ZIP file, not CSV: open it and save it as CSV")
    try:
        text = data.decode("utf-16" if data[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig")
    except UnicodeError as error:
        raise ValueError("not UTF-8 or UTF-16 text: save it as CSV UTF-8") from error
    if "\0" in text:
        raise ValueError("this is not a text file")
    if not text.strip():
        raise ValueError("the file is empty")
    return text


def _rows(text: str) -> list:
    head = text.lstrip().split("\n", 1)[0]
    delimiter = max(",;\t", key=head.count)
    try:
        return [row for row in csv.reader(io.StringIO(text.lstrip(), newline=""), delimiter=delimiter, strict=True)
                if any(cell.strip() for cell in row)]
    except csv.Error as error:
        raise ValueError(f"damaged CSV ({error})") from error


def _columns(headers: list) -> dict:
    """field -> the column it is read from."""
    names = [_header(h) for h in headers]
    return {key: next(names.index(alias) for alias in aliases if alias in names)
            for key, aliases in FIELDS.items() if any(alias in names for alias in aliases)}


def _link_platform(link: str) -> str:
    try:
        host = (urlsplit(link if "//" in link else "//" + link).hostname or "").lower()
    except ValueError:
        return ""
    return next((name for suffix, name in _HOSTS.items() if host == suffix or host.endswith("." + suffix)), "")


def _platform(names: list) -> str:
    """The platform the headers point to, or ""."""
    if any(n.startswith("ig reels ") or n == "media product type" for n in names):
        return "instagram"
    if ({"video publish time", "average percentage viewed (%)"} & set(names)
            or {"content", "video title"} <= set(names)):
        return "youtube"
    if {"total play time", "new followers", "video name", "avg watch time"} & set(names):
        return "tiktok"
    return ""


def read_export(path: str | Path, platform: str | None = None) -> Export:
    """The posts of one CSV export. ValueError when the file is not a per-post export this can read."""
    path = Path(path)
    rows = _rows(_text_of(path))
    headers, body = rows[0], rows[1:]
    names = [_header(h) for h in headers]
    where = _columns(headers)
    listed = ", ".join(h.strip() for h in headers if h.strip())
    if not {"id", "title", "description", "link"} & set(where):
        raise ValueError(f"not a per-post export (no title, caption, link or ID column); its columns: {listed}")
    if not {"views", "reach", "shares", "percent_viewed", "avg_watch"} & set(where):
        raise ValueError(f"no views, reach, shares or watch time column; its columns: {listed}")
    if "date" in names and "published" not in where:
        raise ValueError("this looks like a day-by-day export (a Date column and no publish time): "
                         "use the per-post table")
    if not body:
        raise ValueError("the file has a header and no posts")

    export = Export(path, platform or _platform(names), [],
                    [h.strip() for i, h in enumerate(headers) if h.strip() and i not in where.values()])
    problems = export.problems
    day_first = False
    if "published" in where:
        column = where["published"]
        day_first = _day_order([row[column].strip() for row in body if len(row) > column], export.notes, problems)

    for number, row in enumerate(body, 2):
        if len(row) < len(headers) or any(cell.strip() for cell in row[len(headers):]):
            problems.append(f"row {number} was skipped: it has {len(row)} cells and the header {len(headers)}")
            continue
        cells = {key: row[column].strip() for key, column in where.items()}
        first = next((cells[k] for k in ("id", "title", "description") if cells.get(k)), "")
        if first.casefold() == "total" and not cells.get("published") and not cells.get("link"):
            export.notes.append(f"row {number} is the total of the table, not a post")
            continue
        item = Item("", path.name, number, **{k: cells.get(k, "") for k in ("id", "title", "description", "link")})
        for key, value in cells.items():
            if key in ("id", "title", "description", "link") or value.casefold() in _BLANK:
                continue
            try:
                if key == "published":
                    item.published_text, item.published = value, parse_date(value, day_first)
                elif key in _COUNTS:
                    setattr(item, key, parse_count(value))
                elif key == "percent_viewed":
                    item.percent_viewed = parse_percent(value)
                else:
                    seconds = parse_seconds(value)
                    if key == "avg_watch" and names[where[key]] in _MILLISECONDS:
                        seconds /= 1000
                    setattr(item, key, seconds)
            except ValueError:
                problems.append(f"row {number}: {headers[where[key]].strip()} {value[:40]!r} was not read")
        if not (item.id or item.title or item.description or item.link):
            problems.append(f"row {number} was skipped: it names no post")
            continue
        item.platform = platform or _link_platform(item.link) or export.platform or f"unknown ({path.name})"
        if item.shares is not None and item.views:
            item.shares_per_view = item.shares / item.views
        if item.shares is not None and item.reach:
            item.shares_per_reach = item.shares / item.reach
        export.posts.append(item)

    found = sorted({p.platform for p in export.posts})
    export.platform = found[0] if len(found) == 1 else ", ".join(found) or export.platform or "unknown"
    return export


def _key(item: Item):
    if item.link:
        return item.platform, "link", item.link.split("?")[0].split("#")[0].rstrip("/") \
            if "watch?" not in item.link else item.link
    if item.id:
        return item.platform, "id", item.id
    words = " ".join((item.title or item.description).casefold().split())
    if words and item.published_text:
        return item.platform, "words", words, item.published_text
    return None


def merge(items: list) -> tuple[list, int]:
    """One Item per post: the row with the most views (the later download), its gaps filled from the others.
    Returns (items, how many rows were repeats). A post is told by its link, else its ID, else words and time."""
    kept: list = []
    seen: dict = {}
    repeats = 0
    for item in items:
        key = _key(item)
        if key is None or key not in seen:
            if key is not None:
                seen[key] = len(kept)
            kept.append(item)
            continue
        repeats += 1
        old = kept[seen[key]]
        best, other = (item, old) if (item.views or 0) > (old.views or 0) else (old, item)
        for name, value in vars(other).items():
            if getattr(best, name) in (None, ""):
                setattr(best, name, value)
        kept[seen[key]] = best
    return kept, repeats

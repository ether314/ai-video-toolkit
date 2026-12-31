"""Your own analytics exports, read from CSV files you downloaded. Nothing is fetched or uploaded.

    export = read_export(path)              # one file -> Export (posts, columns not read, problems)
    posts, repeats = merge(export.posts)    # the same post in two exports is one post
    kits, problems, notes = find_kits(Path("outbox"), originality.load())
    matches = join(posts, kits)             # one Match per post: its kit, or why it has none
    report = analyze([path], Path("outbox"))  # all of the above, then the ranking; to_markdown(report) prints it

Which files (docs/research/platforms.md section 6): YouTube Studio "Table data.csv", TikTok Studio's Content export,
Meta Business Suite's content export and rows from the Instagram insights API. Headers are matched by the aliases in
FIELDS, in English. Every column that is not read is named. A file without a post column (title, caption, link or
ID), without a metric column, or with one row per day (a Date or Day column and no publish time, or one post with
several dates) is refused. XLSX is not read: save it as CSV.

A value that cannot be read is left empty and named, never taken as zero. A count or a millisecond time such as
"1.000" is not read: the dot may separate thousands. A numeric date such as 03/04/2026 is read
month first unless another date of the same file shows the day comes first, and that reading is noted. The export
headers come from third-party descriptions, not from real samples: they are guesses to confirm.

Two rows are one post when their links, else their IDs, are the same, unless one file gives them two publish times.
A placeholder, a link with nothing after the host and an ID a spreadsheet rounded (1.79E+16) tell nothing. Without
a link or ID, the same words and publish time make one post across files, paired in the order listed, and within a
file only when the rows are identical. The rows folded away are named.

The kits are the folders `shorts.py kit` and `factory` wrote (post.md and video.mp4), and the videos recorded with
`shorts.py delivered add`, which are read through the .meta.json beside them. A post belongs to a kit when its title
or caption is the text the kit gives to paste, or starts with it (PREFIX characters or more). A length more than
SECONDS_APART from the video's, or a publish date before the kit was made, rules a kit out. Among several, the one
recorded as posted, then posted within a day of the publish date, then of the same length wins; still several, or two
posts for one kit, is left unjoined and said. Nothing is joined by date or length alone. The limits are guesses.

Ranking is per platform, among this account's own posts only: there are no official benchmarks. Retention is the
exported average percentage viewed, else average watch time over the video's length (the export's, else the joined
kit's). Shares are per view, or per person reached where that is what the platform's posts mostly have. Each value's
percentile is the share of the posts below it, ties counting half; the score is the mean of the two. Posts with only
one of the two are ranked apart. A percentile needs MIN_POSTS posts, and a post with under MIN_VIEWS views (or
people reached) is not judged: both are guesses.
"""
from __future__ import annotations

import csv
import io
import json
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from urllib.parse import parse_qsl, urlsplit

from shorts import originality, postkit
from shorts.assets import sha256
from shorts.media import Media

PLATFORMS = ("tiktok", "youtube", "instagram", "facebook")
PREFIX = 30                  # characters two texts must share when one only starts with the other
SECONDS_APART = 2.0          # a post and a video whose lengths differ by more are not the same
MIN_POSTS = 5                # a percentile among fewer says nothing
MIN_VIEWS = 100              # under this one share or one viewer swings a rate
_POST_NAMES = {"tiktok": "tiktok", "youtube": "shorts", "instagram": "reels"}      # as shorts/platforms.py has them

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
    "shares": ("shares", "total shares"),
    "likes": ("likes", "total likes"),
    "comments": ("comments", "comments added", "total comments"),
    "saves": ("saves", "saved"),
    "follows": ("follows", "new followers"),
    "percent_viewed": ("average percentage viewed (%)", "average percentage viewed"),
    "avg_watch": ("average view duration", "average watch time", "avg watch time", "avg. watch time",
                  "average time watched", "average watch time (sec)", "avg watch time (s)",
                  "average watch time (ms)", "ig reels avg watch time"),
}
_MILLISECONDS = ("average watch time (ms)", "ig reels avg watch time")
# links whose path names the post, so that the query only tracks; anywhere else the query may be what names it
_NAMED_BY_PATH = re.compile(
    r"(?:^|//|\.)(?:tiktok\.com/@[^/]*/(?:video|photo)|instagram\.com/(?:[^/]+/)?(?:p|reel|reels|tv)"
    r"|youtube\.com/(?:shorts|live)|youtu\.be|facebook\.com/(?:reel|[^/]+/(?:videos|posts))|fb\.watch)/[^/]",
    re.IGNORECASE)
_COUNTS = ("views", "reach", "shares", "likes", "comments", "saves", "follows")
_NO_WORDS = ("-", "--", "\u2013", "\u2014", "n/a", "#n/a")          # placeholders no title or caption would be
_BLANK = ("", *_NO_WORDS, "na", "null", "none")
_DAY_COLUMNS = ("date", "day")
_QUERY_NAMES = ("v", "story_fbid", "fbid")                          # the query parameters that name a post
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
    file: str = ""                         # the export's full path: two downloads often have one name
    cells: tuple = ()                      # the row as written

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
    if re.fullmatch(r"\d+(\.0{1,2})?|\d{1,3}(,\d{3})+", text):      # "1.000" may be a thousand, so not read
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
    day_columns = [i for i, name in enumerate(names) if name in _DAY_COLUMNS]
    if day_columns and "published" not in where:
        raise ValueError("this looks like a day-by-day export (a Date column and no publish time): "
                         "use the per-post table")
    if not body:
        raise ValueError("the file has a header and no posts")

    export = Export(path, platform or _platform(names), [],
                    [h.strip() for i, h in enumerate(headers) if h.strip() and i not in where.values()])
    problems = export.problems
    day_first = False
    days: dict = {}                        # what a row says the post is -> the dates beside it
    if "published" in where:
        column = where["published"]
        day_first = _day_order([row[column].strip() for row in body if len(row) > column], export.notes, problems)

    for number, row in enumerate(body, 2):
        if len(row) < len(headers) or any(cell.strip() for cell in row[len(headers):]):
            problems.append(f"row {number} was skipped: it has {len(row)} cells and the header {len(headers)}")
            continue
        cells = {key: row[column].strip() for key, column in where.items()}
        for keys, blank in ((("id", "link"), _BLANK), (("title", "description"), _NO_WORDS)):
            cells.update({k: "" for k in keys if cells.get(k, "").casefold() in blank})
        first = next((cells[k] for k in ("id", "title", "description") if cells.get(k)), "")
        if first.casefold() == "total" and not cells.get("published") and not cells.get("link"):
            export.notes.append(f"row {number} is the total of the table, not a post")
            continue
        item = Item("", path.name, number, **{k: cells.get(k, "") for k in ("id", "title", "description", "link")},
                    file=str(path.resolve()), cells=tuple(cell.strip() for cell in row))
        for key, value in cells.items():
            if key in ("id", "title", "description", "link") or value.casefold() in _BLANK:
                continue
            try:
                if key == "published":
                    item.published_text = value              # kept even unread: it tells a repeated row
                    item.published = parse_date(value, day_first)
                elif key in _COUNTS:
                    setattr(item, key, parse_count(value))
                elif key == "percent_viewed":
                    item.percent_viewed = parse_percent(value)
                else:
                    seconds = parse_seconds(value)
                    if key == "avg_watch" and names[where[key]] in _MILLISECONDS:
                        if re.fullmatch(r"\d{1,3}\.\d{3}", value):      # 7.500 ms may be 7500
                            raise ValueError(value)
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
        day = tuple(row[i].strip() for i in day_columns)
        if any(value.casefold() not in _BLANK for value in day):
            said = item.id, item.link, item.title, item.description, item.published_text
            days.setdefault(said, set()).add(day)

    if any(len(found) > 1 for found in days.values()):
        raise ValueError("this looks like a day-by-day export (one post has several dates): use the per-post table")
    if rounded := [p.id for p in export.posts if _rounded(p.id)]:
        export.notes.append(f"{len(rounded)} ID(s) such as {rounded[0][:40]!r} look rounded by a spreadsheet, so "
                            "they were not used to tell posts apart: keep the file as it was downloaded")
    found = sorted({p.platform for p in export.posts})
    export.platform = found[0] if len(found) == 1 else ", ".join(found) or export.platform or "unknown"
    return export


def _rounded(post_id: str) -> bool:
    """Whether a spreadsheet has rounded this ID. It keeps 15 digits: 1.79E+16, or 17900000000000000."""
    if re.fullmatch(r"\d+([.,]\d+)?[Ee]\+\d+|\d+[.,]\d+[Ee]\d+", post_id):
        return True
    digits = post_id.replace(",", "")
    if not re.fullmatch(r"\d{16,}(\.0*)?", digits):
        return False
    return "." in digits or set(digits[15:]) == {"0"}       # "….0": it went through a floating-point number


def _key(item: Item):
    """What tells the post, or None when nothing does."""
    link = item.link.split("#")[0]
    # a host and then something: "View post" or a bare home page names no post
    if re.match(r"(?:https?://)?[^/\s?]+\.[^/\s?]+(?:/+[^/\s?]|/*\?.)", link, re.IGNORECASE):
        path, _, query = link.partition("?")
        if query and not _NAMED_BY_PATH.search(path):     # watch/?v=, permalink.php?story_fbid= and the like
            pairs = parse_qsl(query)
            if any(name in _QUERY_NAMES for name, _ in pairs):      # the rest only tracks; "id" is the page
                query = tuple(sorted(pair for pair in pairs if pair[0] in (*_QUERY_NAMES, "id")))
            return item.platform, "link", path.rstrip("/"), query
        return item.platform, "link", path.rstrip("/")
    if re.search(r"[1-9A-Za-z]", item.id) and not _rounded(item.id):
        return item.platform, "id", item.id
    words = " ".join((item.title or item.description).casefold().split())
    if words and item.published_text:
        return item.platform, "words", words, item.published_text
    return None


def _repeat_of(row: dict, by_words: bool, candidates: list, seen_rows: list) -> int | None:
    """Which of the posts with this row's key it repeats, if any. `seen_rows` has the rows each post was made of."""
    here = row["file"] or row["source"]

    def of_this_file(at: int) -> list:
        return [other for other in seen_rows[at] if (other["file"] or other["source"]) == here]

    if not by_words:
        def when(of: dict):
            return of["published"] or of["published_text"]

        # one file gives a post one publish time; of several posts left, the one published then
        fits = [at for at in candidates
                if not any(when(row) and when(other) and when(other) != when(row) for other in of_this_file(at))]
        then = [at for at in fits if any(when(other) == when(row) for other in seen_rows[at])]
        return next(iter(then or fits), None)
    # words and a day can be shared by several posts: in one file only an identical row is a repeat
    for at in candidates:
        if any({**other, "row": 0} == {**row, "row": 0} for other in of_this_file(at)):
            return at
    free = [at for at in candidates if not of_this_file(at)]      # the nth of one file is the nth of another
    unplaced = ("row", "source", "file", "cells")
    same = [at for at in free
            if any(all(other[k] == row[k] for k in row if k not in unplaced) for other in seen_rows[at])]
    return next(iter(same or free), None)


def merge(items: list) -> tuple[list, list]:
    """One Item per post: the row with the most views (the later download), its gaps filled from the others.
    Returns (items, the rows folded into another). A post is told by its link, else its ID, else words and time."""
    kept: list = []
    seen_rows: list = []                   # for each of `kept`, its rows as they were read
    seen: dict = {}                        # key -> indexes into `kept`
    repeated: list = []
    for item in items:
        key, row = _key(item), dict(vars(item))
        at = None if key is None else _repeat_of(row, key[1] == "words", seen.get(key, []), seen_rows)
        if at is None:
            if key is not None:
                seen.setdefault(key, []).append(len(kept))
            kept.append(item)
            seen_rows.append([row])
            continue
        old = kept[at]
        best, other = (item, old) if (item.views or 0) > (old.views or 0) else (old, item)
        for name, value in vars(other).items():
            if getattr(best, name) in (None, ""):
                setattr(best, name, value)
        kept[at] = best
        seen_rows[at].append(row)
        repeated.append(other)
    return kept, repeated


# --------------------------------------------------------------------------- the kits
@dataclass
class Kit:
    """A delivered video: a post kit, or a video recorded as posted."""
    name: str
    video: Path
    texts: dict                            # "tiktok" | "shorts" | "reels" -> {(text, cut off)}
    format: str = ""
    duration: float | None = None
    made: date | None = None               # from the kit folder's name
    posted: date | None = None             # from the delivery history
    recorded: bool = False


@dataclass
class Match:
    kit: Kit | None = None
    why: str = ""                          # why there is no kit


def _norm(text: str) -> tuple[str, bool]:
    """(the text as it is compared, whether it was cut off with an ellipsis)."""
    words = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
    cut = words.endswith("...")            # NFKC writes the one-character ellipsis as three dots
    return (words[:-3].rstrip() if cut else words), cut


def _read_kit(video: Path, is_kit: bool, notes: list) -> Kit:
    meta = json.loads(video.with_suffix(".meta.json").read_text(encoding="utf-8"))
    post = postkit.read_post(meta, video.parent)
    texts = {}
    for name in _POST_NAMES.values():
        fitted = postkit.fit(post, name)
        found = (_norm(t) for t in (fitted.title, fitted.text, post.title, post.caption))
        texts[name] = {pair for pair in found if pair[0]}
    kit = Kit(video.parent.name if is_kit else video.name, video, texts, post.format)
    if is_kit and (stamp := re.match(r"\d{4}-\d{2}-\d{2}", video.parent.name)):
        try:
            kit.made = date.fromisoformat(stamp.group(0))
        except ValueError:
            pass
    try:
        kit.duration = Media(video).duration or None
    except (OSError, RuntimeError, ValueError) as error:
        notes.append(f"the length of {kit.name} was not read: {error}")
    return kit


def find_kits(folder: Path | None, history: list) -> tuple[list, list, list]:
    """The kits under `folder` and the videos in `history` (originality.load()). Returns (kits, problems, notes):
    a problem is a kit that could not be read, a note one that is gone or only partly read."""
    problems: list = []
    notes: list = []
    found: dict = {}                       # video path -> is it a kit
    if folder and folder.is_dir():
        for sub in sorted(folder.iterdir()):
            if sub.name.startswith(".") or not (sub / "post.md").is_file():
                continue
            if (sub / "video.mp4").is_file():
                found[(sub / "video.mp4").resolve()] = True
            else:
                problems.append(f"kit {sub.name} has no video.mp4")
    for post in history:
        there = [Path(p) for p in post.paths if Path(p).is_file()]
        for path in there:
            found.setdefault(path.resolve(), path.name == "video.mp4" and (path.parent / "post.md").is_file())
        if not there:
            notes.append(f"recorded as posted on {post.date} but no longer there: {post.paths[0]}")

    by_path = {str(Path(p).resolve()): post for post in history for p in post.paths}
    by_hash = {post.sha256: post for post in history}
    kits: dict = {}                        # sha256 -> Kit: copies of one video are one
    for video, is_kit in found.items():
        name = video.parent.name if is_kit else video.name
        if not video.with_suffix(".meta.json").is_file():
            # a kit always has one; a video made elsewhere and only recorded need not
            (problems if is_kit else notes).append(f"{name} has no .meta.json, so no words to match it by")
            continue
        try:
            digest = sha256(video)
            kit = _read_kit(video, is_kit, notes)
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
            problems.append(f"{name} was not read: {error}")
            continue
        post = by_hash.get(digest) or by_path.get(str(video))
        if post:
            kit.recorded = True
            try:
                kit.posted = date.fromisoformat(post.date)
            except (TypeError, ValueError):
                problems.append(f"{name}: the delivery history's date {post.date!r} was not understood")
        if first := kits.get(digest):          # the same video again: any of its words may be the ones posted
            for platform, texts in kit.texts.items():
                first.texts[platform] |= texts
        else:
            kits[digest] = kit
    return list(kits.values()), problems, notes


def _level(words: list, texts: set) -> int:
    """2: the post's words are the kit's. 1: one starts with the other. 0: neither."""
    best = 0
    for said, said_cut in words:
        for kept, kept_cut in texts:
            if said == kept:
                return 2
            short, long, cut = (said, kept, said_cut) if len(said) < len(kept) else (kept, said, kept_cut)
            # whole words only ("part 1" is not the start of "part 10"), unless the shorter one was cut off
            if len(short) >= PREFIX and long.startswith(short) and (cut or long[len(short)] == " "):
                best = 1
    return best


def _near(item: Item, kit: Kit) -> bool:
    return bool(item.published and kit.posted and abs((item.published - kit.posted).days) <= 1)


def _match(item: Item, kits: list) -> tuple[Match, int]:
    words = [pair for pair in (_norm(item.title), _norm(item.description)) if pair[0]]
    if not words:
        return Match(why="the export gives no title or caption to match by"), 0
    name = _POST_NAMES.get(item.platform)
    fits = []
    ruled_out = 0
    for kit in kits:
        texts = kit.texts[name] if name else set().union(*kit.texts.values())
        if not (level := _level(words, texts)):
            continue
        longer = item.duration and kit.duration and abs(item.duration - kit.duration) > SECONDS_APART
        early = item.published and kit.made and item.published < kit.made - timedelta(days=1)
        if longer or early:
            ruled_out += 1
        else:
            fits.append((level, kit))
    if not fits:
        why = (f"{ruled_out} kit(s) have these words but another length, or were made after it was published"
               if ruled_out else "no kit has this title or caption")
        return Match(why=why), 0
    for better in (lambda f: f[0] == 2, lambda f: f[1].recorded, lambda f: _near(item, f[1]),
                   lambda f: bool(item.duration and f[1].duration and abs(item.duration - f[1].duration) <= 0.5)):
        fits = [f for f in fits if better(f)] or fits
    if len(fits) > 1:
        return Match(why="several kits fit: " + ", ".join(sorted(kit.name for _, kit in fits))), 0
    return Match(fits[0][1]), fits[0][0]


def join(items: list, kits: list) -> list[Match]:
    """One Match per item, in order. A kit goes to one post per platform."""
    found = [_match(item, kits) for item in items]
    claims: dict = {}                      # (platform, kit) -> the items that want it
    for index, (match, _) in enumerate(found):
        if match.kit:
            claims.setdefault((items[index].platform, match.kit.video), []).append(index)
    matches = [match for match, _ in found]
    for wanted in claims.values():
        if len(wanted) == 1:
            continue
        best = wanted
        for better in (lambda i: found[i][1] == 2, lambda i: _near(items[i], matches[i].kit)):
            best = [i for i in best if better(i)] or best
        name = matches[wanted[0]].kit.name
        for index in wanted:
            if len(best) > 1 or index != best[0]:
                matches[index] = Match(why=f"{len(wanted)} posts fit the kit {name}")
    return matches


# --------------------------------------------------------------------------- the ranking
def _retention(item: Item, kit: Kit | None) -> tuple[float | None, str]:
    if item.percent_viewed is not None:
        return item.percent_viewed, "exported"
    if item.avg_watch is not None:
        if item.duration:
            return item.avg_watch / item.duration, "watch time / exported length"
        if kit and kit.duration:
            return item.avg_watch / kit.duration, "watch time / kit video length"
    return None, ""


def percentile(value: float, values: list) -> float:
    """0-100: the share of `values` below `value`, ties counting half."""
    return 100 * (sum(v < value for v in values) + 0.5 * sum(v == value for v in values)) / len(values)


def _entry(item: Item, match: Match) -> dict:
    retention, how = _retention(item, match.kit)
    kit = match.kit
    return {"post": item.label, "platform": item.platform, "export": item.source, "row": item.row,
            "id": item.id, "link": item.link, "published": item.published and item.published.isoformat(),
            "views": item.views, "reach": item.reach, "shares": item.shares, "likes": item.likes,
            "comments": item.comments, "saves": item.saves, "follows": item.follows,
            "retention": retention, "retention_from": how, "share_rate": None,
            "retention_percentile": None, "share_percentile": None, "score": None,
            "kit": kit and {"name": kit.name, "video": str(kit.video), "format": kit.format,
                            "recorded_as_posted": kit.recorded},
            "no_kit_because": match.why}


def rank(items: list, matches: list, min_posts: int = MIN_POSTS, min_views: int = MIN_VIEWS) -> list[dict]:
    """One group per platform: "ranked" (both metrics), "retention_only", "shares_only" and "not_ranked", each a
    list of posts, best first; "shares_per" ("view" or "reach") and "notes" on what could not be compared."""
    groups = []
    for platform in sorted({item.platform for item in items}):
        posts = [(item, _entry(item, match)) for item, match in zip(items, matches) if item.platform == platform]
        judged, unranked, notes = [], [], []
        for item, entry in posts:
            audience = item.views if item.views is not None else item.reach
            if audience is None:
                unranked.append({**entry, "why": "no views or reach to judge by"})
            elif audience < min_views:
                unit = "views" if item.views is not None else "people reached"
                unranked.append({**entry, "why": f"only {audience} {unit}; {min_views} are needed"})
            else:
                judged.append((item, entry))
        basis = ("reach" if sum(i.shares_per_reach is not None for i, _ in judged)
                 > sum(i.shares_per_view is not None for i, _ in judged) else "view")
        for item, entry in judged:
            entry["share_rate"] = item.shares_per_view if basis == "view" else item.shares_per_reach
        for name, value, target in (("retention", "retention", "retention_percentile"),
                                    (f"shares per {basis}", "share_rate", "share_percentile")):
            values = [entry[value] for _, entry in judged if entry[value] is not None]
            if len(values) < max(2, min_posts):
                notes.append(f"{name} is not ranked: {len(values)} post(s) with enough views have it, "
                             f"{max(2, min_posts)} are needed")
                continue
            for _, entry in judged:
                if entry[value] is not None:
                    entry[target] = percentile(entry[value], values)
        group = {"platform": platform, "posts": len(posts), "shares_per": basis, "notes": notes,
                 "ranked": [], "retention_only": [], "shares_only": [], "not_ranked": unranked}
        for _, entry in judged:
            pair = entry["retention_percentile"], entry["share_percentile"]
            have = [p for p in pair if p is not None]
            if not have:
                group["not_ranked"].append({**entry, "why": "nothing it has could be compared"})
                continue
            entry["score"] = sum(have) / len(have)
            where = "ranked" if len(have) == 2 else "retention_only" if pair[1] is None else "shares_only"
            group[where].append(entry)
        for where in ("ranked", "retention_only", "shares_only"):
            group[where].sort(key=lambda e: (-e["score"], -(e["views"] or 0), e["post"]))
        groups.append(group)
    return groups


def analyze(paths: list, kits: Path | None, platform: str | None = None, min_posts: int = MIN_POSTS,
            min_views: int = MIN_VIEWS) -> dict:
    """Read the exports, join them to the kits and rank them. A file that cannot be read becomes a problem, and
    the others are still used."""
    problems, notes, exports, items = [], [], [], []
    for path in dict.fromkeys(Path(p).resolve() for p in paths):
        try:
            export = read_export(path, platform)
        except (OSError, ValueError) as error:
            problems.append(f"{path.name} was not read: {error}")
            continue
        exports.append({"file": path.name, "platform": export.platform, "posts": len(export.posts),
                        "columns_not_read": export.not_read})
        problems += [f"{path.name}: {p}" for p in export.problems]
        notes += [f"{path.name}: {n}" for n in export.notes]
        if not export.posts:
            problems.append(f"{path.name}: no post was read from it")
        items += export.posts
    items, repeated = merge(items)
    if repeated:
        named = "; ".join(f"{i.source} row {i.row} ({_cell(i.label, 40)})" for i in repeated[:10])
        more = f"; and {len(repeated) - 10} more" if len(repeated) > 10 else ""
        notes.append(f"{len(repeated)} row(s) repeated a post: the one with the most views was kept, and these "
                     f"were folded into it: {named}{more}")
    try:
        history = originality.load()
    except (OSError, ValueError) as error:
        history = []
        problems.append(f"the delivery history was not read: {error}")
    found, kit_problems, kit_notes = find_kits(kits, history) if items else ([], [], [])
    problems += kit_problems
    notes += kit_notes
    if items and not found:
        notes.append("no post kit or recorded video to join to: the posts are ranked without them")
    matches = join(items, found)
    return {"exports": exports, "kits": len(found), "posts": len(items),
            "joined": sum(m.kit is not None for m in matches),
            "platforms": rank(items, matches, min_posts, min_views), "problems": problems, "notes": notes}


def _cell(text: str, limit: int = 60) -> str:
    text = " ".join(str(text).split())
    text = text if len(text) <= limit else text[:limit - 1] + "…"
    return text.replace("|", "\\|")


def _value(value, rank_of, digits: int) -> str:
    if value is None:
        return "-"
    text = f"{value:.{digits}%}"
    return text if rank_of is None else f"{text} (p{rank_of:.0f})"


def _table(entries: list, basis: str) -> list[str]:
    lines = [f"| # | score | retention | shares per {basis} | views | post | kit |",
             "|---|---|---|---|---|---|---|"]
    for number, e in enumerate(entries, 1):
        retention = _value(e["retention"], e["retention_percentile"], 0)
        if e["retention_from"] not in ("", "exported"):
            retention += " *" if "exported" in e["retention_from"] else " **"
        kit = "-"
        if e["kit"]:
            kit = _cell(e["kit"]["name"]) + ("" if e["kit"]["recorded_as_posted"] else " (not recorded as posted)")
        lines.append(f"| {number} | {e['score']:.0f} | {retention} | "
                     f"{_value(e['share_rate'], e['share_percentile'], 2)} | "
                     f"{'-' if e['views'] is None else e['views']} | {_cell(e['post'])} | {kit} |")
    return lines


def to_markdown(report: dict) -> str:
    lines = ["# Your posts, ranked", "",
             f"{report['posts']} post(s) from {len(report['exports'])} export(s); "
             f"{report['joined']} joined to a post kit or recorded video.", "",
             "p0 to p100 places a value among this account's own posts on that platform, not anyone else's (equal "
             "values share the middle). The score is the mean of the percentiles the row shows.", ""]
    for e in report["exports"]:
        unread = f"; columns not read: {', '.join(e['columns_not_read'])}" if e["columns_not_read"] else ""
        lines.append(f"- {e['file']}: {e['platform']}, {e['posts']} post(s){unread}")
    for group in report["platforms"]:
        lines += ["", f"## {group['platform']} ({group['posts']} posts)", ""]
        lines += [f"- {note}" for note in group["notes"]]
        for key, title in (("ranked", "By retention and shares"), ("retention_only", "By retention only"),
                           ("shares_only", "By shares only")):
            if group[key]:
                lines += ["", f"### {title}", "", *_table(group[key], group["shares_per"])]
        every = group["ranked"] + group["retention_only"] + group["shares_only"]
        if any(e["retention_from"] not in ("", "exported") for e in every):
            lines += ["", "\\* watch time over the exported length. \\*\\* watch time over the kit video's length."]
        if group["not_ranked"]:
            lines += ["", "### Not ranked", "",
                      *(f"- {_cell(e['post'])}: {e['why']}" for e in group["not_ranked"])]
        unsure = [e for k in ("ranked", "retention_only", "shares_only", "not_ranked") for e in group[k]
                  if report["kits"] and not e["kit"] and e["no_kit_because"] != "no kit has this title or caption"]
        if unsure:
            lines += ["", "### Left without a kit", "",
                      *(f"- {_cell(e['post'])}: {e['no_kit_because']}" for e in unsure)]
    for title, found in (("Not read", report["problems"]), ("Notes", report["notes"])):
        if found:
            lines += ["", f"## {title}", "", *(f"- {line}" for line in found)]
    return "\n".join(lines) + "\n"

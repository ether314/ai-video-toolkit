"""Where signals come from. Every source returns a list of Signal, or raises SourceError saying why.
A source that fails never returns old or made-up data in place of new.

  paste   rows copied by hand from TikTok's trend pages
  file    a CSV or JSON file you keep or export
  feeds   public RSS/Atom feeds, only where robots.txt allows it
"""
from __future__ import annotations

import csv
import html
import io
import json
import re
import urllib.error
import urllib.parse
import urllib.request
import urllib.robotparser
import xml.etree.ElementTree as ET
from datetime import date
from email.utils import parsedate_to_datetime
from pathlib import Path

from .records import Signal, count, web_url

USER_AGENT = "feed-reader/1.0"
MAX_BYTES = 4_000_000
FEEDS_FILE = Path(__file__).with_name("feeds.json")


class SourceError(RuntimeError):
    pass


# --------------------------------------------------------------------------- manual: pasted rows
_HASHTAG = re.compile(r"#\s?([^\s#,;|]{2,80})")
_NUMBER = re.compile(r"^\d[\d,]*(?:\.\d+)?[kKmMbB]?\+?$")


def parse_paste(text: str, *, region: str = "", window: str = "", source_url: str = "",
                observed_at: str | None = None) -> list[Signal]:
    """Rows copied from a trends page, one hashtag per row or spread over several lines:

        1  #christmas  Entertainment  1.2M Posts  3.4B Views

    A number on its own before the hashtag is its rank; "Posts" and "Views" label the number
    before them. Anything else is ignored.
    """
    tokens = re.sub(r"#\s+", "#", text).split()
    found: list[dict] = []
    pending_rank = None
    last_number = None
    for i, token in enumerate(tokens):
        match = _HASHTAG.fullmatch(token.rstrip(".,;:|"))
        if match:
            found.append({"name": match.group(1), "rank": pending_rank, "posts": None, "views": None})
            pending_rank = last_number = None
            continue
        if _NUMBER.match(token):
            following = tokens[i + 1].casefold() if i + 1 < len(tokens) else ""
            if found and following.startswith("post"):
                found[-1]["posts"] = count(token)
            elif found and following.startswith("view"):
                found[-1]["views"] = count(token)
            elif token.isdigit() and int(token) <= 500:
                pending_rank = int(token)
            last_number = token
    today = observed_at or date.today().isoformat()
    return [
        Signal(kind="hashtag", source="paste", authorization="manual", observed_at=today, region=region,
               window=window, source_url=source_url, **row)
        for row in found
    ]


# --------------------------------------------------------------------------- manual: CSV or JSON
def read_text(path: Path) -> str:
    """A file the user made. Windows editors and PowerShell write UTF-16, UTF-8 with a mark, or cp1252."""
    data = Path(path).read_bytes()
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16", errors="replace")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")


def parse_file(text: str, *, name: str = "import.csv", region: str = "", observed_at: str | None = None) -> list[Signal]:
    """CSV with a header row, or a JSON list of objects. Needs a `name` (or `hashtag`) column;
    `kind`, `rank`, `posts`, `views`, `region`, `window`, `source_url`, `observed_at` and `note`
    are used when present."""
    if name.lower().endswith(".json") or text.lstrip().startswith(("[", "{")):
        try:
            data = json.loads(text)
        except ValueError as err:
            raise SourceError(f"{name} is not valid JSON: {err}") from None
        rows = data.get("signals") or data.get("items") or [data] if isinstance(data, dict) else data
    else:
        rows = list(csv.DictReader(io.StringIO(text.lstrip("﻿"))))
    today = observed_at or date.today().isoformat()
    signals, problems = [], []
    for number, raw in enumerate(rows, 1):
        if not isinstance(raw, dict):
            problems.append(f"row {number} is not an object")
            continue
        row = {str(k).strip().lower(): v for k, v in raw.items() if k}
        label = row.get("name") or row.get("hashtag") or row.get("sound") or ""
        kind = str(row.get("kind") or ("sound" if row.get("sound") else "hashtag")).strip().lower()
        rank = count(row.get("rank"))
        try:
            signals.append(Signal(
                kind=kind, name=str(label), source="file", authorization="manual",
                observed_at=str(row.get("observed_at") or today), source_url=str(row.get("source_url") or ""),
                region=str(row.get("region") or region), window=str(row.get("window") or ""), rank=rank,
                posts=count(row.get("posts")), views=count(row.get("views")), note=str(row.get("note") or ""),
            ))
        except ValueError as err:
            problems.append(f"row {number}: {err}")
    if not signals:
        raise SourceError("nothing could be read from the file" + (": " + "; ".join(problems[:3]) if problems else ""))
    return signals


# --------------------------------------------------------------------------- public feeds
def load_feeds(path: Path = FEEDS_FILE) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))["feeds"]


class _NoRedirectToOtherSchemes(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not web_url(newurl):
            raise SourceError(f"refusing to follow a redirect to {newurl[:80]!r}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _get(url: str, timeout: float = 30) -> bytes:
    if not web_url(url):
        raise SourceError(f"{url[:80]!r} is not a web address")
    opener = urllib.request.build_opener(_NoRedirectToOtherSchemes)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/rss+xml, */*"})
    try:
        with opener.open(request, timeout=timeout) as reply:
            body = reply.read(MAX_BYTES + 1)
    except urllib.error.HTTPError as err:
        raise SourceError(f"{url} answered HTTP {err.code}") from None
    except (urllib.error.URLError, TimeoutError, OSError) as err:
        raise SourceError(f"{url} could not be reached ({getattr(err, 'reason', err)})") from None
    if len(body) > MAX_BYTES:
        raise SourceError(f"{url} is too large")
    return body


def allowed_by_robots(url: str, fetch=_get) -> bool:
    """True when the site's robots.txt lets this reader fetch the address. A site without one allows it;
    one that cannot be read does not."""
    parts = urllib.parse.urlsplit(url)
    try:
        body = fetch(f"{parts.scheme}://{parts.netloc}/robots.txt")
    except SourceError as err:
        return "HTTP 404" in str(err)
    parser = urllib.robotparser.RobotFileParser()
    parser.parse(body.decode("utf-8", "replace").splitlines())
    return parser.can_fetch(USER_AGENT, url)


def _text(node: ET.Element, *names: str) -> str:
    for child in node:
        if child.tag.rsplit("}", 1)[-1] in names:
            if child.tag.endswith("link") and child.get("href"):
                return child.get("href", "")
            return (child.text or "").strip()
    return ""


def _day(stamp: str) -> str:
    try:
        return parsedate_to_datetime(stamp).date().isoformat()
    except (TypeError, ValueError):
        match = re.match(r"\d{4}-\d{2}-\d{2}", stamp or "")
        return match.group(0) if match else date.today().isoformat()


def parse_feed(body: bytes, *, feed_name: str, must_mention: str = "tiktok") -> list[Signal]:
    """Headlines that mention TikTok, plus every hashtag written in them."""
    if b"<!DOCTYPE" in body[:2000] and b"<html" in body[:2000].lower():
        raise SourceError(f"{feed_name} returned a web page, not a feed")
    if b"<!ENTITY" in body:
        raise SourceError(f"{feed_name} declares XML entities, which are not accepted")
    try:
        root = ET.fromstring(body)
    except ET.ParseError as err:
        raise SourceError(f"{feed_name} is not a readable feed: {err}") from None
    signals = []
    for item in root.iter():
        if item.tag.rsplit("}", 1)[-1] not in ("item", "entry"):
            continue
        title = html.unescape(_text(item, "title"))
        summary = html.unescape(re.sub(r"<[^>]+>", " ", _text(item, "description", "summary", "encoded", "content")))
        if must_mention and must_mention not in f"{title} {summary}".casefold():
            continue
        link = _text(item, "link")
        link = link if web_url(link) else ""
        day = _day(_text(item, "pubDate", "published", "updated"))
        if title:
            signals.append(Signal(kind="headline", name=title[:200], source=feed_name, authorization="public_feed",
                                  observed_at=day, source_url=link))
        # "#8211" style leftovers of HTML entities are not hashtags.
        for tag in dict.fromkeys(t for t in re.findall(r"(?<![&\w])#([A-Za-z][\w]{2,60})", f"{title} {summary}")):
            signals.append(Signal(kind="hashtag", name=tag, source=feed_name, authorization="public_feed",
                                  observed_at=day, source_url=link))
    return signals


def collect_feeds(feeds: list[dict] | None = None, *, fetch=_get) -> tuple[list[Signal], list[str]]:
    """(signals, problems). One feed failing does not stop the others."""
    signals: list[Signal] = []
    problems: list[str] = []
    for feed in feeds if feeds is not None else load_feeds():
        try:
            if not allowed_by_robots(feed["url"], fetch):
                raise SourceError(f"{feed['name']}: robots.txt does not allow reading this feed")
            signals += parse_feed(fetch(feed["url"]), feed_name=feed["name"],
                                  must_mention=feed.get("must_mention", "tiktok"))
        except SourceError as err:
            problems.append(str(err))
    return signals, problems

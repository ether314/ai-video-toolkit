"""Free stock footage from the official Pexels and Pixabay APIs, with your own free key. No site is scraped.

The key is sent only to the provider's API (never to the host that serves the video file) and is never printed or
written to disk. Search answers are cached for 24 hours in <into>/.search-cache, and <into>/credits.json records
where every clip came from.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import requests

from vlogkit import http
from vlogkit.config import ConfigError, _origin, load_env, require

MAX_COUNT = 15                       # both providers forbid mass downloading
MAX_BYTES = 200 * 1024 * 1024        # per clip
CACHE_SECONDS = 24 * 3600            # Pixabay requires this
MAX_REDIRECTS = 5
MAX_FAILURES_IN_A_ROW = 3
ORIENTATIONS = ("portrait", "landscape", "square")
# No credentials here: these are the only headers the video host ever sees from us.
DOWNLOAD_HEADERS = {"User-Agent": "editkit-stock/1.0", "Accept-Encoding": "identity"}


@dataclass(frozen=True)
class Provider:
    id: str
    name: str
    key_env: str
    origin_env: str
    origin: str
    search_path: str
    list_field: str
    signup: str
    home: str
    license: str
    license_url: str


PROVIDERS = {
    "pexels": Provider(
        "pexels", "Pexels", "PEXELS_API_KEY", "PEXELS_API_ORIGIN", "https://api.pexels.com",
        "/v1/videos/search", "videos", "https://www.pexels.com/api/", "https://www.pexels.com",
        "Pexels License", "https://www.pexels.com/license/",
    ),
    "pixabay": Provider(
        "pixabay", "Pixabay", "PIXABAY_API_KEY", "PIXABAY_API_ORIGIN", "https://pixabay.com",
        "/api/videos/", "hits", "https://pixabay.com/api/docs/", "https://pixabay.com",
        "Pixabay Content License", "https://pixabay.com/service/license-summary/",
    ),
}


@dataclass(frozen=True)
class Rendition:
    url: str
    width: int
    height: int


@dataclass(frozen=True)
class Clip:
    id: int
    author: str
    author_url: str
    page_url: str
    renditions: tuple[Rendition, ...]


class _Skip(Exception):
    """This one file cannot be used; the message never contains a URL or a key."""


class _TooBig(_Skip):
    """Over the size cap: a smaller rendition of the same video may still fit."""


# ---------------------------------------------------------------------- small helpers
def _clean(value: object) -> str:
    """Text from the API, made safe to print."""
    return "".join(c for c in str(value or "") if c.isprintable())[:300]


def _tell(say, text: str) -> None:
    try:
        say(text)
    except UnicodeEncodeError:       # a redirected Windows console and a creator name it cannot encode
        say(text.encode("ascii", "replace").decode())


def _scrub(text: str, key: str) -> str:
    text = text.replace(key, "***")
    for length in range(len(key) - 1, 3, -1):       # a truncated echo can end in part of the key
        if text.endswith(key[:length]):
            return text[:-length] + "***"
    return text


def _write_json(path: Path, data: object) -> None:
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(part, path)


def _provider(name: str | None) -> tuple[Provider, str, str]:
    """Which provider to use, its key and its (allow-listed) API origin."""
    load_env()
    if name is None:
        name = next((p.id for p in PROVIDERS.values() if os.environ.get(p.key_env, "").strip()), None)
        if name is None:
            options = " or ".join(f"{p.signup} ({p.key_env})" for p in PROVIDERS.values())
            raise ConfigError(f"No stock footage key is set. Get a free one at {options} and put it in .env.")
    info = PROVIDERS.get(name.lower())
    if info is None:
        raise ConfigError(f"Unknown stock provider {name!r}. Use one of: {', '.join(PROVIDERS)}.")
    key = require(os.environ.get(info.key_env, "").strip(), info.key_env,
                  f"Get a free key at {info.signup} and put it in .env.")
    if not (key.isascii() and key.isprintable()) or " " in key:
        raise ConfigError(f"{info.key_env} has spaces or unusual characters in it. Copy it again from {info.signup}.")
    return info, key, _origin(info.origin_env, info.origin, {info.origin})


# ---------------------------------------------------------------------- search
def _search(info: Provider, key: str, origin: str, query: str, orientation: str, cache_dir: Path) -> list:
    url = origin + info.search_path
    headers = {"User-Agent": DOWNLOAD_HEADERS["User-Agent"]}
    if info.id == "pexels":
        headers["Authorization"] = key
        params = {"query": query, "orientation": orientation, "per_page": 40}
        secret = {}
    else:      # no orientation filter, so ask for the most results and filter here
        params = {"q": query, "per_page": 200, "safesearch": "true"}
        secret = {"key": key}

    tag = hashlib.sha256(json.dumps([url, params], sort_keys=True).encode()).hexdigest()[:24]
    cached = cache_dir / f"{tag}.json"
    try:
        saved = json.loads(cached.read_text(encoding="utf-8"))
        if 0 <= time.time() - saved["fetched"] < CACHE_SECONDS:
            return list(saved["items"])
    except (OSError, ValueError, KeyError, TypeError):
        pass

    try:
        response = http.call(info.name, "GET", url, headers=headers, params={**params, **secret}, timeout=30)
        items = response.json()[info.list_field]
        if not isinstance(items, list):
            raise TypeError
    except http.ApiError as err:
        raise http.ApiError(info.name, err.status, _scrub(err.detail, key)) from None
    except (ValueError, KeyError, TypeError):
        raise http.ApiError(info.name, 200, "the reply was not a list of videos") from None

    items = json.loads(json.dumps(items).replace(key, "***"))
    cache_dir.mkdir(exist_ok=True)
    _write_json(cached, {"fetched": time.time(), "items": items})
    return items


def _clips(info: Provider, items: list) -> list[Clip]:
    clips = []
    for item in items:
        try:
            if info.id == "pexels":
                user = item.get("user") or {}
                author, author_url, page_url = user.get("name"), user.get("url"), item.get("url")
                files = [(f.get("link"), f.get("width"), f.get("height"), None)
                         for f in item.get("video_files") or [] if f.get("file_type") == "video/mp4"]
            else:
                author, author_url, page_url = item.get("user"), "", item.get("pageURL")
                files = [(f.get("url"), f.get("width"), f.get("height"), f.get("size"))
                         for f in (item.get("videos") or {}).values()]
            renditions = tuple(
                Rendition(url, int(width), int(height)) for url, width, height, size in files
                if url and width and height and (size or 0) <= MAX_BYTES
            )
            if renditions:
                clips.append(Clip(int(item["id"]), _clean(author), _clean(author_url), _clean(page_url), renditions))
        except (AttributeError, KeyError, TypeError, ValueError):
            continue
    return clips


def _matches(rendition: Rendition, orientation: str) -> bool:
    width, height = rendition.width, rendition.height
    if orientation == "square":
        return width == height
    return height > width if orientation == "portrait" else width > height


def _preference(rendition: Rendition, orientation: str) -> tuple:
    """Sort key, best first: closest to 1080p; 4K only if there is no 1080p; under 1080p last."""
    short, long = sorted((rendition.width, rendition.height))
    if 1080 <= short < 2160:
        tier, miss = 0, (short - 1080) + abs(long - 1920)
    elif short >= 2160:
        tier, miss = 1, short
    else:
        tier, miss = 2, -short
    return (not _matches(rendition, orientation), tier, miss)


# ---------------------------------------------------------------------- download
def _safe_url(url: str) -> bool:
    parts = urlsplit(url)
    if parts.scheme == "https":
        return bool(parts.hostname)
    return (parts.scheme == "http" and parts.hostname in ("127.0.0.1", "localhost")
            and os.environ.get("VLOG_TEST_MODE") == "1")


def _download(url: str, dest: Path, key: str) -> None:
    """Stream to <dest>.part and rename only once the whole file has arrived."""
    part = dest.with_name(dest.name + ".part")
    try:
        for _ in range(MAX_REDIRECTS + 1):          # followed by hand so that every hop is checked
            if not _safe_url(url) or key in url:
                raise _Skip("refused a download link that is not plain https")
            with requests.get(url, headers=DOWNLOAD_HEADERS, stream=True, allow_redirects=False,
                              timeout=60) as response:
                if response.status_code in (301, 302, 303, 307, 308):
                    url = urljoin(url, response.headers.get("Location", ""))
                    continue
                if response.status_code != 200:
                    raise _Skip(f"HTTP {response.status_code}")
                if response.headers.get("Content-Type", "").startswith(("text/", "application/json")):
                    raise _Skip("the server sent a page, not a video")
                length = response.headers.get("Content-Length", "")
                expected = int(length) if length.isdigit() else None
                if expected is not None and expected > MAX_BYTES:
                    raise _TooBig("over the size limit")
                size = 0
                with part.open("wb") as out:
                    for chunk in response.iter_content(1 << 20):
                        size += len(chunk)
                        if size > MAX_BYTES:
                            raise _TooBig("over the size limit")
                        out.write(chunk)
                if not size or (expected is not None and size != expected):
                    raise _Skip("the download was cut short")
            os.replace(part, dest)
            return
        raise _Skip("too many redirects")
    except requests.RequestException as exc:
        raise _Skip(f"network error ({exc.__class__.__name__})") from None
    finally:
        part.unlink(missing_ok=True)


def _download_best(clip: Clip, dest: Path, key: str, orientation: str) -> None:
    error: _Skip = _Skip("no usable MP4 file")
    for rendition in sorted(clip.renditions, key=lambda r: _preference(r, orientation)):
        try:
            return _download(rendition.url, dest, key)
        except _TooBig as exc:
            error = exc
    raise error


# ---------------------------------------------------------------------- credits
def _read_credits(path: Path) -> list:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        data = None
    if not isinstance(data, list):
        raise ConfigError(f"{path} is not a list of credits. Move it somewhere safe (it records where your "
                          "clips came from) and run again.")
    return data


def _record(path: Path, credits: list, entry: dict, downloaded: bool) -> None:
    """Add the entry; replace an old one only if the file was just downloaded again."""
    for index, old in enumerate(credits):
        if isinstance(old, dict) and old.get("filename") == entry["filename"]:
            if not downloaded:
                return
            credits[index] = entry
            break
    else:
        credits.append(entry)
    _write_json(path, credits)


# ---------------------------------------------------------------------- public
def fetch(
    query: str,
    *,
    count: int = 6,
    provider: str | None = None,
    into: Path,
    orientation: str = "portrait",
    say=print,
) -> list[Path]:
    """Download up to `count` stock clips for `query` into `into` and return their paths.

    Clips already there are returned without being downloaded again. Pixabay cannot filter by orientation, so
    matching clips come first and others make up the number (with a note that they need cropping).
    """
    query = " ".join(query.split())
    if not 0 < len(query) <= 100:
        raise ConfigError("Give a search term of 1 to 100 characters.")
    if orientation not in ORIENTATIONS:
        raise ConfigError(f"Orientation must be one of: {', '.join(ORIENTATIONS)}.")
    if count < 1:
        raise ConfigError("Ask for at least 1 clip.")
    if count > MAX_COUNT:
        _tell(say, f"Fetching {MAX_COUNT} clips, the most per search (the providers forbid mass downloads).")
        count = MAX_COUNT
    info, key, origin = _provider(provider)

    into = Path(into)
    into.mkdir(parents=True, exist_ok=True)
    credits_path = into / "credits.json"
    credits = _read_credits(credits_path)
    clips = _clips(info, _search(info, key, origin, query, orientation, into / ".search-cache"))

    def wrong_shape(clip: Clip) -> bool:
        return not any(_matches(r, orientation) for r in clip.renditions)

    if info.id == "pixabay":
        clips.sort(key=wrong_shape)          # stable: the provider's order is kept within each group

    paths: list[Path] = []
    cropping = failures = 0
    problem = ""
    for clip in clips:
        if len(paths) >= count or failures >= MAX_FAILURES_IN_A_ROW:
            break
        dest = into / f"{info.id}-{clip.id}.mp4"
        if dest in paths:
            continue
        downloaded = not dest.is_file()
        if downloaded:
            try:
                _download_best(clip, dest, key, orientation)
            except _Skip as exc:
                failures += 1
                problem = str(exc)
                _tell(say, f"  skipped {info.name} video {clip.id}: {problem}")
                continue
            failures = 0
        _record(credits_path, credits, {
            "filename": dest.name, "provider": info.id, "id": clip.id, "author": clip.author,
            "author_url": clip.author_url, "page_url": clip.page_url, "license": info.license,
            "license_url": info.license_url, "query": query, "date": date.today().isoformat(),
        }, downloaded)
        paths.append(dest)
        cropping += info.id == "pixabay" and wrong_shape(clip)
        note = "" if downloaded else " (already downloaded)"
        _tell(say, f"  {dest.name} by {clip.author or 'unknown'}: {clip.page_url}{note}")

    if not paths:
        if problem:
            raise http.ApiError(info.name, 0, f"no clip could be downloaded ({problem})")
        _tell(say, f"{info.name} has no {orientation} videos for {query!r}. Try a broader search.")
        return paths
    if cropping:
        _tell(say, f"Pixabay had too few {orientation} videos: {cropping} of these are another shape and "
                   "will need cropping.")
    if len(paths) < count:
        _tell(say, f"Only {len(paths)} of the {count} clips asked for could be fetched.")
    _tell(say, f"Videos from {info.name} ({info.home}). Credit {info.name} and the creators when you post; "
               f"details are in {credits_path}")
    return paths

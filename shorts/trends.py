"""What is being talked about, from sources whose terms allow it, and which formats could answer it.

Everything lives in one folder (default ./trends, which ignores itself in git):

    cards/*.toml      trend cards you write by hand from what you see while browsing an app
    feeds/*.json      what `shorts.py trends fetch` read, one file per source, region and day

Two public feeds are read, and nothing else. No TikTok or YouTube page is ever requested: both forbid scraping.

    google            the RSS export of Google Trends "Trending now": rising searches in a country (--geo)
    wikimedia         the Wikimedia Pageviews API: articles read much more than a week earlier (--wiki)

Requests carry a generic User-Agent and no key. Wikimedia asks clients for a contact; set SHORTS_CONTACT to add
one of your choosing to the requests to Wikimedia (Google is never sent it). SHORTS_OFFLINE stops every request: the source is reported as skipped, never as fetched.

A trend card is TOML. `topic` and `seen` are needed, the rest may be left out:

    topic = "cozy desk setups"
    seen = 2026-12-25             # the day you saw it
    platform = "tiktok"           # where
    theme = "home"                # what your video is about, if not the topic itself
    format = "before_after"       # one of `shorts.py list formats`
    hook = "My desk, one week apart"
    notes = "slow pan, warm light"
    url = "https://..."           # for you; never opened
    expires = 2026-12-31          # sooner than the usual 14 days; it cannot be later

Cards and feed topics expire 14 days after they were seen (docs/research/platforms.md: seasonal trends last one or
two weeks). These numbers are guesses, not measurements: the 14 days, MIN_RISE (how much more an article must be
read than a week earlier to count as a spike), and the words in SIGNALS that pair a topic with a format. A pairing
is an idea to look at, not a prediction of how a video will do.
"""
from __future__ import annotations

import http.client
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ElementTree
from dataclasses import dataclass, field
from datetime import date, timedelta
from email.utils import parsedate_to_datetime
from pathlib import Path

GOOGLE_URL = "https://trends.google.com/trending/rss?geo={geo}"
WIKIMEDIA_URL = "https://wikimedia.org/api/rest_v1/metrics/pageviews/top/{wiki}/all-access/{day:%Y/%m/%d}"
USER_AGENT = "shorts-trends/1.0"
SOURCES = ("google", "wikimedia")

LIFETIME_DAYS = 14
MIN_RISE = 2.0          # a guess: read at least twice as much as a week earlier
KEEP = 25               # spikes kept from one day
MAX_BYTES = 5_000_000
TIMEOUT_S = 30

# Pages that lead the list every day or are not articles. Only English namespace names: another language's own
# special pages can slip through, and are dropped by the rise test unless they really did rise.
_NOT_ARTICLES = ("Special:", "Wikipedia:", "File:", "Portal:", "Help:", "Category:", "Template:", "Talk:", "User:",
                 "Draft:", "Module:", "MediaWiki:")

# Words that hint at a format, first match wins.
SIGNALS = (
    ("this_or_that", r"\bvs\b|\bversus\b|\bthis or that\b"),
    ("how_to", r"\bhow to\b|\btutorial\b|\brecipes?\b|\bdiy\b|\bhacks?\b"),
    ("year_recap", r"\brecap\b|\bwrapped\b|\byear in\b"),
    ("before_after", r"\bbefore and after\b|\bmakeover\b|\bglow ?up\b|\btransformation\b|\brestoration\b"),
    ("myth_vs_fact", r"\bmyths?\b|\bfacts?\b|\bhoax\b|\bdebunk"),
    ("countdown", r"\btop \d+\b|\bbest\b|\bworst\b|\brank(ed|ing)\b"),
    ("scale_comparison", r"\bbiggest\b|\blargest\b|\btallest\b|\bsmallest\b|\bsizes?\b"),
    ("quiz", r"\bquiz\b|\bguess\b|\btrivia\b"),
)
GENERAL = ("countdown", "quiz", "this_or_that", "myth_vs_fact")     # they fit any theme; taken by turns

_CARD_KEYS = ("topic", "seen", "platform", "theme", "format", "hook", "notes", "url", "expires")


class Unavailable(Exception):
    """A source could not be reached, so it is skipped."""

    def __init__(self, why: str, code: int | None = None):
        super().__init__(why)
        self.code = code


@dataclass
class Topic:
    topic: str
    source: str                 # "google", "wikimedia" or "card"
    seen: date
    note: str = ""              # what was measured
    weight: float = 0.0         # orders the topics of one source only
    expires: date | None = None
    platform: str = ""
    theme: str = ""
    format: str = ""
    hook: str = ""
    path: str = ""
    also: list = field(default_factory=list)       # other sources that have the same topic

    @property
    def until(self) -> date:
        usual = self.seen + timedelta(days=LIFETIME_DAYS)
        return min(usual, self.expires) if self.expires else usual

    def live(self, today: date) -> bool:
        return today <= self.until


def clean(text, limit: int = 200) -> str:
    """One line of printable text: what a feed says is shown in a terminal and written into files."""
    text = " ".join(str(text or "").split())
    return "".join(c for c in text if c.isprintable() or c in "\u200c\u200d")[:limit].strip()


def _key(text: str) -> str:
    return " ".join(text.replace("_", " ").casefold().split())


def check_region(source: str, region: str) -> str:
    if source == "google":
        region = region.upper()
        if not re.fullmatch(r"[A-Z]{2}(-[A-Z0-9]{1,3})?", region):
            raise ValueError(f"--geo takes a country code such as US or GB, not {region!r}")
    else:
        region = region.lower()
        if not re.fullmatch(r"[a-z][a-z0-9-]*\.[a-z]+", region):
            raise ValueError(f"--wiki takes a project such as en.wikipedia, not {region!r}")
    return region


# ---- fetching -----------------------------------------------------------------------------------------------------

def _get(url: str, contact: str = "") -> bytes:
    if os.environ.get("SHORTS_OFFLINE"):
        raise Unavailable("SHORTS_OFFLINE is set")
    agent = f"{USER_AGENT} ({contact})" if contact else USER_AGENT
    try:
        request = urllib.request.Request(url, headers={"User-Agent": agent})
        with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
            data = response.read(MAX_BYTES + 1)
    except urllib.error.HTTPError as error:
        raise Unavailable(f"the server answered {error.code}", error.code) from error
    except (urllib.error.URLError, http.client.HTTPException, OSError) as error:
        raise Unavailable(f"could not be reached: {getattr(error, 'reason', error)}") from error
    if len(data) > MAX_BYTES:
        raise ValueError(f"the answer is over {MAX_BYTES} bytes")
    return data


def _traffic(text: str) -> int:
    match = re.match(r"\s*([\d.,]+)\s*([KM]?)", text.upper())
    if not match:
        return 0
    number, unit = match.groups()
    try:
        value = float(number.replace(",", ""))
    except ValueError:
        return 0
    return int(value * {"": 1, "K": 1_000, "M": 1_000_000}[unit])


def parse_google(data: bytes, today: date) -> list[Topic]:
    if b"<!DOCTYPE" in data or b"<!ENTITY" in data:
        raise ValueError("the answer is not a plain RSS feed")
    try:
        root = ElementTree.fromstring(data)
    except ElementTree.ParseError as error:
        raise ValueError(f"the answer is not RSS: {error}") from error
    topics = []
    for item in root.iter("item"):
        values = {child.tag.rsplit("}", 1)[-1]: (child.text or "") for child in item}
        title = clean(values.get("title"))
        if not title:
            continue
        try:
            seen = min(parsedate_to_datetime(values.get("pubDate", "")).date(), today)
        except (TypeError, ValueError):
            seen = today
        traffic = clean(values.get("approx_traffic"), 20)
        topics.append(Topic(title, "google", seen, f"{traffic} searches" if traffic else "rising search",
                            _traffic(traffic)))
    if not topics:
        raise ValueError("the feed holds no topics")
    return topics


def parse_views(data: bytes) -> dict[str, int]:
    """Article -> views, from one day of the "top" endpoint."""
    try:
        articles = json.loads(data)["items"][0]["articles"]
        views = {str(a["article"]): int(a["views"]) for a in articles}
    except (ValueError, KeyError, IndexError, TypeError) as error:
        raise ValueError("the answer is not a list of top articles") from error
    if not views:
        raise ValueError("the list of top articles is empty")
    return views


def spikes(now: dict[str, int], before: dict[str, int], day: date) -> list[Topic]:
    """Articles read at least MIN_RISE times as much as in `before`. One that was not in that list had at most
    as many views as its last entry, so its rise is a lower bound."""
    floor = max(min(before.values()), 1)
    found = []
    for article, views in now.items():
        if article == "Main_Page" or article.startswith(_NOT_ARTICLES):
            continue
        then = before.get(article)
        rise = views / max(then if then is not None else floor, 1)
        if rise < MIN_RISE:
            continue
        times = f"{rise:.1f}x" if then is not None else f"at least {rise:.1f}x"
        found.append(Topic(clean(article.replace("_", " ")), "wikimedia", day,
                           f"{views:,} views, {times} a week earlier", rise))
    found.sort(key=lambda t: (-t.weight, t.topic))
    return [t for t in found if t.topic][:KEEP]


def fetch_google(geo: str, today: date) -> list[Topic]:
    return parse_google(_get(GOOGLE_URL.format(geo=urllib.parse.quote(geo))), today)


def fetch_wikimedia(wiki: str, today: date) -> list[Topic]:
    """Spikes on the latest day that has numbers: yesterday, or up to two days before while they are being made."""
    contact = clean(os.environ.get("SHORTS_CONTACT"))      # Wikimedia asks for it, so only Wikimedia gets it
    for back in (1, 2, 3):
        day = today - timedelta(days=back)
        try:
            data = _get(WIKIMEDIA_URL.format(wiki=wiki, day=day), contact)
            break
        except Unavailable as error:
            if error.code != 404 or back == 3:
                raise
    now = parse_views(data)
    before = parse_views(_get(WIKIMEDIA_URL.format(wiki=wiki, day=day - timedelta(days=7)), contact))
    return spikes(now, before, day)


def _folder(path: Path) -> Path:
    """Make a folder inside the trends folder. A trends folder keeps itself out of git, made here or by hand;
    a folder that holds anything else (`--dir .`) is never ignored as a whole."""
    path.mkdir(parents=True, exist_ok=True)
    root = path.parent
    ignore = root / ".gitignore"
    if not ignore.exists() and {p.name for p in root.iterdir()} <= {"cards", "feeds", ".DS_Store"}:
        ignore.write_text("*\n", encoding="utf-8")
    return path


def fetch(source: str, region: str, folder: Path, today: date) -> tuple[Path, list[Topic]]:
    """Read one source and keep what it said. Raises Unavailable (skipped) or ValueError (a bad answer); an
    earlier file of the same day then stays as it was."""
    region = check_region(source, region)
    read = {"google": fetch_google, "wikimedia": fetch_wikimedia}[source]
    topics = read(region, today)
    path = _folder(folder / "feeds") / f"{source}-{region}-{today.isoformat()}.json"
    data = {"source": source, "region": region, "fetched": today.isoformat(),
            "topics": [{"topic": t.topic, "seen": t.seen.isoformat(), "note": t.note, "weight": t.weight}
                       for t in topics]}
    partial = path.with_suffix(".part")
    partial.write_text(json.dumps(data, indent=1), encoding="utf-8")
    os.replace(partial, path)
    return path, topics


# ---- reading what is there ----------------------------------------------------------------------------------------

def feed_topics(folder: Path) -> tuple[list[Topic], list[str]]:
    """Every topic of every feed file, and what could not be read."""
    topics, problems = [], []
    for path in sorted((folder / "feeds").glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            source = data["source"]
            if source not in SOURCES:
                raise ValueError(f"unknown source {source!r}")
            found = [Topic(clean(t["topic"]), source, date.fromisoformat(t["seen"]), clean(t.get("note")),
                           float(t.get("weight", 0)), path=str(path)) for t in data["topics"]]
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            problems.append(f"{path}: {type(error).__name__}: {error}")
            continue
        topics += found
    return topics, problems


def read_card(path: Path, today: date, formats) -> Topic:
    """One hand-written card. ValueError says what is wrong with it."""
    try:
        import tomllib
    except ImportError as error:        # Python 3.10 and older
        raise ValueError("reading trend cards needs Python 3.11 or newer") from error
    data = tomllib.loads(path.read_text(encoding="utf-8-sig"))
    unknown = sorted(set(data) - set(_CARD_KEYS))
    if unknown:
        raise ValueError(f"unknown key {', '.join(unknown)}; a card has: {', '.join(_CARD_KEYS)}")
    days = {}
    for key in ("seen", "expires"):
        value = data.get(key)
        if value is not None and type(value) is not date:       # a datetime is a date too, and is not wanted
            raise ValueError(f"{key} must be a date written without quotes, such as {today.isoformat()}")
        days[key] = value
    for key in set(data) - set(days):
        if not isinstance(data[key], str):
            raise ValueError(f"{key} must be text in quotes")
    words = {key: clean(data.get(key)) for key in ("topic", "platform", "theme", "format", "hook", "notes")}
    if not words["topic"] or days["seen"] is None:
        raise ValueError("a card needs a topic and the day it was seen")
    if days["seen"] > today:
        raise ValueError(f"seen is {days['seen']}, which has not come yet")
    if words["format"] and words["format"] not in formats:
        raise ValueError(f"no format called {words['format']!r}; there are: {', '.join(sorted(formats))}")
    return Topic(words["topic"], "card", days["seen"], words["notes"], expires=days["expires"],
                 platform=words["platform"], theme=words["theme"], format=words["format"], hook=words["hook"],
                 path=str(path))


def cards(folder: Path, today: date, formats) -> tuple[list[Topic], list[str]]:
    """Every card that can be read, and what is wrong with the others."""
    found, problems = [], []
    for path in sorted((folder / "cards").glob("*.toml")):
        try:
            found.append(read_card(path, today, formats))
        except (OSError, ValueError) as error:
            problems.append(f"{path}: {error}")
    return found, problems


def write_card(folder: Path, topic: str, today: date, **words) -> Path:
    """Start a card: what is given is filled in, the rest is there as a comment to fill."""
    topic = clean(topic)
    if not topic:
        raise ValueError("a card needs a topic")
    slug = "-".join("".join(c if c.isalnum() else " " for c in topic.casefold()).split())[:40].strip("-") or "card"
    lines = [f"topic = {json.dumps(topic, ensure_ascii=False)}",
             f"seen = {today.isoformat()}     # the day you saw it; the card expires {LIFETIME_DAYS} days later"]
    examples = {"platform": "tiktok", "theme": "", "format": "countdown", "hook": "", "notes": "", "url": ""}
    for key, example in examples.items():
        value = clean(words.get(key))
        lines.append(f"{key} = {json.dumps(value, ensure_ascii=False)}" if value else f'# {key} = "{example}"')
    path = _folder(folder / "cards") / f"{today.isoformat()}-{slug}.toml"
    try:
        with open(path, "x", encoding="utf-8") as out:
            out.write("\n".join(lines) + "\n")
    except FileExistsError as error:
        raise ValueError(f"{path} is already there; edit it") from error
    return path


# ---- suggestions --------------------------------------------------------------------------------------------------

def ranked(found_cards: list[Topic], found_feeds: list[Topic], today: date) -> list[Topic]:
    """The live topics, each once: your cards (newest first), then topics both feeds have, then the two feeds
    by turns, each newest first and then by what it measured. A card takes the place of a feed topic of the same
    name."""
    feeds: dict[tuple, Topic] = {}
    for topic in sorted((t for t in found_feeds if t.live(today)), key=lambda t: t.seen):
        feeds[(topic.source, _key(topic.topic))] = topic                    # the newest sighting speaks
    queues = [sorted((t for t in feeds.values() if t.source == source),
                     key=lambda t: (-t.seen.toordinal(), -t.weight, t.topic))
              for source in SOURCES]
    turns = [queue[i] for i in range(max(map(len, queues), default=0)) for queue in queues if i < len(queue)]

    chosen: dict[str, Topic] = {}
    for card in sorted((c for c in found_cards if c.live(today)), key=lambda c: (-c.seen.toordinal(), c.path)):
        chosen.setdefault(_key(card.topic), card)
    others: dict[str, Topic] = {}
    for topic in turns:
        first = chosen.get(_key(topic.topic)) or others.setdefault(_key(topic.topic), topic)
        if topic is not first and topic.source != first.source and topic.source not in first.also:
            first.also.append(topic.source)
    return [*chosen.values(), *sorted(others.values(), key=lambda t: not t.also)]       # a stable sort


def pair(topic: Topic, formats, turn: int) -> tuple[str, str]:
    """The format suggested for a topic, and why. `turn` counts the topics that gave no hint."""
    if topic.format:
        return topic.format, "your card names it"
    words = _key(" ".join((topic.topic, topic.theme, topic.hook, topic.note if topic.source == "card" else "")))
    for ident, pattern in SIGNALS:
        match = re.search(pattern, words)
        if match and ident in formats:
            return ident, f"it says {match.group(0)!r}"
    general = [ident for ident in GENERAL if ident in formats] or sorted(formats)
    return general[turn % len(general)], "no hint in the words: a format that fits any theme, by turns"


def suggest(topics: list[Topic], formats: dict, count: int) -> list[dict]:
    """Theme and format pairs for the first `count` topics. `formats`: id -> Format, as the registry has them."""
    found, turn = [], 0
    for topic in topics[:count]:
        if not formats:
            break
        ident, why = pair(topic, formats, turn)
        turn += why.startswith("no hint")
        found.append({"theme": topic.theme or topic.topic, "topic": topic.topic, "format": ident, "why": why,
                      "needs": list(formats[ident].needs), "source": topic.source, "also": topic.also,
                      "platform": topic.platform, "measured": "" if topic.source == "card" else topic.note,
                      "hook": topic.hook, "seen": topic.seen.isoformat(), "until": topic.until.isoformat()})
    return found

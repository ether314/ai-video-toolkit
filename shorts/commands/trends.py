"""python shorts.py trends fetch | card <topic> | list | suggest

    fetch      read the public feeds: Google Trends "Trending now" (--geo US) and Wikimedia pageview spikes
               (--wiki en.wikipedia). --source names only one of them
    card       start a trend card for something you saw while browsing, to edit by hand
    list       every card and every live feed topic, and the cards that have expired
    suggest    theme and format pairs from what has not expired (--count 5, --json)

All take --dir (default ./trends) and --date YYYY-MM-DD (default today). shorts/trends.py says what a card holds,
which sources are read and which numbers are guesses.

Exit 0: done. 1: a source was skipped or its answer was bad, a card or feed file could not be read (the others are
still used), or there was nothing to suggest. 2: the request was wrong.
"""
from __future__ import annotations

import json
import shlex
from datetime import date
from pathlib import Path

from shorts import trends
from shorts.formats import registry as formats

_CAUTION = ("Look each topic up before using it: some are news, deaths or real people. "
            "Never invent news or imitate a person.")

# Formats that `make` refuses with only files and a title: the argument they need, and what to do before running it.
_ROUNDS = ("--option rounds=rounds.json", "write rounds.json; the format's file in shorts/formats shows what goes in it")
_ALSO = {
    "quiz": _ROUNDS,
    "this_or_that": _ROUNDS,
    "myth_vs_fact": _ROUNDS,
    "how_to": ("--text='<step 1> | <step 2>'",
               "put your own words in --text, one line per step (every file but the result, which is the last one)"),
    "photo_slideshow": ("--text='<line 1> | <line 2>'", "put your own words in --text, one line per photo"),
    "scale_comparison": ("--text='<thing 1> | <thing 2>'", "put your own words in --text, one line per file"),
    "year_recap": ("", "use at least three photos dated in one year (by EXIF or a file name such as 2026-03-14.jpg); "
                   "add --option year=YYYY if none has a date or they span years, and if any has no date, "
                   "--text='<line 1> | <line 2> | <line 3>' with one line per photo"),
}


def register(sub):
    p = sub.add_parser("trends", help="public trend feeds, your trend cards, and format ideas from them")
    actions = p.add_subparsers(dest="action", required=True)
    common = {"--dir": {"type": Path, "default": Path("trends"), "help": "the trends folder (default: ./trends)"},
              "--date": {"type": date.fromisoformat, "help": "YYYY-MM-DD, default today"}}

    def action(name: str, function, summary: str):
        parser = actions.add_parser(name, help=summary)
        for flag, options in common.items():
            parser.add_argument(flag, **options)
        parser.set_defaults(run=function)
        return parser

    f = action("fetch", run_fetch, "read the public feeds")
    f.add_argument("--source", choices=trends.SOURCES, action="append", help="only this one (may be repeated)")
    f.add_argument("--geo", default="US", help="country for Google Trends (default: US)")
    f.add_argument("--wiki", default="en.wikipedia", help="Wikimedia project (default: en.wikipedia)")

    c = action("card", run_card, "start a trend card")
    c.add_argument("topic")
    c.add_argument("--platform", help="where you saw it")
    c.add_argument("--theme")
    c.add_argument("--format", help="a format from `shorts.py list formats`")
    c.add_argument("--hook")
    c.add_argument("--notes")
    c.add_argument("--url")

    action("list", run_list, "show cards and live topics")

    s = action("suggest", run_suggest, "theme and format pairs")
    s.add_argument("--count", type=int, default=5)
    s.add_argument("--json", action="store_true", help="print the pairs as JSON")


def run_fetch(args) -> int:
    today = args.date or date.today()
    wanted = list(dict.fromkeys(args.source or trends.SOURCES))
    given = {"google": args.geo, "wikimedia": args.wiki}
    regions = {source: trends.check_region(source, given[source]) for source in wanted}     # before any request
    code = 0
    for source in wanted:
        try:
            path, topics = trends.fetch(source, regions[source], args.dir, today)
        except trends.Unavailable as error:
            print(f"{source}: skipped, nothing was read: {error}")
            code = 1
        except (ValueError, OSError) as error:
            print(f"{source}: failed: {error}")
            code = 1
        else:
            print(f"{source}: {len(topics)} topics -> {path}")
    return code


def run_card(args) -> int:
    if args.format and args.format not in formats.all():
        raise ValueError(f"no format called {args.format!r}; there are: {', '.join(formats.all())}")
    words = {key: getattr(args, key) for key in ("platform", "theme", "format", "hook", "notes", "url")}
    try:
        print(trends.write_card(args.dir, args.topic, args.date or date.today(), **words))
    except OSError as error:
        print(f"error: {error}")
        return 2
    return 0


def _read(args, today: date):
    found_cards, card_problems = trends.cards(args.dir, today, formats.all())
    found_feeds, feed_problems = trends.feed_topics(args.dir)
    return found_cards, found_feeds, card_problems + feed_problems


def run_list(args) -> int:
    today = args.date or date.today()
    found_cards, found_feeds, problems = _read(args, today)
    for title, source in (("cards", "card"), ("google", "google"), ("wikimedia", "wikimedia")):
        if source == "card":        # every card, also two on one topic: only `suggest` takes a topic once
            topics = sorted((c for c in found_cards if c.live(today)), key=lambda c: (-c.seen.toordinal(), c.path))
        else:
            topics = trends.ranked([], [t for t in found_feeds if t.source == source], today)
        print(f"{title} ({len(topics)} live):")
        for topic in topics:
            print(f"  {topic.topic}  [until {topic.until}]" + (f"  {topic.note}" if topic.note else ""))
    for card in found_cards:
        if not card.live(today):
            print(f"expired {card.until}: {card.topic} ({card.path})")
    for problem in problems:
        print(f"not read: {problem}")
    return 1 if problems else 0


def run_suggest(args) -> int:
    if args.count < 1:
        raise ValueError("--count must be at least 1")
    today = args.date or date.today()
    found_cards, found_feeds, problems = _read(args, today)
    pairs = trends.suggest(trends.ranked(found_cards, found_feeds, today), formats.all(), args.count)
    code = 1 if problems or not pairs else 0
    if args.json:
        print(json.dumps({"date": today.isoformat(), "suggestions": pairs, "not_read": problems}, indent=1))
        return code
    for problem in problems:
        print(f"not read: {problem}")
    if not pairs:
        print("nothing to suggest: no card or feed topic is live. Run `trends fetch` or write a card.")
        return code
    for number, found in enumerate(pairs, 1):
        source = f"your card ({found['platform']})" if found["source"] == "card" and found["platform"] else (
            "your card" if found["source"] == "card" else found["source"])
        if found["also"]:
            source += f", also on {' and '.join(found['also'])}"
        print(f"{number}. {found['theme']} -> {found['format']}")
        if found["theme"] != found["topic"]:
            print(f"   trend: {found['topic']}")
        print(f"   from {source}, seen {found['seen']}, until {found['until']}"
              + (f": {found['measured']}" if found["measured"] else ""))
        print(f"   why: {found['why']}")
        if found["hook"]:
            print(f"   hook: {found['hook']}")
        needs = f" (needs {' and '.join(found['needs'])})" if found["needs"] else ""
        title = shlex.quote(found["hook"] or found["theme"])
        argument, before = _ALSO.get(found["format"], ("", ""))
        if before:
            print(f"   first: {before}")
        argument = f" {argument}" if argument else ""
        print(f"   try: python shorts.py make {found['format']} --assets <your files> --title={title}{argument}{needs}")
    print(_CAUTION)
    return code

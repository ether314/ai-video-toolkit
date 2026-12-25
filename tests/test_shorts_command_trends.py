"""`shorts.py trends`: the two public feeds (against a local stand-in), trend cards, expiry and suggestions."""
from __future__ import annotations

import contextlib
import io
import json
import os
import shlex
import subprocess
import sys
import tempfile
import threading
import unittest
from datetime import date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from shorts import trends
from shorts.cli import build_parser, main
from shorts.commands import make
from shorts.commands.make import load_assets
from shorts.formats import make as build_format
from shorts.formats import registry as formats

TODAY = date(2026, 12, 25)

RSS = """<?xml version="1.0" encoding="UTF-8"?>
<rss xmlns:ht="https://trends.google.com/trending/rss" version="2.0"><channel><title>Daily Search Trends</title>
<item><title>gift wrap hacks</title><ht:approx_traffic>2,000+</ht:approx_traffic>
<pubDate>Thu, 24 Dec 2026 06:00:00 -0800</pubDate></item>
<item><title>snow storm</title><ht:approx_traffic>50K+</ht:approx_traffic>
<pubDate>Fri, 25 Dec 2026 01:00:00 -0800</pubDate></item>
<item><title>Winter   Solstice\x7f</title><ht:approx_traffic>500+</ht:approx_traffic></item>
</channel></rss>"""


def views(**articles) -> bytes:
    rows = [{"article": name, "views": count, "rank": i} for i, (name, count) in enumerate(articles.items(), 1)]
    return json.dumps({"items": [{"articles": rows}]}).encode()


NOW = views(Main_Page=9_000_000, Winter_solstice=80_000, Steady=50_000, Brand_new=30_000, **{"Special:Search": 900_000})
WEEK_AGO = views(Main_Page=9_000_000, Winter_solstice=10_000, Steady=49_000, Filler=5_000)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        self.server.seen.append((self.path, self.headers.get("User-Agent")))
        code, body = self.server.answers.get(self.path, (404, b"not here"))
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class Base(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name) / "trends"

    def run_cli(self, *argv, day=TODAY) -> tuple[int, str]:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = main(["trends", *argv, "--dir", str(self.dir), "--date", day.isoformat()])
        return code, out.getvalue()

    def card(self, name: str, text: str) -> Path:
        path = self.dir / "cards" / f"{name}.toml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def pairs(self, *argv, day=TODAY) -> list[dict]:
        _, out = self.run_cli("suggest", "--json", "--count", "50", *argv, day=day)
        return json.loads(out)["suggestions"]


class FetchTest(Base):
    def setUp(self):
        super().setUp()
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.seen = []
        server.answers = {"/rss?geo=US": (200, RSS.encode()),
                          "/top/en.wikipedia/2026/12/24": (200, NOW),
                          "/top/en.wikipedia/2026/12/17": (200, WEEK_AGO)}
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.server = server
        base = f"http://127.0.0.1:{server.server_port}"
        for patch in (mock.patch.object(trends, "GOOGLE_URL", base + "/rss?geo={geo}"),
                      mock.patch.object(trends, "WIKIMEDIA_URL", base + "/top/{wiki}/{day:%Y/%m/%d}"),
                      mock.patch.dict(os.environ, {"no_proxy": "127.0.0.1", "SHORTS_OFFLINE": "",
                                                   "SHORTS_CONTACT": ""})):
            patch.start()
            self.addCleanup(patch.stop)

    def saved(self, source: str) -> list[dict]:
        [path] = (self.dir / "feeds").glob(f"{source}-*.json")
        return json.loads(path.read_text(encoding="utf-8"))["topics"]

    def test_google_feed_is_read_and_kept(self):
        code, out = self.run_cli("fetch", "--source", "google", "--geo", "us")
        self.assertEqual(code, 0, out)
        topics = {t["topic"]: t for t in self.saved("google")}
        self.assertEqual(set(topics), {"gift wrap hacks", "snow storm", "Winter Solstice"})
        self.assertEqual(topics["snow storm"]["weight"], 50_000)
        self.assertEqual(topics["gift wrap hacks"]["seen"], "2026-12-24")
        self.assertEqual(topics["gift wrap hacks"]["note"], "2,000+ searches")
        self.assertEqual(self.server.seen, [("/rss?geo=US", "shorts-trends/1.0")])
        self.assertEqual((self.dir / ".gitignore").read_text(), "*\n")

    def test_pageview_spikes_are_what_rose(self):
        code, out = self.run_cli("fetch", "--source", "wikimedia")
        self.assertEqual(code, 0, out)
        topics = self.saved("wikimedia")
        self.assertEqual([t["topic"] for t in topics], ["Winter solstice", "Brand new"])      # not Steady
        self.assertEqual(topics[0]["weight"], 8.0)
        self.assertIn("8.0x", topics[0]["note"])
        self.assertIn("at least 6.0x", topics[1]["note"])       # 30,000 over the smallest of the list a week ago
        self.assertEqual({agent for _, agent in self.server.seen}, {"shorts-trends/1.0"})

    def test_a_trends_folder_made_by_hand_is_ignored_too(self):
        (self.dir / "cards").mkdir(parents=True)
        (self.dir / "cards" / "mine.toml").write_text('topic = "a"\nseen = 2026-12-25\n', encoding="utf-8")
        self.assertEqual(self.run_cli("fetch", "--source", "google")[0], 0)
        self.assertEqual((self.dir / ".gitignore").read_text(), "*\n")

    def test_a_day_that_is_not_ready_falls_back(self):
        self.server.answers["/top/en.wikipedia/2026/12/23"] = self.server.answers.pop("/top/en.wikipedia/2026/12/24")
        self.server.answers["/top/en.wikipedia/2026/12/16"] = self.server.answers.pop("/top/en.wikipedia/2026/12/17")
        code, out = self.run_cli("fetch", "--source", "wikimedia")
        self.assertEqual(code, 0, out)
        self.assertEqual({t["seen"] for t in self.saved("wikimedia")}, {"2026-12-23"})

    def test_a_source_that_cannot_be_read_is_skipped_not_passed(self):
        del self.server.answers["/top/en.wikipedia/2026/12/17"]          # no baseline: spikes cannot be measured
        self.server.answers["/rss?geo=US"] = (429, b"slow down")
        code, out = self.run_cli("fetch")
        self.assertEqual(code, 1, out)
        self.assertIn("google: skipped, nothing was read: the server answered 429", out)
        self.assertIn("wikimedia: skipped", out)
        self.assertFalse((self.dir / "feeds").exists())

    def test_a_bad_answer_fails_and_keeps_what_was_there(self):
        self.assertEqual(self.run_cli("fetch", "--source", "google")[0], 0)
        before = self.saved("google")
        for body in (b"<html>sorry", b"<rss><channel></channel></rss>",
                     b'<!DOCTYPE rss [<!ENTITY a "aaaa">]><rss><item><title>&a;</title></item></rss>'):
            self.server.answers["/rss?geo=US"] = (200, body)
            code, out = self.run_cli("fetch", "--source", "google")
            self.assertEqual(code, 1, out)
            self.assertIn("google: failed", out)
            self.assertEqual(self.saved("google"), before)

    def test_offline_asks_nobody(self):
        with mock.patch.dict(os.environ, {"SHORTS_OFFLINE": "1"}):
            code, out = self.run_cli("fetch")
        self.assertEqual(code, 1)
        self.assertEqual(out.count("skipped"), 2, out)
        self.assertEqual(self.server.seen, [])

    def test_a_contact_is_sent_to_wikimedia_only(self):
        with mock.patch.dict(os.environ, {"SHORTS_CONTACT": "someone@example.org"}):
            self.assertEqual(self.run_cli("fetch")[0], 0)
        agents = {(path.split("/")[1].split("?")[0], agent) for path, agent in self.server.seen}
        self.assertEqual(agents, {("rss", "shorts-trends/1.0"),
                                  ("top", "shorts-trends/1.0 (someone@example.org)")})

    def test_a_wrong_region_is_refused_before_any_request(self):
        for argv in (("--geo", "US&x=1"), ("--wiki", "../../x")):
            code, out = self.run_cli("fetch", *argv)
            self.assertEqual(code, 2, out)
        self.assertEqual(self.server.seen, [])

    def test_fetched_topics_are_suggested_and_the_shared_one_leads(self):
        self.assertEqual(self.run_cli("fetch")[0], 0)
        found = self.pairs()
        self.assertEqual(found[0]["topic"], "Winter solstice")
        self.assertEqual(found[0]["also"], ["google"])
        self.assertEqual([p["topic"] for p in found[1:]], ["snow storm", "Brand new", "gift wrap hacks"])   # newest first
        self.assertEqual(found[3]["format"], "how_to")                        # "hacks"
        self.assertEqual(self.pairs(day=date(2027, 1, 20)), [])               # all of them have expired


class CardTest(Base):
    def test_a_started_card_is_read_back(self):
        topic = 'He said "cats vs dogs" \\ ok'
        code, out = self.run_cli("card", topic, "--platform", "tiktok")
        self.assertEqual(code, 0, out)
        card = trends.read_card(Path(out.strip()), TODAY, formats.all())
        self.assertEqual((card.topic, card.seen, card.platform, card.format), (topic, TODAY, "tiktok", ""))
        code, out = self.run_cli("card", topic)
        self.assertEqual(code, 2, out)                                        # never overwritten
        self.assertEqual(self.run_cli("card", "x", "--format", "nope")[0], 2)

    def test_a_card_expires_after_14_days(self):
        self.card("old", 'topic = "old one"\nseen = 2026-12-10\n')
        self.card("edge", 'topic = "edge one"\nseen = 2026-12-11\n')
        self.card("short", 'topic = "short one"\nseen = 2026-12-20\nexpires = 2026-12-24\n')
        self.card("long", 'topic = "long one"\nseen = 2026-12-01\nexpires = 2027-12-01\n')
        self.assertEqual([p["topic"] for p in self.pairs()], ["edge one"])
        code, out = self.run_cli("list")
        self.assertEqual(code, 0, out)
        for name in ("old one", "short one", "long one"):
            self.assertRegex(out, rf"expired \S+ {name}")

    def test_a_broken_card_is_named_and_the_others_are_used(self):
        self.card("good", 'topic = "fine"\nseen = 2026-12-25\n')
        broken = {"syntax": "topic = fine", "no-date": 'topic = "a"', "text-date": 'topic = "a"\nseen = "2026-12-25"',
                  "future": 'topic = "a"\nseen = 2027-01-01', "typo": 'topic = "a"\nseen = 2026-12-25\nformt = "quiz"',
                  "format": 'topic = "a"\nseen = 2026-12-25\nformat = "nope"',
                  "number": "topic = 5\nseen = 2026-12-25"}
        for name, text in broken.items():
            self.card(name, text)
        code, out = self.run_cli("suggest")
        self.assertEqual(code, 1, out)
        for name in broken:
            self.assertIn(f"{name}.toml", out)
        self.assertIn("1. fine ->", out)


    def test_a_folder_with_other_things_in_it_is_not_ignored(self):
        self.dir.mkdir()
        (self.dir / "work.txt").write_text("mine", encoding="utf-8")
        self.assertEqual(self.run_cli("card", "x")[0], 0)
        self.assertFalse((self.dir / ".gitignore").exists())

    def test_list_shows_every_card_of_a_topic(self):
        self.card("a", 'topic = "pop quiz"\nseen = 2026-12-25\n')
        self.card("b", 'topic = "Pop Quiz"\nseen = 2026-12-24\nplatform = "tiktok"\n')
        code, out = self.run_cli("list")
        self.assertEqual(code, 0, out)
        self.assertIn("cards (2 live):", out)
        self.assertIn("pop quiz", out)
        self.assertIn("Pop Quiz", out)


class HintTest(Base):
    """The printed `try:` command, with files put in, is one its format takes. The video is planned, not rendered."""

    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.media = Path(temp.name)
        for name, color in (("a.png", "red"), ("b.png", "green"), ("c.png", "blue"), ("walk.mp4", "gray"),
                            ("2026-01-05.png", "red"), ("2026-02-05.png", "green"), ("2026-03-05.png", "blue")):
            length = ["-t", "4", "-r", "10"] if name.endswith(".mp4") else ["-frames:v", "1"]
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"color={color}:s=270x480", *length,
                            str(cls.media / name)], check=True)

    def test_the_hint_has_what_its_format_needs(self):
        rounds = {"quiz": {"question": "Which?", "answer": "This"}, "this_or_that": {"a": "Tea", "b": "Coffee"},
                  "myth_vs_fact": {"claim": "Cats swim", "verdict": "fact"}}
        files = {"how_to": ("a.png", "b.png", "c.png"), "photo_slideshow": ("a.png", "b.png"),
                 "scale_comparison": ("a.png", "b.png"), "pov_caption": ("walk.mp4",),
                 "year_recap": ("2026-01-05.png", "2026-02-05.png", "2026-03-05.png"),
                 **{ident: ("a.png",) for ident in rounds}}
        home = os.getcwd()
        self.addCleanup(os.chdir, home)
        os.chdir(self.dir.parent)                               # where rounds.json is looked for
        for ident, names in files.items():
            with self.subTest(format=ident):
                card = self.card("one", f'topic = "desks"\nseen = 2026-12-25\nformat = "{ident}"\n')
                code, out = self.run_cli("suggest")
                self.assertEqual(code, 0, out)
                card.unlink()
                if ident in rounds:
                    self.assertIn("first: write rounds.json", out)
                    Path("rounds.json").write_text(json.dumps([rounds[ident]]), encoding="utf-8")
                [line] = [line for line in out.splitlines() if "try:" in line]
                argv = shlex.split(line.split("shorts.py ", 1)[1].split(" (needs")[0]
                                   .replace("<your files>", "FILES"))
                at = argv.index("FILES")
                argv[at:at + 1] = [str(self.media / name) for name in names]
                self.assertTrue(self.planned(argv).clips)
                if ident == "year_recap":       # photos with no date: what the `first:` line says to add
                    self.assertIn("first: use at least three photos dated in one year", out)
                    at = argv.index(str(self.media / names[0]))
                    argv[at:at + len(names)] = [str(self.media / name) for name in ("a.png", "b.png", "c.png")]
                    self.assertTrue(self.planned([*argv, "--option", "year=2026", "--text=One | Two | Three"]).clips)

    def planned(self, argv):
        args = build_parser().parse_args(argv)
        return build_format(args.format, load_assets(args.assets), {**make._options(args), "seed": 0})


class SuggestTest(Base):
    def test_cards_lead_and_pairs_say_why(self):
        self.card("a", 'topic = "desk tour"\nseen = 2026-12-24\nformat = "before_after"\ntheme = "home office"\n')
        self.card("b", 'topic = "cats vs dogs"\nseen = 2026-12-23\n')
        self.card("c", 'topic = "lighthouses"\nseen = 2026-12-22\n')
        self.card("d", 'topic = "volcanoes"\nseen = 2026-12-21\n')
        found = self.pairs()
        self.assertEqual([(p["theme"], p["format"]) for p in found[:2]],
                         [("home office", "before_after"), ("cats vs dogs", "this_or_that")])
        self.assertEqual(found[0]["why"], "your card names it")
        self.assertIn("vs", found[1]["why"])
        self.assertNotEqual(found[2]["format"], found[3]["format"])          # themes with no hint take turns
        self.assertEqual(found[0]["needs"], list(formats.get("before_after").needs))
        for pair in found:
            self.assertIn(pair["format"], formats.all())

    def test_a_title_cannot_run_anything_when_pasted(self):
        self.card("a", "topic = \"-x'; rm -rf ~ #\"\nseen = 2026-12-25\n")
        code, out = self.run_cli("suggest")
        self.assertEqual(code, 0, out)
        [line] = [line for line in out.splitlines() if "try:" in line]
        self.assertIn("--title=-x'; rm -rf ~ #", shlex.split(line.split("<your files>")[1].split(" (needs")[0]))

    def test_nothing_to_suggest_is_not_a_pass(self):
        code, out = self.run_cli("suggest")
        self.assertEqual(code, 1)
        self.assertIn("nothing to suggest", out)
        self.assertFalse(self.dir.exists())

    def test_a_damaged_feed_file_is_named(self):
        (self.dir / "feeds").mkdir(parents=True)
        (self.dir / "feeds" / "google-US-2026-12-25.json").write_text("[1]", encoding="utf-8")
        code, out = self.run_cli("suggest")
        self.assertEqual(code, 1)
        self.assertIn("not read", out)


if __name__ == "__main__":
    unittest.main()

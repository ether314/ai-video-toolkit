"""Trend collection: parsing what you paste or import, feeds, history and theme ranking. No network."""
from __future__ import annotations

import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from trends import brief, sources  # noqa: E402
from trends.records import Signal, count, theme  # noqa: E402
from trends.store import Store  # noqa: E402

FEED = b"""<?xml version="1.0"?><rss version="2.0"><channel>
<item><title>TikTok creators love #SnowDance this week</title><link>https://example.com/a</link>
<description>More on #SnowDance &#8211; and more.</description><pubDate>Mon, 21 Dec 2026 10:00:00 GMT</pubDate></item>
<item><title>A story about something else</title><link>https://example.com/b</link></item>
<item><title>TikTok news with a bad link</title><link>javascript:alert(1)</link></item>
</channel></rss>"""


class ParsingTest(unittest.TestCase):
    def test_counts(self):
        self.assertEqual([count(x) for x in ("12.3K", "4M", "1,204", "2B+", "", "abc", -1, True)],
                         [12300, 4_000_000, 1204, 2_000_000_000, None, None, None, None])

    def test_pasted_rows(self):
        rows = sources.parse_paste("1  #christmas  Entertainment  1.2M Posts  3.4B Views\n2\n# newyear\n800K Posts")
        self.assertEqual([(r.name, r.rank, r.posts, r.views) for r in rows],
                         [("christmas", 1, 1_200_000, 3_400_000_000), ("newyear", 2, 800_000, None)])
        self.assertTrue(all(r.authorization == "manual" for r in rows))
        self.assertEqual(sources.parse_paste("no hashtags here 12 Posts"), [])

    def test_csv_and_json_files(self):
        csv_rows = sources.parse_file("hashtag,views,rank\n#snow,1.5M,3\n", name="x.csv", region="US")
        self.assertEqual((csv_rows[0].name, csv_rows[0].views, csv_rows[0].rank, csv_rows[0].region),
                         ("snow", 1_500_000, 3, "US"))
        json_rows = sources.parse_file('[{"sound": "jingle"}, {"name": "x", "kind": "nonsense"}]', name="x.json")
        self.assertEqual([(r.kind, r.name) for r in json_rows], [("sound", "jingle")])
        with self.assertRaises(sources.SourceError):
            sources.parse_file("{broken", name="x.json")

    def test_files_saved_by_windows_editors_are_read_whole(self):
        rows = "#snow 1.2M views\n#caf\u00e9 900K views\n"
        with tempfile.TemporaryDirectory() as tmp:
            for encoding in ("utf-8", "utf-8-sig", "utf-16", "cp1252"):
                path = Path(tmp) / f"{encoding}.txt"
                path.write_text(rows, encoding=encoding)
                self.assertEqual(sources.read_text(path), rows, encoding)

    def test_a_signal_refuses_a_script_link(self):
        with self.assertRaises(ValueError):
            Signal(kind="headline", name="x", source="s", authorization="manual", observed_at="2026-12-23",
                   source_url="javascript:alert(1)")
        self.assertEqual(theme({"name": "A", "sources": [{"url": "javascript:x"}]})["sources"], [])


class FeedTest(unittest.TestCase):
    def test_only_tiktok_headlines_and_their_hashtags(self):
        found = sources.parse_feed(FEED, feed_name="demo")
        self.assertEqual([s.kind for s in found], ["headline", "hashtag", "headline"])
        self.assertEqual((found[0].observed_at, found[1].name), ("2026-12-21", "SnowDance"))
        self.assertEqual(found[2].source_url, "")

    def test_web_pages_and_entities_are_refused(self):
        for body in (b"<!DOCTYPE html><html></html>", b'<!DOCTYPE x [<!ENTITY a "b">]><rss/>', b"not xml"):
            with self.assertRaises(sources.SourceError):
                sources.parse_feed(body, feed_name="demo")

    def test_robots_rules_are_obeyed(self):
        fetched = []

        def fetch(url):
            fetched.append(url)
            if url.endswith("robots.txt"):
                return b"User-agent: *\nDisallow: /private/\n"
            return FEED

        signals, problems = sources.collect_feeds(
            [{"name": "open", "url": "https://a.example/feed"}, {"name": "shut", "url": "https://a.example/private/feed"}],
            fetch=fetch)
        self.assertTrue(signals)
        self.assertEqual(len(problems), 1)
        self.assertIn("robots.txt", problems[0])
        self.assertNotIn("https://a.example/private/feed", fetched)


class StoreTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = Store(Path(self.tmp.name), seed=None)

    def test_momentum_compares_two_days(self):
        for day, posts in (("2026-12-20", 100), ("2026-12-23", 150)):
            self.store.add(sources.parse_paste(f"#snow {posts} Posts", observed_at=day), "paste")
        row = self.store.momentum()[0]
        self.assertEqual((row["change"], row["change_basis"], row["days_seen"]), (0.5, "posts", 2))

    def test_themes_rank_by_freshness_sources_and_rising_hashtags(self):
        self.store.save_theme({"name": "Old", "sources": [{"url": "https://a.example/1", "date": "2026-10-01"}]})
        self.store.save_theme({"name": "New", "sources": [{"url": "https://a.example/2", "date": "2026-12-22"}]})
        today = date(2026, 12, 23)
        self.assertEqual([t["id"] for t in self.store.themes(today=today)], ["new", "old"])
        self.store.save_theme({"name": "Old", "hashtags": ["#Snow"],
                               "sources": [{"url": "https://a.example/1", "date": "2026-10-01"}]})
        for day, posts in (("2026-12-20", 100), ("2026-12-23", 300)):
            self.store.add(sources.parse_paste(f"#snow {posts} Posts", observed_at=day), "paste")
        ranked = self.store.themes(today=today)
        self.assertEqual(ranked[0]["id"], "old")
        self.assertEqual(ranked[0]["seen_in_your_data"], ["snow"])
        self.store.set_status("old", "ignored")
        self.assertEqual([t["id"] for t in self.store.themes(today=today)], ["new"])
        with self.assertRaises(KeyError):
            self.store.theme("missing")

    def paste(self, text, day, **more):
        self.store.add(sources.parse_paste(text, observed_at=day, **more), "paste")

    def test_a_mention_without_numbers_does_not_hide_the_numbers(self):
        self.paste("#snow 100 Posts", "2026-12-18")
        self.paste("#snow 150 Posts", "2026-12-20")
        self.paste("#snow", "2026-12-23")
        row = self.store.momentum()[0]
        self.assertEqual((row["posts"], row["change"], row["observed_at"], row["last_seen"], row["days_seen"]),
                         (150, 0.5, "2026-12-20", "2026-12-23", 3))

    def test_only_numbers_for_the_same_window_are_compared(self):
        self.paste("#snow 900 Posts", "2026-12-18", window="30d")
        self.paste("#snow 100 Posts", "2026-12-20", window="7d")
        row = self.store.momentum()[0]
        self.assertEqual((row["change"], row["window"]), (None, "7d"))
        self.paste("#snow 120 Posts", "2026-12-23", window="7d")
        self.assertEqual(self.store.momentum()[0]["change"], 0.2)

    def test_falling_and_stale_hashtags_add_nothing_to_a_theme(self):
        today = date(2026, 12, 23)
        self.store.save_theme({"name": "T", "hashtags": ["#snow"],
                               "sources": [{"url": "https://a.example/1", "date": "2026-12-22"}]})
        plain = self.store.themes(today=today)[0]["score"]
        self.paste("#snow 900 Posts", "2025-12-01")                       # a year old
        self.assertEqual(self.store.themes(today=today)[0]["score"], plain)
        self.paste("#snow 100 Posts", "2026-12-22")                       # falling
        ranked = self.store.themes(today=today)[0]
        self.assertEqual((ranked["score"], ranked["seen_in_your_data"]), (plain, []))
        self.paste("#snow 10 Posts", "2026-12-20", region="CA")           # rising in another region
        self.paste("#snow 30 Posts", "2026-12-22", region="CA")
        self.assertEqual(self.store.themes(today=today)[0]["seen_in_your_data"], ["snow"])

    def test_themes_named_in_other_alphabets_do_not_replace_each_other(self):
        for name in ("\u732b\u30c0\u30f3\u30b9", "\u0422\u0430\u043d\u0435\u0446", "AI \u732b", "AI \u72ac"):
            saved = self.store.save_theme({"name": name})
            self.assertTrue(saved["id"].isascii())
            self.assertEqual(self.store.theme(saved["id"])["name"], name)
            self.store.set_status(saved["id"], "ignored")          # saving again keeps the same id
        self.assertEqual(len(self.store.themes(include_ignored=True)), 4)

    def test_built_in_themes_load_and_make_prompts(self):
        themes = Store(Path(self.tmp.name)).themes()
        self.assertGreaterEqual(len(themes), 10)
        for item in themes:
            self.assertTrue(item["sources"], item["id"])
            self.assertTrue(4 <= brief.seconds_for(item) <= 30)
            prompt = brief.clip_prompt(item)
            self.assertIn("Nobody real is depicted", prompt)
            self.assertIn(item["name"], prompt)


if __name__ == "__main__":
    unittest.main()

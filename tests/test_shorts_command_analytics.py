"""`shorts.py analytics`: reading your own CSV exports, joining them to post kits and ranking them."""
from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from shorts import analytics

YOUTUBE = ["Content", "Video title", "Video publish time", "Duration", "Views", "Engaged views",
           "Average view duration", "Average percentage viewed (%)", "Thumbnail impressions", "Shares"]
TIKTOK = ["Video title", "Video link", "Post time", "Views", "Likes", "Comments", "Shares", "Avg watch time",
          "New followers"]
META = ["Description", "Publish time", "Duration (sec)", "Permalink", "Views", "Reach", "Likes", "Comments",
        "Shares", "Saves", "Follows"]


def write_csv(path: Path, header: list, *rows: list, encoding: str = "utf-8-sig") -> Path:
    with open(path, "w", newline="", encoding=encoding) as handle:
        csv.writer(handle).writerows([header, *rows])
    return path


class Folder(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name).resolve()


class Parsers(Folder):
    def test_youtube_table_skips_the_total_and_names_unread_columns(self):
        path = write_csv(self.folder / "Table data.csv", YOUTUBE,
                         ["Total", "", "", "", "5,000", "4000", "0:00:10", "50", "900", "40"],
                         ["abc123", "Cats at noon", "Dec 1, 2026", "20", "1,200", "900", "0:00:15", "75.5", "300",
                          "12"])
        export = analytics.read_export(path)
        self.assertEqual(export.platform, "youtube")
        self.assertEqual(export.problems, [])
        self.assertEqual(export.not_read, ["Engaged views", "Thumbnail impressions"])
        (post,) = export.posts
        self.assertEqual((post.id, post.title, post.published), ("abc123", "Cats at noon", date(2026, 12, 1)))
        self.assertEqual((post.views, post.shares, post.duration, post.avg_watch), (1200, 12, 20.0, 15.0))
        self.assertAlmostEqual(post.percent_viewed, 0.755)
        self.assertAlmostEqual(post.shares_per_view, 0.01)

    def test_tiktok_and_meta_by_alias(self):
        tiktok = analytics.read_export(write_csv(
            self.folder / "content.csv", TIKTOK,
            ["Dog tricks #dogs", "https://www.tiktok.com/@me/video/1", "2026-12-02 18:00", "500", "20", "1", "5",
             "8.5s", "3"]))
        meta = analytics.read_export(write_csv(
            self.folder / "meta.csv", META,
            ["Snow day", "12/13/2026 09:00", "15", "https://www.instagram.com/reel/x/", "800", "600", "30", "2",
             "6", "4", "1"]))
        self.assertEqual((tiktok.platform, meta.platform), ("tiktok", "instagram"))
        self.assertEqual((tiktok.posts[0].avg_watch, tiktok.posts[0].follows, tiktok.not_read), (8.5, 3, []))
        self.assertEqual((meta.posts[0].published, meta.posts[0].saves), (date(2026, 12, 13), 4))
        self.assertAlmostEqual(meta.posts[0].shares_per_reach, 0.01)

    def test_instagram_api_watch_time_is_milliseconds(self):
        export = analytics.read_export(write_csv(
            self.folder / "ig.csv", ["id", "caption", "timestamp", "views", "saved", "ig_reels_avg_watch_time"],
            ["17", "Hi", "2026-12-03T10:00:00+0000", "100", "2", "7500"]))
        self.assertEqual((export.platform, export.posts[0].avg_watch, export.posts[0].saves), ("instagram", 7.5, 2))

    def test_day_first_dates_are_told_by_the_file(self):
        export = analytics.read_export(write_csv(self.folder / "a.csv", ["Title", "Publish time", "Views"],
                                                 ["a", "03/04/2026", "1"], ["b", "25/04/2026", "1"]))
        self.assertEqual([p.published for p in export.posts], [date(2026, 4, 3), date(2026, 4, 25)])
        either = analytics.read_export(write_csv(self.folder / "b.csv", ["Title", "Publish time", "Views"],
                                                 ["a", "03/04/2026", "1"]))
        self.assertEqual(either.posts[0].published, date(2026, 3, 4))
        self.assertIn("month first", either.notes[0])

    def test_unreadable_values_are_named_and_left_empty(self):
        export = analytics.read_export(write_csv(
            self.folder / "a.csv", ["Video title", "Views", "Shares", "Publish time", "Avg watch time"],
            ["a", "1.2K", "-", "December 1", "soon"]))
        (post,) = export.posts
        self.assertEqual((post.views, post.shares, post.published, post.avg_watch), (None, None, None, None))
        self.assertEqual(len(export.problems), 3, export.problems)

    def test_a_cut_off_row_is_not_a_post(self):
        path = self.folder / "cut.csv"
        path.write_text("Video title,Views,Shares\nwhole,10,1\ncut,10", encoding="utf-8")
        export = analytics.read_export(path)
        self.assertEqual([p.title for p in export.posts], ["whole"])
        self.assertIn("row 3 was skipped", export.problems[0])

    def test_files_that_are_not_post_exports_are_refused(self):
        bad = {"empty.csv": b"", "book.xlsx": b"PK\x03\x04rest", "binary.csv": b"\x00\x01\x02",
               "latin.csv": "Title,Views\ncaf\xe9,1\n".encode("latin-1"),
               "quote.csv": b'Title,Views\n"never closed,1\n',
               "header.csv": b"Title,Views\n",
               "overview.csv": b"Date,Video views,Profile views,Likes\nDecember 1,10,1,1\n",
               "daily.csv": b"Date,Content,Video title,Views\n2026-12-01,a,b,1\n",
               "german.csv": b"Titel,Aufrufe\na,1\n",
               "nometric.csv": b"Title,Colour\na,red\n"}
        for name, data in bad.items():
            (self.folder / name).write_bytes(data)
            with self.subTest(name), self.assertRaises(ValueError):
                analytics.read_export(self.folder / name)

    def test_utf16_and_semicolons(self):
        path = self.folder / "a.csv"
        path.write_text("Video title;Views\nhi;5\n", encoding="utf-16")
        self.assertEqual(analytics.read_export(path).posts[0].views, 5)

    def test_the_same_post_twice_is_one(self):
        header = ["Video title", "Video link", "Views", "Shares", "Avg watch time"]
        link = "https://www.tiktok.com/@me/video/1"
        old = analytics.read_export(write_csv(self.folder / "old.csv", header, ["a", link, "100", "4", "9"]))
        new = analytics.read_export(write_csv(self.folder / "new.csv", header,
                                              ["a", link + "?from=x", "200", "6", ""]))
        (post,), repeats = analytics.merge(old.posts + new.posts)
        self.assertEqual((repeats, post.views, post.shares, post.avg_watch), (1, 200, 6, 9.0))
        self.assertAlmostEqual(post.shares_per_view, 0.03)


if __name__ == "__main__":
    unittest.main()

"""`shorts.py analytics`: reading your own CSV exports, joining them to post kits and ranking them."""
from __future__ import annotations

import contextlib
import csv
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from shorts import analytics, originality, postkit
from shorts.cli import main
from shorts_media import make_video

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


def item(title="", platform="tiktok", **known) -> analytics.Item:
    return analytics.Item(platform, "a.csv", 2, title=title, **known)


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

    def test_a_dot_before_three_digits_is_not_read_as_a_decimal(self):
        path = self.folder / "eu.csv"
        path.write_text("Video title;Views;Shares;ig_reels_avg_watch_time\n"
                        "a;1.000;5;7.500\nb;12.000;40;7500\nc;120.000;1.000;7500.5\nd;3.00;1.0;900\n",
                        encoding="utf-8")
        export = analytics.read_export(path)
        self.assertEqual([p.views for p in export.posts], [None, None, None, 3])
        self.assertEqual([p.shares for p in export.posts], [5, 40, None, 1])
        self.assertEqual([p.avg_watch for p in export.posts], [None, 7.5, 7.5005, 0.9])
        self.assertEqual(len(export.problems), 5, export.problems)
        self.assertIn("row 2: Views '1.000' was not read", export.problems)
        self.assertIn("row 2: ig_reels_avg_watch_time '7.500' was not read", export.problems)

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

    def test_a_repeat_is_told_by_its_words_and_an_unread_date(self):
        header = ["Video title", "Post time", "Views"]
        export = analytics.read_export(write_csv(self.folder / "a.csv", header, ["a", "December 1", "10"],
                                                 ["a", "December 1", "20"], ["a", "December 2", "5"]), "tiktok")
        posts, repeated = analytics.merge(export.posts)
        self.assertEqual((repeated, [p.views for p in posts]), ([], [10, 20, 5]))
        later = analytics.read_export(write_csv(self.folder / "b.csv", header, ["a", "December 1", "40"],
                                                ["a", "December 1", "30"]), "tiktok")
        posts, repeated = analytics.merge(export.posts + later.posts)
        self.assertEqual((len(repeated), [p.views for p in posts]), (2, [40, 30, 5]))

    def test_the_same_post_twice_is_one(self):
        header = ["Video title", "Video link", "Views", "Shares", "Avg watch time"]
        link = "https://www.tiktok.com/@me/video/1"
        old = analytics.read_export(write_csv(self.folder / "old.csv", header, ["a", link, "100", "4", "9"]))
        new = analytics.read_export(write_csv(self.folder / "new.csv", header,
                                              ["a", link + "?from=x", "200", "6", ""]))
        (post,), repeated = analytics.merge(old.posts + new.posts)
        self.assertEqual((len(repeated), post.views, post.shares, post.avg_watch), (1, 200, 6, 9.0))
        self.assertAlmostEqual(post.shares_per_view, 0.03)


    def test_links_that_name_the_post_in_the_query_stay_apart(self):
        facebook = "https://www.facebook.com/"
        for one, other in (("watch/?v=111", "watch/?v=222"), ("watch?v=111", "watch?v=222"),
                           ("permalink.php?story_fbid=1&id=9", "permalink.php?story_fbid=2&id=9"),
                           ("story.php?story_fbid=1&id=9", "story.php?story_fbid=2&id=9"),
                           ("photo/?fbid=1", "photo/?fbid=2"), ("video.php?v=1", "video.php?v=2")):
            with self.subTest(one):
                posts, repeated = analytics.merge([item(platform="facebook", link=facebook + tail)
                                                   for tail in (one, other, one)])
                self.assertEqual((len(repeated), [p.link for p in posts]), (1, [facebook + one, facebook + other]))

    def test_a_query_after_a_path_that_names_the_post_only_tracks(self):
        for link in ("https://www.tiktok.com/@me/photo/1", "https://instagram.com/p/x/",
                     "https://www.instagram.com/me/reel/x", "https://youtube.com/shorts/x", "youtu.be/x",
                     "https://m.facebook.com/reel/1", "https://www.facebook.com/me/videos/1/",
                     "https://www.facebook.com/me/posts/1", "https://fb.watch/x/"):
            with self.subTest(link):
                posts, repeated = analytics.merge([item(link=link), item(link=link + "?si=abc")])
                self.assertEqual((len(posts), len(repeated)), (1, 1))

    def test_a_tracking_parameter_beside_the_one_that_names_the_post(self):
        for one, other, count in (("youtube.com/watch?v=1", "youtube.com/watch?feature=share&v=1", 1),
                                  ("facebook.com/permalink.php?story_fbid=1&id=9",
                                   "facebook.com/permalink.php?id=9&story_fbid=1&ref=x", 1),
                                  ("facebook.com/photo.php?id=9&pid=1", "facebook.com/photo.php?id=9&pid=2", 2),
                                  ("facebook.com/photo/?fbid=1&id=9", "facebook.com/photo/?fbid=1&id=8", 2)):
            with self.subTest(one):
                self.assertEqual(len(analytics.merge([item(link=one), item(link=other)])[0]), count)

    def read(self, header: list, *rows: list, name="a.csv") -> analytics.Export:
        (self.folder / name).parent.mkdir(exist_ok=True)
        return analytics.read_export(write_csv(self.folder / name, header, *rows), "instagram")

    def test_an_id_or_link_that_names_no_post_merges_nothing(self):
        header = ["Post ID", "Permalink", "Title", "Publish time", "Views"]
        for column, value in [(0, v) for v in ("1.79E+16", "1,79E+16", "1.79e16", "2E+16", "17900000000000000",
                                               "17,900,000,000,000,000", "17912345678901236.0", "-", "N/A", "#N/A",
                                               "\u2014", "0", "?", "none")] + [
                              (1, v) for v in ("-", "N/A", "none", "View post", "https://www.facebook.com/")]:
            rows = [["", "", title, "2026-12-01", "500"] for title in ("one", "two", "three")]
            for row in rows:
                row[column] = value
            with self.subTest(value, column=column):
                export = self.read(header, *rows)
                self.assertEqual(export.problems, [])
                posts, repeated = analytics.merge(export.posts)
                self.assertEqual(([p.title for p in posts], repeated), (["one", "two", "three"], []))

    def test_rounded_ids_are_said_and_whole_ones_still_tell_a_post(self):
        header = ["id", "caption", "timestamp", "views"]
        export = self.read(header, ["1.79E+16", "one", "2026-12-01", "500"])
        self.assertIn("1 ID(s) such as '1.79E+16' look rounded", export.notes[0])
        whole = "17912345678901234"
        old = self.read(header, [whole, "one", "2026-12-01", "500"], name="old.csv")
        new = self.read(header, [whole, "one, edited", "2026-12-02", "600"], name="new.csv")
        self.assertEqual((old.notes, len(analytics.merge(old.posts + new.posts)[0])), ([], 1))

    def test_one_file_does_not_give_a_post_two_publish_times(self):
        export = self.read(["Post ID", "Title", "Publish time", "Views"], ["TBD", "one", "2026-12-01", "500"],
                           ["TBD", "two", "2026-12-02", "500"])
        self.assertEqual(len(analytics.merge(export.posts)[0]), 2)
        other = self.read(["Post ID", "Title", "Publish time", "Views"], ["TBD", "two", "2026-12-02", "600"],
                          ["TBD", "one", "2026-12-01", "700"], name="b.csv")
        posts, _ = analytics.merge(export.posts + other.posts)
        self.assertEqual([(p.title, p.views) for p in posts], [("one", 700), ("two", 600)])

    def test_a_placeholder_title_is_not_shared_words(self):
        export = self.read(["Title", "Description", "Publish time", "Views"],
                           ["-", "one", "2026-12-01", "500"], ["-", "two", "2026-12-01", "500"])
        self.assertEqual([p.label for p in export.posts], ["one", "two"])

    def test_without_link_or_id_only_identical_rows_of_one_file_are_one(self):
        header = ["Video title", "Post time", "Views", "Sound"]
        export = self.read(header, ["#fyp", "2026-12-03", "1200", "a"], ["#fyp", "2026-12-03", "1300", "a"],
                           ["#fyp", "2026-12-03", "1300", "b"], ["#fyp", "2026-12-03", "1200", "a"])
        posts, repeated = analytics.merge(export.posts)
        self.assertEqual(([p.views for p in posts], [p.row for p in repeated]), ([1200, 1300, 1300], [5]))

    def test_two_downloads_of_one_name_are_two_files(self):
        header = ["Video title", "Post time", "Views"]
        old = self.read(header, ["#fyp", "2026-12-03", "10"], ["#fyp", "2026-12-03", "20"], name="old/content.csv")
        new = self.read(header, ["#fyp", "2026-12-03", "20"], name="new/content.csv")
        posts, repeated = analytics.merge(old.posts + new.posts)     # the unchanged row finds its own
        self.assertEqual(([p.views for p in posts], len(repeated)), ([10, 20], 1))

    def test_a_row_per_post_per_day_is_refused(self):
        for column in ("Date", "Day"):
            header = ["Post ID", "Title", "Publish time", column, "Views"]
            with self.subTest(column), self.assertRaisesRegex(ValueError, "day-by-day"):
                self.read(header, ["1", "a", "2026-12-01", "2026-12-01", "500"],
                          ["1", "a", "2026-12-01", "2026-12-02", "300"])
            with self.subTest(column), self.assertRaisesRegex(ValueError, "day-by-day"):
                self.read(["Title", column, "Views"], ["a", "2026-12-01", "500"])
            export = self.read(header, ["1", "a", "2026-12-01", "Lifetime", "500"],
                               ["2", "b", "2026-12-02", "Lifetime", "300"])
            self.assertEqual(len(export.posts), 2)

    def test_total_wording_of_every_count(self):
        export = self.read(["Video title", "Total views", "Total likes", "Total comments", "Total shares"],
                           ["a", "500", "3", "2", "1"])
        (post,) = export.posts
        self.assertEqual((post.views, post.likes, post.comments, post.shares, export.not_read), (500, 3, 2, 1, []))


class Join(Folder):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.video = make_video(Path(cls.tmp.name) / "source.mp4", size="270x480", seconds=3)

    def setUp(self):
        super().setUp()
        self.outbox = self.folder / "outbox"
        self.history = self.folder / "delivered.json"
        patch = mock.patch.dict(os.environ, {"SHORTS_HISTORY": str(self.history)})
        patch.start()
        self.addCleanup(patch.stop)

    def kit(self, name: str, **meta) -> Path:
        folder = self.outbox / name
        folder.mkdir(parents=True)
        shutil.copy(self.video, folder / "video.mp4")
        (folder / "video.meta.json").write_text(json.dumps(meta), encoding="utf-8")
        (folder / "post.md").write_text("x", encoding="utf-8")
        with open(folder / "video.mp4", "ab") as handle:
            handle.write(name.encode())                # each kit its own bytes
        return folder / "video.mp4"

    def kits(self):
        return analytics.find_kits(self.outbox, originality.load())

    def test_a_kit_that_build_wrote_is_found_by_what_it_said_to_paste(self):
        source = Path(shutil.copy(self.video, self.folder / "made.mp4"))
        built = postkit.build(source, self.outbox, day=date(2026, 12, 1),
                              given={"title": "Cats at noon", "caption": "Watch the cat", "hashtags": ["cats"]})
        kits, problems, _ = self.kits()
        self.assertEqual(problems, [])
        matches = analytics.join([item("Watch the cat #cats"), item("Cats at noon", "youtube")], kits)
        self.assertEqual([m.kit and m.kit.name for m in matches], [built.folder.name] * 2)
        self.assertAlmostEqual(matches[0].kit.duration, 3.0, delta=0.2)

    def test_words_length_and_date_decide(self):
        self.kit("2026-12-01-list-facts", caption="Ten facts about the deep sea, part 1")
        kits, _, _ = self.kits()
        long = "Ten facts about the deep sea, part 1"
        for post, joined in ((item(long), True),
                             (item(long + " (more soon)"), True),            # words added after pasting
                             (item("Ten facts about the deep sea, p…"), True),           # cut off by the export
                             (item(long + "0"), False),                      # part 10 is another video
                             (item("Ten facts"), False),                     # too short to be sure
                             (item(long, duration=30.0), False),
                             (item(long, published=date(2026, 11, 1)), False),
                             (item(""), False)):
            with self.subTest(post.title, duration=post.duration, published=post.published):
                (match,) = analytics.join([post], kits)
                self.assertEqual(match.kit is not None, joined, match.why)
                self.assertTrue(joined or match.why)

    def test_the_history_picks_between_variants(self):
        self.kit("2026-12-01-list-a", title="Same words")
        posted = self.kit("2026-12-01-list-b", title="Same words")
        kits, _, _ = self.kits()
        (match,) = analytics.join([item("Same words")], kits)
        self.assertIsNone(match.kit)
        self.assertIn("several kits fit", match.why)
        originality.record(posted, day=date(2026, 12, 2))
        kits, _, _ = self.kits()
        (match,) = analytics.join([item("Same words", published=date(2026, 12, 2))], kits)
        self.assertEqual((match.kit.name, match.kit.recorded, match.kit.posted),
                         ("2026-12-01-list-b", True, date(2026, 12, 2)))

    def test_one_video_kitted_twice_keeps_both_wordings(self):
        first = self.kit("2026-12-01-list-a", title="First words")
        again = self.kit("2026-12-01-list-a-2", title="Better words")
        shutil.copy(first, again)
        kits, _, _ = self.kits()
        matches = analytics.join([item("First words"), item("Better words", "youtube")], kits)
        self.assertEqual([m.kit and m.kit.name for m in matches], ["2026-12-01-list-a"] * 2)

    def test_two_posts_do_not_share_a_kit_on_one_platform(self):
        self.kit("2026-12-01-list-a", title="Same words")
        kits, _, _ = self.kits()
        both = analytics.join([item("Same words"), item("Same words")], kits)
        self.assertEqual([m.kit for m in both], [None, None])
        elsewhere = analytics.join([item("Same words"), item("Same words", "youtube")], kits)
        self.assertTrue(all(m.kit for m in elsewhere))

    def test_a_recorded_video_outside_the_kits_and_what_cannot_be_read(self):
        lone = Path(shutil.copy(self.video, self.folder / "lone.mp4"))
        (self.folder / "lone.meta.json").write_text(json.dumps({"title": "On its own"}), encoding="utf-8")
        originality.record(lone)
        self.kit("2026-12-01-broken", title="x").with_suffix(".meta.json").write_text("{", encoding="utf-8")
        (self.outbox / "2026-12-01-empty").mkdir()
        (self.outbox / "2026-12-01-empty" / "post.md").write_text("x", encoding="utf-8")
        kits, problems, notes = self.kits()
        self.assertEqual([k.name for k in kits], ["lone.mp4"])
        self.assertEqual(len(problems), 2, problems)
        bare = Path(shutil.copy(self.video, self.folder / "bare.mp4"))
        with open(bare, "ab") as handle:
            handle.write(b"bare")
        originality.record(bare)                       # recorded without any words: said, not a failure
        _, problems, notes = self.kits()
        self.assertEqual(len(problems), 2, problems)
        self.assertIn("bare.mp4 has no .meta.json", notes[0])
        bare.unlink()
        lone.unlink()
        self.assertIn("no longer there", " ".join(self.kits()[2]))


class Ranking(Folder):
    def setUp(self):
        super().setUp()
        patch = mock.patch.dict(os.environ, {"SHORTS_HISTORY": str(self.folder / "delivered.json")})
        patch.start()
        self.addCleanup(patch.stop)
        here = os.getcwd()
        os.chdir(self.folder)                  # the default ./outbox is this test's own
        self.addCleanup(os.chdir, here)

    def run_cli(self, *args) -> tuple[int, str]:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = main(["analytics", *map(str, args)])
        return code, out.getvalue()

    def export(self, *rows, name="Table data.csv") -> Path:
        """Rows of (title, views, shares, percentage viewed)."""
        return write_csv(self.folder / name,
                         ["Content", "Video title", "Views", "Shares", "Average percentage viewed (%)"],
                         *[[f"id-{title}", title, *rest] for title, *rest in rows])

    def test_percentile_counts_ties_half(self):
        self.assertEqual(analytics.percentile(2, [1, 2, 3, 4]), 37.5)
        self.assertEqual(analytics.percentile(5, [5, 5]), 50.0)

    def test_ranked_against_the_accounts_own_posts(self):
        path = self.export(("low", "1000", "1", "30"), ("top", "1000", "50", "90"), ("mid", "1000", "10", "60"),
                           ("watched", "1000", "2", "95"), ("shared", "1000", "60", "20"),
                           ("tiny", "3", "3", "100"), ("noshares", "1000", "", "70"))
        code, said = self.run_cli(path, "--json")
        self.assertEqual(code, 0, said)
        (group,) = json.loads(said)["platforms"]
        self.assertEqual([e["post"] for e in group["ranked"]], ["top", "watched", "shared", "mid", "low"])
        self.assertEqual([e["post"] for e in group["retention_only"]], ["noshares"])
        self.assertEqual([(e["post"], e["why"]) for e in group["not_ranked"]],
                         [("tiny", "only 3 views; 100 are needed")])
        top = group["ranked"][0]
        self.assertEqual((top["share_rate"], top["share_percentile"], top["score"]),
                         (0.05, 70.0, (70.0 + top["retention_percentile"]) / 2))
        code, said = self.run_cli(path, "-o", "out/report.md")
        self.assertIn("### By retention and shares", said)
        self.assertIn("| 1 | ", said)
        self.assertEqual((self.folder / "out" / "report.md").read_text(encoding="utf-8"), said)

    def test_the_rows_folded_away_are_named(self):
        old = self.export(("a", "500", "5", "50"), name="old.csv")
        new = self.export(("a", "600", "6", "50"), name="new.csv")
        _, said = self.run_cli(old, new)
        self.assertIn("1 row(s) repeated a post", said)
        self.assertIn("folded into it: old.csv row 2 (a)", said)

    def test_too_few_posts_is_not_a_ranking(self):
        code, said = self.run_cli(self.export(("a", "500", "5", "50"), ("b", "500", "6", "60")))
        self.assertEqual(code, 1, said)
        self.assertIn("retention is not ranked: 2 post(s)", said)
        self.assertIn("a: nothing it has could be compared", said)
        self.assertNotIn("### By", said)

    def test_platforms_are_not_compared_with_each_other(self):
        youtube = self.export(("a", "500", "5", "50"), ("b", "500", "6", "60"))
        tiktok = write_csv(self.folder / "t.csv", ["Video title", "Views", "Shares", "Total play time"],
                           ["c", "500", "1", "9"], ["d", "500", "2", "9"])
        code, said = self.run_cli(youtube, tiktok, "--min-posts", "2", "--json")
        self.assertEqual(code, 0, said)
        report = json.loads(said)
        self.assertEqual([g["platform"] for g in report["platforms"]], ["tiktok", "youtube"])
        self.assertEqual([e["share_percentile"] for e in report["platforms"][0]["shares_only"]], [75.0, 25.0])
        self.assertIn("Total play time", report["exports"][1]["columns_not_read"])

    def test_the_kit_length_gives_retention(self):
        video = make_video(self.folder / "source.mp4", size="270x480", seconds=4)
        for name in ("one", "two"):
            folder = self.folder / "outbox" / f"2026-12-01-list-{name}"
            folder.mkdir(parents=True)
            shutil.copy(video, folder / "video.mp4")
            with open(folder / "video.mp4", "ab") as handle:
                handle.write(name.encode())
            (folder / "video.meta.json").write_text(json.dumps({"title": name}), encoding="utf-8")
            (folder / "post.md").write_text("x", encoding="utf-8")
        path = write_csv(self.folder / "t.csv", ["Video name", "Views", "Shares", "Average watch time"],
                         ["one", "500", "1", "0:01"], ["two", "500", "2", "0:03"])
        code, said = self.run_cli(path, "--min-posts", "2", "--json")
        self.assertEqual(code, 0, said)
        best = json.loads(said)["platforms"][0]["ranked"][0]
        self.assertEqual((best["post"], best["retention_from"]), ("two", "watch time / kit video length"))
        self.assertAlmostEqual(best["retention"], 0.75, delta=0.03)
        code, said = self.run_cli(path, "--min-posts", "2")
        self.assertIn(" **", said)
        self.assertIn("2026-12-01-list-two (not recorded as posted)", said)

    def test_what_was_not_read_is_said_and_is_not_a_success(self):
        good = self.export(*[(t, "500", "5", "50") for t in "abcde"])
        (self.folder / "bad.csv").write_bytes(b"")
        code, said = self.run_cli(good, self.folder / "bad.csv")
        self.assertEqual(code, 1, said)
        self.assertIn("bad.csv was not read: the file is empty", said)
        (self.folder / "delivered.json").write_text("{", encoding="utf-8")
        code, said = self.run_cli(good)
        self.assertEqual(code, 1, said)
        self.assertIn("the delivery history was not read", said)
        (self.folder / "delivered.json").unlink()
        total = write_csv(self.folder / "total.csv", ["Content", "Video title", "Views"], ["Total", "", "9"])
        code, said = self.run_cli(good, total)
        self.assertEqual(code, 1, said)
        self.assertIn("total.csv: no post was read", said)
        code, said = self.run_cli(self.folder / "bad.csv", self.folder / "missing.csv")
        self.assertEqual(code, 2, said)
        self.assertNotIn("ranked", said)
        for wrong in (("--kits", "nowhere"), ("--min-posts", "1"), ("-o", good)):
            with self.subTest(wrong):
                self.assertEqual(self.run_cli(good, *wrong)[0], 2)
        self.assertIn("id-a", good.read_text(encoding="utf-8-sig"))


if __name__ == "__main__":
    unittest.main()

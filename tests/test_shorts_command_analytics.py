"""`shorts.py analytics`: platform exports, joined to post kits and ranked. All numbers here are invented."""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from shorts import analytics, originality
from shorts.cli import main
from shorts_media import make_video

TIKTOK = "Video title,Video link,Publish time,Views,Shares,Avg watch time,Mystery column\n"
YOUTUBE = ("Content,Video title,Video publish time,Duration,Views,Average view duration,"
           "Average percentage viewed (%),Shares\n")


class Folder(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name).resolve()
        patch = mock.patch.dict(os.environ, {"SHORTS_HISTORY": str(self.folder / "delivered.json")})
        patch.start()
        self.addCleanup(patch.stop)

    def csv(self, name: str, text: str, encoding: str = "utf-8") -> Path:
        path = self.folder / name
        path.write_text(text, encoding=encoding)
        return path

    def kit(self, name: str, **meta) -> Path:
        kit = self.folder / "outbox" / name
        kit.mkdir(parents=True)
        (kit / "post.md").write_text("post", encoding="utf-8")
        (kit / "video.mp4").write_bytes(name.encode())
        (kit / "video.meta.json").write_text(json.dumps(meta), encoding="utf-8")
        return kit

    def run_cli(self, *args) -> tuple[int, str]:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = main(["analytics", *map(str, args)])
        return code, out.getvalue()


class Parsers(Folder):
    def test_youtube(self):
        path = self.csv("Table data.csv", "\ufeff" + YOUTUBE
                        + "Total,,,,9999,,,\n"
                        + 'abc,Why cats purr,"Dec 3, 2026",0:00:30,"1,234",0:00:21,71.5,12\n')
        export = analytics.read_export(path)
        self.assertEqual((export.platform, export.unknown, export.notes), ("shorts", [], []))
        [video] = export.videos
        self.assertEqual(video.values, {"id": "abc", "title": "Why cats purr", "published": date(2026, 12, 3),
                                        "duration": 30, "views": 1234, "avg_watch": 21, "avg_percent": 71.5,
                                        "shares": 12})

    def test_tiktok_reports_unknown_columns_and_unreadable_values(self):
        path = self.csv("content.csv", TIKTOK + "Rain,https://www.tiktok.com/@me/video/1,2026-12-02,1.2K,3,8.5s,x\n"
                        "Snow,,2026-12-02,lots,-,,y\n", encoding="utf-16")
        export = analytics.read_export(path)
        self.assertEqual((export.platform, export.unknown), ("tiktok", ["Mystery column"]))
        rain, snow = export.videos
        self.assertEqual((rain.get("views"), rain.get("avg_watch")), (1200, 8.5))
        self.assertNotIn("views", snow.values)
        self.assertNotIn("shares", snow.values)
        [note] = export.notes
        self.assertIn("'Views'", note)
        self.assertIn("'lots'", note)

    def test_meta_semicolons_day_first_and_milliseconds(self):
        path = self.csv("meta.csv", "Description;Permalink;Publish time;Views;Reach;Saves;ig_reels_avg_watch_time\n"
                        "One;https://www.instagram.com/reel/a/;13/11/2026 10:00;500;400;2;6500\n"
                        "Two;https://www.instagram.com/reel/b/;01/12/2026;500;400;2;6500\n")
        export = analytics.read_export(path)
        one, two = export.videos
        self.assertEqual((export.platform, one.get("avg_watch"), one.get("published"), two.get("published")),
                         ("reels", 6.5, date(2026, 11, 13), date(2026, 12, 1)))

    def test_a_column_can_be_named(self):
        path = self.csv("de.csv", "Titel,Aufrufe\nRegen,200\n")
        with self.assertRaisesRegex(ValueError, "--platform"):
            analytics.read_export(path)
        export = analytics.read_export(path, "tiktok", {"Titel": "title", "Aufrufe": "views"})
        self.assertEqual(export.videos[0].values, {"title": "Regen", "views": 200})

    def test_a_daily_overview_is_not_videos(self):
        export = analytics.read_export(self.csv("o.csv", "Date,Video Views,Shares\n2026-12-01,50,1\n"), "tiktok")
        self.assertEqual(export.videos, [])
        self.assertIn("daily overview", export.notes[0])

    def test_a_daily_overview_needs_no_platform(self):
        good = self.csv("y.csv", YOUTUBE + "abc,Rain,2026-12-01,30,500,,50,1\n")
        overview = self.csv("o.csv", "Date,Video Views,Profile Views,Shares\n2026-12-01,50,2,1\n")
        code, said = self.run_cli(good, overview, "--kits", self.folder / "none", "--min-videos", "1",
                                  "-o", self.folder / "out")
        self.assertEqual(code, 0, said)
        self.assertIn("o.csv: unknown platform, 0 video row(s)", said)
        self.assertIn("daily overview", said)

    def test_a_row_per_video_per_day_is_not_videos(self):
        for name, head in (("a.csv", "Date,Content,Video title,Views\n"),           # no platform can be told
                           ("b.csv", "Date,Content,Video title,Video publish time,Views\n")):
            extra = ",2026-11-01" if name == "b.csv" else ""
            rows = "".join(f"2026-12-0{day},abc,Rain{extra},200\n" for day in (1, 2))
            export = analytics.read_export(self.csv(name, head + rows))
            self.assertEqual(export.videos, [])
            self.assertIn("daily overview", export.notes[0])
        dated = self.csv("c.csv", "Date,Content,Video title,Views\n2026-12-01,a,One,200\n2026-12-02,b,Two,200\n")
        self.assertEqual(len(analytics.read_export(dated, "shorts").videos), 2)

    def test_overlapping_exports_are_one_video(self):
        old = self.csv("a.csv", YOUTUBE + "abc,Rain,2026-12-01,30,100,,50,1\n")
        new = self.csv("b.csv", YOUTUBE + "abc,Rain,2026-12-01,30,300,,60,4\n")
        [video] = analytics.merge([analytics.read_export(old), analytics.read_export(new)])
        self.assertEqual((video.get("views"), video.get("shares")), (300, 4))

    def test_bad_requests(self):
        good = self.csv("a.csv", YOUTUBE)
        for args in ([self.folder / "absent.csv"], [self.csv("x.csv", "PK\x03\x04")], [self.csv("e.csv", "")],
                     [good, "--column", "Views=nonsense"], [good, "--link", "abc"]):
            code, said = self.run_cli(*args)
            self.assertEqual(code, 2, said)


class Join(Folder):
    def videos(self, *rows: str):
        return analytics.read_export(self.csv("t.csv", TIKTOK + "".join(rows)), "tiktok").videos

    def joined(self, videos, links=None):
        kits, notes = analytics.load_kits([self.folder / "outbox"])
        notes += analytics.join(videos, kits, links)
        return [v.kit.name if v.kit else None for v in videos], notes

    def test_by_the_words_that_were_posted(self):
        self.kit("2026-12-01-a-rain", title="Rain", caption="Listen to this rain on a tin roof tonight",
                 hashtags=["rain"])
        self.kit("2026-12-01-b-snow", caption="Snow", hashtags=["snow"])
        videos = self.videos("Listen to this rain on a tin...,,2026-12-02,500,1,5,\n",
                             "Snow #snow,,2026-12-02,500,1,5,\n",
                             "Snow,,2026-11-01,500,1,5,\n",          # published before the kit was made
                             "Something else entirely,,2026-12-02,500,1,5,\n")
        names, _ = self.joined(videos)
        self.assertEqual(names, ["2026-12-01-a-rain", "2026-12-01-b-snow", None, None])

    def test_the_delivery_history_decides_between_twins(self):
        self.kit("2026-12-01-a-one", caption="Same words")
        two = self.kit("2026-12-01-a-two", caption="Same words")
        videos = self.videos("Same words,,2026-12-09,500,1,5,\n")
        names, _ = self.joined(videos)
        self.assertEqual(names, [None])
        self.assertIn("2 kits", videos[0].join_note)

        post = originality.Post("0" * 64, [str(two / "video.mp4")], "2026-12-09")
        originality.history_path().write_text(
            json.dumps({"version": originality.VERSION, "posts": [post.__dict__]}), encoding="utf-8")
        names, _ = self.joined(self.videos("Same words,,2026-12-09,500,1,5,\n"))
        self.assertEqual(names, ["2026-12-01-a-two"])

    def test_two_videos_one_kit_and_a_link_by_hand(self):
        self.kit("2026-12-01-a-one", caption="Same words")
        rows = ("Same words,https://t/?v=1,2026-12-02,500,1,5,\n", "Same words,https://t/?v=2,2026-12-05,500,1,5,\n")
        videos = self.videos(*rows)
        self.assertEqual(self.joined(videos)[0], [None, None])
        self.assertIn("more than one video", videos[0].join_note)
        names, notes = self.joined(self.videos(*rows), {"https://t/?v=2": "2026-12-01-a-one", "zzz": "nope"})
        self.assertEqual(names, [None, "2026-12-01-a-one"])
        self.assertIn("no such video", notes[-1])


class Ranking(Folder):
    def rows(self, count: int) -> str:
        return YOUTUBE + "".join(f"id{i},Video {i},2026-12-01,30,1000,,{40 + i},{i}\n" for i in range(count))

    def test_against_the_accounts_own_percentiles(self):
        export = analytics.read_export(self.csv("y.csv", self.rows(5) + "few,Tiny,2026-12-01,30,9,,99,9\n"))
        analytics.rank(export.videos)
        self.assertEqual([v.get("id") for v in analytics.ranked(export.videos, "shorts")],
                         ["id4", "id3", "id2", "id1", "id0"])
        best, tiny = export.videos[4], export.videos[5]
        self.assertEqual((best.score, best.percentiles), (90, {"retention": 90, "share_rate": 90}))
        self.assertEqual((tiny.score, tiny.why_not), (None, "9 views, fewer than 100"))
        self.assertEqual(analytics.percentile(2, [1, 2, 2, 3]), 50)

    def test_a_long_youtube_video_is_not_ranked_among_shorts(self):
        rows = "long,Talk,2026-12-01,600,1000,,99,50\nedge,Edge,2026-12-01,180,1000,,10,1\n"
        export = analytics.read_export(self.csv("y.csv", self.rows(4) + rows))
        analytics.rank(export.videos)
        long, edge = export.videos[4:]
        self.assertEqual((long.score, long.why_not), (None, "longer than a Short"))
        self.assertEqual(edge.percentiles["retention"], 10)

    def test_too_few_videos_is_skipped_not_passed(self):
        code, said = self.run_cli(self.csv("y.csv", self.rows(3)), "--kits", self.folder / "none")
        self.assertEqual(code, 1, said)
        self.assertIn("Nothing could be ranked", said)
        self.assertIn("(skipped)", said)
        self.assertIn("no kit folder", said)

    def test_report_files_and_length_taken_from_the_kit(self):
        kit = self.kit("2026-12-01-countdown-rain", caption="Rain | roof", format="countdown")
        make_video(kit / "video.mp4", size="270x480", seconds=4)
        path = self.csv("t.csv", TIKTOK + "Rain | roof,,2026-12-02,1000,10,2,z\nUnknown,,2026-12-02,1000,1,2,z\n")
        code, said = self.run_cli(path, "--kits", self.folder / "outbox", "-o", self.folder / "out",
                                  "--min-videos", "1")
        self.assertEqual(code, 0, said)
        self.assertIn("unknown columns, not used: Mystery column", said)
        self.assertIn("Rain \\| roof", said)
        self.assertIn("- countdown:", said)
        self.assertIn("1 of 2 video(s) joined", said)
        [written] = (self.folder / "out").glob("analytics-*.json")
        rain, other = json.loads(written.read_text(encoding="utf-8"))["videos"]
        self.assertAlmostEqual(rain["retention"], 50, delta=3)
        self.assertEqual(rain["shares_per_1000_views"], 10)
        self.assertEqual((other["retention"], list(other["percentiles"])), (None, ["share_rate"]))


if __name__ == "__main__":
    unittest.main()

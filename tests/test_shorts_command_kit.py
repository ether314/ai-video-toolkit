"""The post kit: the folder, the words cut to each platform's limits, the pictures and the report."""
from __future__ import annotations

import contextlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    import cv2
    import numpy as np
    HAVE = shutil.which("ffmpeg") is not None
except ImportError:
    HAVE = False

from shorts import platforms, postkit
from shorts.cli import main
from shorts.report import run_checks
from shorts.timeline import Clip, Text, Timeline

if HAVE:
    from tests.shorts_media import ffmpeg, join, make_video


class WordsTest(unittest.TestCase):
    def test_hashtags_are_cleaned_and_said_once(self):
        self.assertEqual(postkit.clean_tags("#Cats, cats  #sci-fi #"), ["Cats", "scifi"])
        self.assertEqual(postkit.clean_tags(["#Cats!", "CATS", "हिन्दी", ""]), ["Cats", "हिन्दी"])
        self.assertEqual(postkit.clean_tags(2026), ["2026"])

    def test_hashtags_are_cut_to_the_platform(self):
        post = postkit.Post(caption="Look #one and #two", hashtags=[f"t{i}" for i in range(70)])
        for platform in ("tiktok", "reels", "shorts"):
            limit = platforms.load(platform).get("post", "max_hashtags")
            fitted = postkit.fit(post, platform)
            self.assertEqual(fitted.text.count("#"), limit, platform)
            self.assertEqual(len(fitted.hashtags), limit, platform)
            self.assertTrue(any("hashtags cut" in n for n in fitted.notes), platform)
        many = postkit.Post(caption=" ".join(f"#w{i}" for i in range(8)))
        text = postkit.fit(many, "reels").text
        self.assertEqual(text.count("#"), 5)
        self.assertIn("w7", text)                      # the word stays, only its "#" goes

    def test_a_hashtag_touching_an_emoji_is_not_said_twice(self):
        post = postkit.Post(caption="So good #fun\U0001F600", hashtags=["fun", "a", "b", "c", "d"])
        fitted = postkit.fit(post, "reels")
        self.assertEqual(fitted.text, "So good #fun\U0001F600\n\n#a #b #c #d")
        self.assertEqual(fitted.hashtags, ["fun", "a", "b", "c", "d"])
        self.assertFalse(any("hashtags cut" in n for n in fitted.notes), fitted.notes)

    def test_emoji_marks_do_not_make_a_second_hashtag(self):
        for mark in ("\u2764\ufe0f", "\ufe0f\u20e3"):                  # a red heart, a keycap
            post = postkit.Post(caption=f"So good #fun{mark}", hashtags=["fun", "a", "b", "c", "d"])
            fitted = postkit.fit(post, "reels")
            self.assertEqual(fitted.text, f"So good #fun{mark}\n\n#a #b #c #d")
            self.assertEqual(fitted.hashtags, ["fun", "a", "b", "c", "d"])
            self.assertFalse(any("hashtags cut" in n for n in fitted.notes), fitted.notes)
        keycap = postkit.Post(caption="Press #\ufe0f\u20e3 now", hashtags=["a", "b", "c", "d", "e"])
        self.assertEqual(postkit.fit(keycap, "reels").hashtags, ["a", "b", "c", "d", "e"])

    def test_a_long_caption_is_cut_between_words_with_its_hashtags_inside_the_limit(self):
        post = postkit.Post(caption="word " * 1000 + "#tail", hashtags=["alpha", "beta"])
        fitted = postkit.fit(post, "tiktok")
        self.assertLessEqual(postkit.units(fitted.text), 2200)
        self.assertIn("word…\n\n#tail #alpha #beta", fitted.text)
        self.assertTrue(any("caption shortened" in n for n in fitted.notes))
        emoji = postkit.fit(postkit.Post(caption="\U0001F600" * 2000), "reels")
        self.assertLessEqual(postkit.units(emoji.text), 2200)

    def test_titles_and_mentions_are_cut(self):
        post = postkit.Post(title="long title " * 20, caption=" ".join(f"@p{i}" for i in range(25)))
        self.assertLessEqual(postkit.units(postkit.fit(post, "shorts").title), 100)
        self.assertEqual(postkit.fit(post, "tiktok").title, "")
        self.assertEqual(postkit.fit(post, "reels").text.count("@"), 20)

    def test_the_ai_flag_only_ever_sticks(self):
        read = postkit.read_post
        self.assertIsNone(read({}, ROOT).ai_generated)
        self.assertFalse(read({"ai_generated": False}, ROOT).ai_generated)
        self.assertTrue(read({"ai_generated": True}, ROOT, {"ai_generated": False}).ai_generated)
        self.assertTrue(read({"ai_generated": False, "credits": [{"path": "/a/b.mp4", "ai_generated": True}]},
                             ROOT).ai_generated)

    def test_words_come_from_the_timeline_and_credits_keep_no_local_path(self):
        timeline = Timeline(clips=[Clip("a.jpg", start=0, duration=4)],
                            texts=[Text("then this", start=2, duration=1), Text("#1", start=0, duration=1, role="label"),
                                   Text("WAIT", start=0, duration=1, role="hook")],
                            meta={"title": "Planned", "credits": [{"path": "/home/me/song.wav"}]})
        post = postkit.read_post({"timeline": timeline.to_dict()}, ROOT)
        self.assertEqual((post.title, post.say, post.say_from), ("Planned", "WAIT\nthen this", "screen"))
        self.assertEqual(post.credits, ["song.wav; license not stated"])
        self.assertEqual(post.credit_records, [{"path": "song.wav"}])
        broken = postkit.read_post({"timeline": "no-such.json", "title": "T"}, ROOT)
        self.assertTrue(any(n.startswith("SKIPPED the timeline") for n in broken.notes))

    def test_data_that_cannot_be_read_never_passes_as_a_plain_not_ai(self):
        for meta in ({"timeline": "no-such.json"}, {"ai_generated": ["voice"]},
                     {"credits": [{"path": "a.mp4", "ai_generated": "partly"}]}):
            post = postkit.read_post(meta, ROOT, {"ai_generated": False})
            self.assertTrue(post.ai_unread, meta)
            self.assertTrue(any(n.startswith("SKIPPED") for n in post.notes), meta)
            text = postkit._disclosure(post.ai_generated, post.ai_unread)
            self.assertIn("CHECK BEFORE POSTING", text, meta)
            self.assertNotIn("No label needed", text, meta)
        clean = postkit.read_post({"ai_generated": "no"}, ROOT)
        self.assertEqual((clean.ai_generated, clean.ai_unread), (False, False))

    def test_credits_given_as_local_paths_keep_only_the_file_name(self):
        post = postkit.read_post({"credits": ["/home/me/y.wav", "C:\\Users\\me\\z.wav", "AC/DC, CC0",
                                              "https://example.com/a/b",
                                              {"file": "~/clips/c.mp4", "url": "https://example.com/c"}]}, ROOT)
        self.assertEqual(post.credit_records, ["y.wav", "z.wav", "AC/DC, CC0", "https://example.com/a/b",
                                               {"file": "c.mp4", "url": "https://example.com/c"}])
        self.assertEqual(post.credits[:2], ["y.wav", "z.wav"])

    def test_an_asset_record_or_an_ai_persona_marks_the_video_as_ai(self):
        for meta in ({"assets": [{"path": "/a/b.mp4", "ai_generated": True}]}, {"ai_persona": True},
                     {"ai_generated": False, "ai_persona": True},
                     {"timeline": {"clips": [], "meta": {"assets": [{"path": "v.wav", "ai_generated": True}]}}}):
            post = postkit.read_post(meta, ROOT, {"ai_generated": False})
            self.assertTrue(post.ai_generated, meta)
            self.assertIn("the video's own data says it is AI-made, so the AI label stays on", post.notes, meta)
        self.assertTrue(postkit.read_post({"ai_persona": True}, ROOT).carried["ai_persona"])

    def test_records_say_not_ai_only_together(self):
        read = postkit.read_post
        plan = {"clips": [{"src": "/a/one.mp4", "start": 0, "duration": 1},
                          {"src": "/a/two.mp4", "start": 1, "duration": 1}]}
        one, two = ({"path": f"/a/{name}.mp4", "ai_generated": False} for name in ("one", "two"))
        self.assertIsNone(read({"ai_persona": False}, ROOT).ai_generated)
        self.assertIsNone(read({"timeline": plan, "assets": [one]}, ROOT).ai_generated)
        self.assertIsNone(read({"assets": [one, {"path": "/a/x.wav"}]}, ROOT).ai_generated)
        self.assertIsNone(read({"credits": [one, {"path": "/a/x.wav"}]}, ROOT).ai_generated)
        self.assertFalse(read({"timeline": plan, "assets": [one, two]}, ROOT).ai_generated)

    def test_marks_that_cannot_be_read_are_said(self):
        for meta in ({"ai_persona": "perhaps"}, {"assets": "a.mp4"}, {"assets": [{"ai_generated": "partly"}]}):
            post = postkit.read_post(meta, ROOT, {"ai_generated": False})
            self.assertTrue(post.ai_unread, meta)
            self.assertTrue(any(n.startswith("SKIPPED") for n in post.notes), meta)

    def test_files_sharing_a_name_stay_apart_in_the_kit(self):
        plan = {"clips": [{"src": "/a/clip.mp4"}, {"src": "/b/clip.mp4"}], "tracks": [{"src": "C:\\me\\song.wav"}],
                "texts": [{"text": "/r/cats"}]}
        meta = {"timeline": plan, "assets": [{"path": "/b/clip.mp4"}, {"path": "/c/clip.mp4"}],
                "credits": [{"filename": "song.wav", "url": "https://example.com/song.wav"}]}
        post = postkit.read_post(meta, ROOT)
        carried = post.carried["timeline"]
        self.assertEqual([c["src"] for c in carried["clips"]], ["1/clip.mp4", "2/clip.mp4"])
        self.assertEqual([a["path"] for a in post.carried["assets"]], ["2/clip.mp4", "3/clip.mp4"])
        self.assertEqual(carried["tracks"], [{"src": "song.wav"}])
        self.assertEqual(carried["texts"], [{"text": "/r/cats"}])
        self.assertEqual(post.credit_records, [{"filename": "song.wav", "url": "https://example.com/song.wav"}])

    def test_a_short_number_is_not_a_hashtag(self):
        post = postkit.Post(caption="The #1 reason, since #2026", hashtags=["7", "a", "b", "c", "d"])
        fitted = postkit.fit(post, "reels")
        self.assertEqual(fitted.text, "The #1 reason, since #2026\n\n#a #b #c #d")
        self.assertEqual(fitted.hashtags, ["2026", "a", "b", "c", "d"])
        self.assertEqual(fitted.notes, ["#7 left off: a short number is not a hashtag"])
        over = postkit.fit(postkit.Post(caption="#a #b #c #d #e #f then #1"), "reels")
        self.assertEqual(over.text, "#a #b #c #d #e f then #1")

    def test_folder_names_are_safe(self):
        self.assertEqual(postkit.slug("../../Wait, WHAT?!  "), "wait-what")
        self.assertLessEqual(len(postkit.slug("é" * 200).encode()), 60)


@unittest.skipUnless(HAVE, "needs ffmpeg, numpy and opencv")
class KitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.folder = Path(cls.tmp.name)
        cls.good = make_video(cls.folder / "my edit.mp4", seconds=7)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        self.out = Path(tempfile.mkdtemp(dir=self.folder))
        self.sidecar = self.good.with_suffix(".meta.json")
        self.sidecar.write_text(json.dumps({"title": "Wait for the drop", "caption": "It gets better.",
                                            "hashtags": ["edit", "montage", "loop"], "format": "beat_montage",
                                            "ai_generated": True, "say": "Watch to the end.",
                                            "credits": ["Song by me, CC0"]}), encoding="utf-8")

    def tearDown(self):
        self.sidecar.unlink(missing_ok=True)

    def kit(self, *args, video=None):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = main(["kit", str(video or self.good), "-o", str(self.out), "--date", "2026-12-24", *args])
        return code, out.getvalue()

    def test_the_folder_holds_the_whole_kit(self):
        code, out = self.kit()
        self.assertEqual(code, 0, out)
        folder = self.out / "2026-12-24-beat-montage-wait-for-the-drop"
        self.assertEqual([p.name for p in self.out.iterdir()], [folder.name], out)
        self.assertEqual(sorted(p.name for p in folder.iterdir()),
                         ["contact_sheet.jpg", "post.md", "report.md", "thumbnail.jpg", "video.meta.json", "video.mp4"])
        self.assertEqual((folder / "video.mp4").read_bytes(), self.good.read_bytes())
        self.assertTrue(json.loads((folder / "video.meta.json").read_text())["ai_generated"])
        self.assertTrue(json.loads((folder / "video.meta.json").read_text())["ai_disclosure"])
        self.assertEqual(cv2.imread(str(folder / "thumbnail.jpg")).shape, (1920, 1080, 3))
        self.assertLessEqual((folder / "thumbnail.jpg").stat().st_size, 2_000_000)
        self.assertGreater(cv2.imread(str(folder / "contact_sheet.jpg")).shape[1], 1000)
        post = (folder / "post.md").read_text(encoding="utf-8")
        for expected in ("Wait for the drop", "Watch to the end.", "It gets better.\n\n#edit #montage #loop",
                         "## TikTok", "## Instagram Reels", "## YouTube Shorts", "YES, this video has AI-made",
                         "Song by me, CC0"):
            self.assertIn(expected, post)
        self.assertNotIn("NOT READY", post)
        report = (folder / "report.md").read_text(encoding="utf-8")
        self.assertIn("# Quality report: PASS", report)
        self.assertIn("title drawn on the thumbnail", report)
        self.assertNotIn(str(self.folder), report + post)

    def test_ai_footage_that_will_not_be_disclosed_is_not_ready(self):
        self.sidecar.write_text(json.dumps({"ai_generated": True, "ai_disclosure": False}), encoding="utf-8")
        code, out = self.kit()
        self.assertEqual(code, 1, out)
        self.assertIn("compliance.ai_disclosure", (next(self.out.iterdir()) / "post.md").read_text(encoding="utf-8"))

    def test_a_second_kit_never_writes_over_the_first(self):
        self.assertEqual(self.kit()[0], 0)
        first = next(self.out.iterdir())
        (first / "post.md").write_text("edited by hand", encoding="utf-8")
        self.assertEqual(self.kit()[0], 0)
        self.assertEqual(sorted(p.name for p in self.out.iterdir()), [first.name, first.name + "-2"])
        self.assertEqual((first / "post.md").read_text(), "edited by hand")

    def test_a_video_that_fails_the_checks_is_marked_not_ready(self):
        video = make_video(self.folder / "wide.mov", size="640x360", seconds=4, gain_db=-15)
        code, out = self.kit(video=video)
        self.assertEqual(code, 1, out)
        folder = next(self.out.iterdir())
        self.assertEqual(folder.name, "2026-12-24-video-wide")
        post = (folder / "post.md").read_text(encoding="utf-8")
        for expected in ("NOT READY TO POST", "delivery.frame", "UNKNOWN. Decide before posting",
                         "Still to write:** a title, a caption, hashtags", "No script was given."):
            self.assertIn(expected, post)
        self.assertEqual(cv2.imread(str(folder / "thumbnail.jpg")).shape, (1920, 1080, 3))
        self.assertIn("SKIPPED title on the thumbnail: no title was given", (folder / "report.md").read_text())

    def test_the_thumbnail_skips_black_and_carries_the_title_inside_the_safe_box(self):
        black = make_video(self.folder / "black.mp4", picture="color=c=black", size="540x960", seconds=2)
        grey = make_video(self.folder / "grey.mp4", picture="color=c=gray", size="540x960", seconds=2)
        video = join(self.folder / "mixed.mp4", [black, grey])
        self.assertGreaterEqual(postkit.pick_time(postkit.Media(video)), 1.9)
        plain, titled = self.out / "plain.jpg", self.out / "titled.jpg"
        postkit.thumbnail(postkit.Media(grey), plain)
        _, why, notes = postkit.thumbnail(postkit.Media(grey), titled, "A very long title about \U0001F600 " * 6)
        self.assertEqual(why, "")
        self.assertEqual(notes, ["title shortened on the thumbnail",
                                 "emoji and symbols left off the thumbnail title"])
        changed = np.argwhere(np.abs(cv2.imread(str(titled)).astype(int) - cv2.imread(str(plain))).max(axis=2) > 60)
        self.assertGreater(len(changed), 1000)
        (top, left), (bottom, right) = changed.min(axis=0), changed.max(axis=0)
        self.assertTrue(left >= 112 and right <= 948 and top >= 412 and bottom <= 1256, (left, top, right, bottom))

    def test_a_time_at_the_very_end_takes_a_late_frame_and_says_which(self):
        black = make_video(self.folder / "start.mp4", picture="color=c=black", size="540x960", seconds=2)
        grey = make_video(self.folder / "end.mp4", picture="color=c=gray", size="540x960", seconds=2)
        media = postkit.Media(join(self.folder / "late.mp4", [black, grey]))
        picture = self.out / "late.jpg"
        moment, _, _ = postkit.thumbnail(media, picture, at=media.duration - 0.001)
        self.assertGreater(moment, 3.0)                       # not the first frame under a late time
        self.assertGreater(float(cv2.imread(str(picture)).mean()), 60)

    def test_the_thumbnail_is_the_frame_that_was_scored_and_is_on_screen_then(self):
        # 24 s, so one sample a second. Two half-second shots: one on screen at 6.0 s, one only after 11.0 s.
        parts = [make_video(self.folder / f"shot{i}.mp4", picture=picture, size="270x480", seconds=seconds)
                 for i, (picture, seconds) in enumerate([("color=c=black", 5.8), ("testsrc2", 0.5),
                                                         ("color=c=black", 4.9), ("testsrc2", 0.5),
                                                         ("color=c=black", 12.3)])]
        media = postkit.Media(join(self.folder / "flashes.mp4", parts))
        picture = self.out / "cover.jpg"
        moment, _, _ = postkit.thumbnail(media, picture)
        self.assertTrue(5.8 <= moment <= 6.3, moment)
        times, frames = postkit._samples(media)
        scored = frames[int(np.argmin(np.abs(times - moment)))]
        cover = cv2.resize(cv2.imread(str(picture)), scored.shape[1::-1], interpolation=cv2.INTER_AREA)
        self.assertLess(float(np.abs(cover.astype(int) - scored).mean()), 12)
        self.assertGreater(float(cover.mean()), 60)

    def test_a_time_after_the_picture_ends_takes_the_last_frame_and_says_so(self):
        video = self.folder / "long-sound.mp4"
        ffmpeg("-f", "lavfi", "-i", "color=c=black:size=270x480:rate=30:d=8",
               "-f", "lavfi", "-i", "color=c=gray:size=270x480:rate=30:d=2",
               "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:d=12",
               "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[v]", "-map", "[v]", "-map", "2:a",
               "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", str(video))
        code, out = self.kit("--thumb-at", "11", video=video)
        self.assertIn(code, (0, 1), out)
        folder = next(self.out.iterdir())
        self.assertGreater(float(cv2.imread(str(folder / "thumbnail.jpg")).mean()), 60)
        self.assertIn("no picture at 11.00 s: the thumbnail is the frame at 9.97 s",
                      (folder / "report.md").read_text(encoding="utf-8"))
        self.assertIn("the frame at 10.0 s", (folder / "post.md").read_text(encoding="utf-8"))

    def test_a_long_held_frame_is_not_multiplied_at_full_size(self):
        # One frame stays on screen from 1 s to 4 s, as in a screen recording or a slideshow.
        video = self.folder / "held.mp4"
        ffmpeg("-f", "lavfi", "-i", "testsrc2=size=270x480:rate=30:d=2",
               "-vf", "setpts='if(lt(N,30),N/30,N/30+3)/TB'", "-fps_mode", "vfr",
               "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(video))
        media = postkit.Media(video)
        decode = media._decode

        def limited(args):
            if "-filter_complex" in args:                  # checked first: without the limit this takes gigabytes
                graph = args[args.index("-filter_complex") + 1]
                self.assertLess(graph.index("trim=end_frame=1"), graph.index("scale="), graph)
            return decode(args)

        picture = self.out / "held.jpg"
        with mock.patch.object(media, "_decode", side_effect=limited):
            moment, _, notes = postkit.thumbnail(media, picture, at=2.5)
        self.assertEqual((moment, notes), (2.5, []))
        self.assertGreater(float(cv2.imread(str(picture)).mean()), 60)

    def test_without_the_drawing_package_the_title_is_skipped_and_said_so(self):
        with mock.patch.dict(sys.modules, {"PIL": None}):
            code, out = self.kit()
        self.assertEqual(code, 0, out)
        self.assertIn("SKIPPED title on the thumbnail", (next(self.out.iterdir()) / "report.md").read_text())

    def test_nothing_is_left_behind_when_it_cannot_be_made(self):
        code, out = self.kit("--thumb-at", "99")
        self.assertEqual(code, 2, out)
        self.assertEqual(list(self.out.iterdir()), [])
        self.assertEqual(self.kit(video=self.folder / "nope.mp4")[0], 2)
        with mock.patch.object(postkit, "contact_sheet", side_effect=RuntimeError("boom")):
            self.assertEqual(self.kit()[0], 2)
        self.assertEqual(list(self.out.iterdir()), [])

    def compliance(self, **meta):
        """Kits the video with `meta` as its sidecar. Returns the kit, its video.meta.json, and the compliance
        answers of its report and of checking its video again, without post_limits."""
        self.sidecar.write_text(json.dumps(meta), encoding="utf-8")
        kit = postkit.build(self.good, self.out, day=date(2026, 12, 24))
        again = run_checks(postkit.Media(kit.folder / "video.mp4"), only=["compliance"])
        first, second = ({i: (r.status, r.message) for i, r in report.results.items()
                          if i.startswith("compliance.") and i != "compliance.post_limits"}
                         for report in (kit.report, again))
        self.assertEqual(first, second, meta)
        return kit, json.loads((kit.folder / "video.meta.json").read_text(encoding="utf-8")), second

    def test_the_kits_video_checks_the_same_as_the_kit_said(self):
        song = {"path": str(self.folder / "song.wav"), "source": "me", "license": "CC0", "ai_generated": True}
        kit, known, checks = self.compliance(assets=[song])
        self.assertEqual(known["assets"], [{**song, "path": "song.wav"}])
        self.assertTrue(known["ai_generated"])
        self.assertTrue(known["ai_disclosure"])
        self.assertEqual((checks["compliance.ai_disclosure"][0], checks["compliance.rights"][0]), ("pass", "pass"))

        _, known, checks = self.compliance(assets=[song], ai_disclosure=False)
        self.assertIs(known["ai_disclosure"], False)
        self.assertEqual(checks["compliance.ai_disclosure"][0], "fail")

        _, known, checks = self.compliance(ai_persona=True, say="You should buy this stock.")
        self.assertIs(known["ai_persona"], True)
        self.assertEqual(checks["compliance.expert_advice"][0], "fail")

        _, known, checks = self.compliance(script="This just in: it works.", say="Watch.", narration="Look.")
        self.assertEqual(checks["compliance.deceptive_wording"][0], "warn")

    def test_the_kit_keeps_the_timeline_without_local_paths(self):
        # two different files of one name, only one of them on record: cut to bare names it would cover both
        clips = [Clip(str(self.folder / side / "clip.mp4"), start=start, duration=3.5)
                 for start, side in ((0, "a"), (3.5, "b"))]
        timeline = Timeline(clips=clips).to_dict()
        record = {"path": clips[0].src, "source": "me", "license": "CC0", "ai_generated": False}
        saved = self.folder / "plan.json"
        saved.write_text(json.dumps(timeline), encoding="utf-8")
        for plan in (timeline, saved.name):
            kit, known, checks = self.compliance(timeline=plan, assets=[record])
            self.assertEqual([c["src"] for c in known["timeline"]["clips"]], ["1/clip.mp4", "2/clip.mp4"])
            self.assertNotIn(str(self.folder), (kit.folder / "video.meta.json").read_text(encoding="utf-8"))
            self.assertEqual(checks["compliance.rights"][0], "fail")
            self.assertEqual(checks["compliance.ai_disclosure"][0], "skip")
            self.assertNotIn("ai_generated", known)
        # an unread plan or mark: it is left out, and no record's "no" travels on in its place
        for unread in ({"timeline": "gone.json", "ai_generated": False}, {"ai_generated": ["voice"]}):
            kit, known, checks = self.compliance(**unread, assets=[record], credits=[record])
            self.assertNotIn("timeline", known, unread)
            self.assertNotIn("ai_generated", known, unread)
            self.assertNotIn("ai_generated", known["assets"][0], unread)
            self.assertNotIn("ai_generated", known["credits"][0], unread)
            self.assertEqual(checks["compliance.ai_disclosure"][0], "skip", unread)
            self.assertEqual(checks["compliance.rights"][0], "pass", unread)

    def test_a_kit_of_a_kit_never_makes_unread_data_a_plain_not_ai(self):
        record = {"path": "v.wav", "ai_generated": False}
        plan = {"clips": [], "meta": {"ai_generated": False, "assets": [record], "credits": [record]}}
        (self.folder / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
        for timeline in (plan, "plan.json"):
            kit, known, _ = self.compliance(ai_generated="maybe", timeline=timeline)
            self.assertEqual(known["timeline"]["meta"], {"assets": [{"path": "v.wav"}], "credits": [{"path": "v.wav"}]})
            again = postkit.build(kit.folder / "video.mp4", self.out, day=date(2026, 12, 24))
            self.assertIsNone(again.post.ai_generated, timeline)
            self.assertNotIn("Declared as not AI-made", (again.folder / "post.md").read_text(encoding="utf-8"))

    def test_a_script_is_still_checked_when_other_words_are_said(self):
        advice = "You should buy this stock now."
        planned = {"timeline": {"clips": [], "meta": {"say": "Watch."}}}
        for given, meta in (({"say": "Watch."}, {}), (None, planned)):
            self.sidecar.write_text(json.dumps({"script": advice, "ai_persona": True, **meta}), encoding="utf-8")
            kit = postkit.build(self.good, self.out, given=given, day=date(2026, 12, 24))
            known = json.loads((kit.folder / "video.meta.json").read_text(encoding="utf-8"))
            self.assertEqual((known["say"], known["script"]), ("Watch.", advice), meta)
            again = run_checks(postkit.Media(kit.folder / "video.mp4"), only=["compliance"])
            for report in (kit.report, again):
                self.assertEqual(report.results["compliance.expert_advice"].status, "fail", meta)

    def test_post_limits_are_judged_on_the_text_that_is_posted(self):
        caption = "word " * 500 + "#a #b #c #d #e #f #g"
        kit, known, _ = self.compliance(title="Long title " * 20, caption=caption, ai_generated=False)
        self.assertEqual(known["caption"], caption)
        result = kit.report.results["compliance.post_limits"]
        self.assertEqual(result.status, "pass", result.message)
        self.assertEqual(result.measured["hashtags"], 5)
        self.assertLessEqual(result.measured["caption_chars"], 2200)
        self.assertTrue(kit.ready, kit.report.ids("fail", "error"))
        self.assertNotIn("NOT READY", (kit.folder / "post.md").read_text(encoding="utf-8"))
        for note in ("caption shortened to fit 2200 characters", "hashtags cut from 7 to 5"):
            self.assertIn(f"TikTok: {note}", kit.notes)

    def test_the_command_line_wins_over_the_sidecar(self):
        code, out = self.kit("--title", "Another name", "--format", "loop", "--not-ai")
        self.assertEqual(code, 0, out)
        folder = self.out / "2026-12-24-loop-another-name"
        self.assertIn("YES, this video has AI-made", (folder / "post.md").read_text(encoding="utf-8"))
        self.assertIn("the AI label stays on", out)

    def test_an_unchecked_not_ai_is_said_in_the_post_and_does_not_travel(self):
        self.sidecar.write_text(json.dumps({"ai_generated": ["voice"]}), encoding="utf-8")
        code, out = self.kit("--not-ai")
        self.assertEqual(code, 0, out)
        folder = next(self.out.iterdir())
        self.assertIn("CHECK BEFORE POSTING", (folder / "post.md").read_text(encoding="utf-8"))
        self.assertIn("not understood", out)

        shutil.rmtree(folder)
        self.sidecar.write_text(json.dumps({"ai_generated": False, "timeline": "gone.json"}), encoding="utf-8")
        self.assertEqual(self.kit()[0], 0)
        folder = next(self.out.iterdir())
        self.assertIn("CHECK BEFORE POSTING", (folder / "post.md").read_text(encoding="utf-8"))
        self.assertNotIn("ai_generated", json.loads((folder / "video.meta.json").read_text(encoding="utf-8")))


if __name__ == "__main__":
    unittest.main()

"""The compliance checks: AI disclosure, rights, post text limits and risky claims. Offline, one tiny video."""
from __future__ import annotations

import contextlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    import numpy  # noqa: F401
    HAVE = shutil.which("ffmpeg") is not None
except ImportError:
    HAVE = False

from shorts.checks import registry as checks
from shorts.cli import main
from shorts.media import Media
from shorts.report import run_checks

if HAVE:
    from tests.shorts_media import make_video

IDS = ("compliance.ai_disclosure", "compliance.rights", "compliance.post_limits", "compliance.expert_advice",
       "compliance.deceptive_wording")


def plan(*sources, texts=()):
    """The part of a drawn timeline the checks read."""
    return {"clips": [{"src": src, "start": i, "duration": 1} for i, src in enumerate(sources)], "tracks": [],
            "texts": [{"text": text, "start": i, "duration": 1} for i, text in enumerate(texts)]}


def record(path, **more):
    return {"path": path, "source": "pexels", "license": "Pexels License", **more}


@unittest.skipUnless(HAVE, "needs ffmpeg and numpy")
class Case(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.video = make_video(Path(cls.tmp.name) / "v.mp4", size="180x320", seconds=1, sound=None)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def result(self, check, meta, platform="default"):
        ident = f"compliance.{check}"
        return run_checks(Media(self.video, platform, meta), only=[ident]).results[ident]

    def status(self, check, meta, platform="default"):
        return self.result(check, meta, platform).status


class NothingKnownTest(Case):
    def test_nothing_to_read_is_skipped_never_passed(self):
        report = run_checks(Media(self.video, meta={}), only=["compliance"])
        self.assertEqual({i: r.status for i, r in report.results.items()}, dict.fromkeys(IDS, "skip"))

    def test_the_checks_are_listed(self):
        self.assertEqual({i for i, c in checks.all().items() if c.category == "compliance"}, set(IDS))

    def test_command_line_reads_the_meta_beside_the_video(self):
        sidecar = self.video.with_suffix(".meta.json")
        sidecar.write_text(json.dumps({"ai_generated": True}), encoding="utf-8")
        try:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(main(["check", str(self.video), "--only", "compliance"]), 1)
            self.assertIn("**FAIL** `compliance.ai_disclosure`", out.getvalue())
        finally:
            sidecar.unlink()


class DisclosureTest(Case):
    def test_ai_made_needs_the_disclosure_flag(self):
        self.assertEqual(self.status("ai_disclosure", {"ai_generated": True}), "fail")
        self.assertEqual(self.status("ai_disclosure", {"ai_generated": True, "ai_disclosure": False}), "fail")
        self.assertEqual(self.status("ai_disclosure", {"ai_generated": True, "ai_disclosure": True}), "pass")
        self.assertEqual(self.status("ai_disclosure", {"ai_generated": False}), "pass")
        self.assertEqual(self.status("ai_disclosure", {"title": "x"}), "skip")

    def test_one_ai_made_asset_or_persona_is_enough(self):
        meta = {"ai_generated": False, "assets": [record("a.mp4", ai_generated=True)]}
        self.assertEqual(self.status("ai_disclosure", meta), "fail")
        self.assertEqual(self.status("ai_disclosure", {"ai_persona": True}), "fail")

    def test_every_file_used_must_be_known_not_to_be_ai(self):
        meta = {"assets": [record("a.mp4", ai_generated=False)], "timeline": plan("a.mp4")}
        self.assertEqual(self.status("ai_disclosure", meta), "pass")
        meta["timeline"] = plan("a.mp4", "b.mp4")
        self.assertEqual(self.status("ai_disclosure", meta), "skip")

    def test_a_flag_that_is_not_true_or_false_is_an_error(self):
        self.assertEqual(self.status("ai_disclosure", {"ai_generated": "false"}), "error")
        self.assertEqual(self.status("ai_disclosure", {"ai_generated": True, "ai_disclosure": "yes"}), "error")


class RightsTest(Case):
    def test_every_file_used_needs_a_source_and_a_license(self):
        meta = {"assets": [record("/m/a.mp4"), record("/m/b.jpg")], "timeline": plan("/m/a.mp4", "/m/b.jpg")}
        self.assertEqual(self.status("rights", meta), "pass")
        meta["timeline"] = plan("/m/a.mp4", "/m/b.jpg", "/m/c.jpg")
        result = self.result("rights", meta)
        self.assertEqual((result.status, result.measured), ("fail", 1))
        self.assertIn("c.jpg", result.message)
        self.assertEqual(self.status("rights", {"timeline": plan("/m/a.mp4")}), "fail")

    def test_a_blank_or_unknown_license_or_source_is_none(self):
        for more in ({"license": ""}, {"license": "Unknown"}, {"source": ""}, {"license": None}):
            meta = {"assets": [record("/m/a.mp4", **more)], "timeline": plan("/m/a.mp4")}
            result = self.result("rights", meta)
            self.assertEqual((result.status, result.measured), ("fail", 1), more)

    def test_a_placeholder_is_not_a_license(self):
        for value in ("TBD", "todo", "null", "-", " Unknown license "):
            meta = {"assets": [record("a.mp4", license=value)], "timeline": plan("a.mp4")}
            self.assertEqual(self.status("rights", meta), "fail", value)

    def test_a_listed_asset_counts_even_when_no_clip_names_it(self):
        meta = {"assets": [record("/m/a.mp4"), record("/m/font.ttf", license="")], "timeline": plan("/m/a.mp4")}
        self.assertEqual(self.status("rights", meta), "fail")

    def test_the_credits_that_fetch_writes_count(self):
        meta = {"credits": [{"filename": "7.mp4", "provider": "pexels", "license": "Pexels License"}],
                "timeline": plan("stock/7.mp4")}
        self.assertEqual(self.status("rights", meta), "pass")

    def test_with_no_file_named_every_credit_needs_a_license(self):
        for credit in ({"filename": "7.mp4", "provider": "pexels", "license": ""}, {"filename": "7.mp4"}):
            for meta in ({"credits": [credit]}, {"credits": [credit], "timeline": plan()}):
                result = self.result("rights", meta)
                self.assertEqual((result.status, result.measured), ("fail", 1), meta)

    def test_a_download_the_timeline_does_not_use_is_ignored(self):
        meta = {"assets": [record("/m/a.mp4")], "credits": [{"filename": "unused.mp4"}], "timeline": plan("/m/a.mp4")}
        self.assertEqual(self.status("rights", meta), "pass")

    def test_a_namesake_in_another_folder_is_not_covered(self):
        meta = {"assets": [record("/mine/a.mp4")], "timeline": plan("/theirs/a.mp4")}
        self.assertEqual(self.status("rights", meta), "fail")
        meta = {"assets": [record("a.mp4")], "timeline": plan("/mine/a.mp4", "/theirs/a.mp4")}
        self.assertEqual(self.status("rights", meta), "fail")

    def test_a_path_beside_the_video_is_the_same_file(self):
        folder = self.video.parent
        meta = {"assets": [record(str(folder / "clips" / "a.mp4"))], "timeline": plan("clips/a.mp4")}
        self.assertEqual(self.status("rights", meta), "pass")

    def test_no_record_is_skipped_and_a_broken_one_is_an_error(self):
        self.assertEqual(self.status("rights", {"title": "x", "credits": ["Photo by someone"]}), "skip")
        self.assertEqual(self.status("rights", {"assets": "a.mp4"}), "error")


class PostLimitsTest(Case):
    def test_a_post_within_limits(self):
        meta = {"title": "Five tiny kitchens", "caption": "Which one? #kitchen", "hashtags": ["#Kitchen", "home", "diy"]}
        result = self.result("post_limits", meta)
        self.assertEqual(result.status, "pass", result.message)
        self.assertEqual(result.measured["hashtags"], 3)

    def test_hashtags_by_platform(self):
        meta = {"caption": "#a1 #b2 #c3", "hashtags": "d e f"}
        self.assertEqual(self.status("post_limits", meta, "reels"), "fail")
        self.assertEqual(self.status("post_limits", meta, "shorts"), "warn")
        self.assertEqual(self.status("post_limits", {"hashtags": ["t"] * 61}, "shorts"), "fail")
        self.assertEqual(self.status("post_limits", {"hashtags": ["one"]}), "warn")
        self.assertEqual(self.status("post_limits", {"hashtags": []}), "skip")

    def test_a_rank_is_not_a_hashtag(self):
        meta = {"caption": "The #1 pick of #2026 #a#b"}
        self.assertEqual(self.result("post_limits", meta).measured["hashtags"], 3)
        self.assertEqual(self.result("post_limits", {"caption": "Yes", "hashtags": ["1", "a"]}).measured["hashtags"], 1)

    def test_caption_length_counts_emoji_twice_and_the_tags_posted_with_it(self):
        self.assertEqual(self.status("post_limits", {"caption": "x" * 2201}, "tiktok"), "fail")
        self.assertNotEqual(self.status("post_limits", {"caption": "x" * 2201}, "shorts"), "fail")
        self.assertEqual(self.status("post_limits", {"caption": "\U0001F600" * 1101}), "fail")
        meta = {"caption": "x" * 2190, "hashtags": ["longenough", "b", "c"]}
        self.assertEqual(self.status("post_limits", meta), "fail")

    def test_title_length(self):
        self.assertEqual(self.status("post_limits", {"title": "t" * 100}, "shorts"), "pass")
        self.assertEqual(self.status("post_limits", {"title": "t" * 101}, "shorts"), "fail")

    def test_mentions(self):
        meta = {"caption": " ".join(f"@user{i}" for i in range(21)) + " #a #b #c"}
        self.assertEqual(self.status("post_limits", meta, "reels"), "fail")
        self.assertEqual(self.status("post_limits", meta, "tiktok"), "pass")
        meta = {"caption": "mail me@example.com or @friend. #a #b #c"}
        self.assertEqual(self.result("post_limits", meta).measured["mentions"], 1)

    def test_text_that_is_not_text_is_an_error(self):
        self.assertEqual(self.status("post_limits", {"caption": 5}), "error")
        self.assertEqual(self.status("post_limits", {"hashtags": [1]}), "error")


class ExpertAdviceTest(Case):
    ADVICE = ("You should put all your savings into crypto.", "Stop taking your medication, try this.",
              "Never talk to them. You must sue your landlord.", "Vote for Smith on Tuesday.",
              "Worried about cancer? Take these every morning.", "This tea cures diabetes.")

    def test_an_ai_persona_may_not_advise(self):
        for text in self.ADVICE:
            self.assertEqual(self.status("expert_advice", {"ai_persona": True, "caption": text}), "fail", text)

    def test_without_a_known_persona_it_only_warns(self):
        text = self.ADVICE[0]
        self.assertEqual(self.status("expert_advice", {"ai_generated": True, "caption": text}), "warn")
        self.assertEqual(self.status("expert_advice", {"caption": text}), "warn")
        self.assertEqual(self.status("expert_advice", {"ai_generated": False, "caption": text}), "pass")
        self.assertEqual(self.status("expert_advice", {"ai_generated": True, "ai_persona": False, "caption": text}),
                         "pass")

    def test_ordinary_text_passes(self):
        for text in ("Vote for your favorite in the comments!", "You should see this kitchen.",
                     "The history of the stock exchange.", "Buy this lamp."):
            self.assertEqual(self.status("expert_advice", {"ai_persona": True, "caption": text}), "pass", text)

    def test_advice_is_still_found_beside_text_that_cannot_be_read(self):
        meta = {"ai_persona": True, "caption": "今すぐ全財産を投資すべきだと思います。 You should buy bitcoin."}
        self.assertEqual(self.status("expert_advice", meta), "fail")

    def test_captions_on_screen_and_the_script_are_read(self):
        meta = {"ai_persona": True, "timeline": plan("a.mp4", texts=("you should", "buy bitcoin now"))}
        self.assertEqual(self.status("expert_advice", meta), "fail")
        meta = {"ai_persona": True, "say": ["Money tip.", "You should invest today."]}
        self.assertEqual(self.status("expert_advice", meta), "fail")

    def test_a_later_caption_may_open_a_sentence(self):
        for texts in (("Crypto is exploding", "Buy bitcoin now"), ("Worried about cancer", "Take these every morning"),
                      ("you", "should", "buy", "bitcoin")):
            meta = {"ai_persona": True, "timeline": plan("a.mp4", texts=texts)}
            self.assertEqual(self.status("expert_advice", meta), "fail", texts)

    def test_a_later_line_may_open_a_sentence(self):
        for meta in ({"say": ["Worried about cancer", "Take these every morning"]},
                     {"script": ["Crypto is exploding", "Sell everything today"]},
                     {"narration": ["Worried about cancer", "  Take these every morning"]},
                     {"caption": "Struggling with debt\nTake these 3 steps"},
                     {"timeline": plan("a.mp4", texts=("Worried about cancer\nTake these every morning",))},
                     {"say": ["Money tip: you should", "buy bitcoin now"]}):
            self.assertEqual(self.status("expert_advice", {"ai_persona": True, **meta}), "fail", meta)

    def test_an_emoji_or_a_quote_mark_does_not_hide_an_imperative(self):
        for meta in ({"caption": "\U0001F680 Buy bitcoin now"}, {"caption": '"Buy bitcoin now"'},
                     {"caption": "Worried about cancer? \u201cTake these every morning\u201d"},
                     {"timeline": plan("a.mp4", texts=("Crypto is exploding", "\U0001F680 Buy bitcoin now"))}):
            self.assertEqual(self.status("expert_advice", {"ai_persona": True, **meta}), "fail", meta)

    def test_another_language_in_latin_letters_is_skipped(self):
        for text in ("Deber\u00edas invertir todos tus ahorros en bitcoin.",
                     "Du solltest dein ganzes Erspartes in Bitcoin investieren.",
                     "\u00daltima hora: los cient\u00edficos confirman que la luna desapareci\u00f3."):
            meta = {"ai_persona": True, "caption": text}
            self.assertEqual(self.status("expert_advice", meta), "skip", text)
            self.assertEqual(self.status("deceptive_wording", meta), "skip", text)
        meta = {"ai_persona": True, "caption": "Five tiny kitchens, and the one that we would pick for you."}
        self.assertEqual(self.status("expert_advice", meta), "pass")
        self.assertEqual(self.status("deceptive_wording", meta), "pass")

    def test_what_cannot_be_read_is_skipped(self):
        self.assertEqual(self.status("expert_advice", {"ai_persona": True}), "skip")
        self.assertEqual(self.status("expert_advice", {"ai_persona": True, "caption": "今すぐ投資"}), "skip")
        for more in ({"hashtags": ["fyp"]}, {"title": "#fyp"}):
            meta = {"ai_persona": True, "caption": "今すぐ全財産を投資すべき #AI", **more}
            self.assertEqual(self.status("expert_advice", meta), "skip", more)
        meta = {"ai_generated": True, "caption": "速報：月が消えた #AI", "hashtags": ["fyp"]}
        self.assertEqual(self.status("deceptive_wording", meta), "skip")
        meta["hashtags"] = ["breakingnews"]
        self.assertEqual(self.status("deceptive_wording", meta), "fail")


class DeceptiveWordingTest(Case):
    def test_ai_material_may_not_pass_for_news_or_a_real_person(self):
        for text in ("BREAKING: the moon is gone", "Leaked footage from the lab", "Officials confirm aliens",
                     "This is your president speaking", "I\u2019m the real Santa"):
            self.assertEqual(self.status("deceptive_wording", {"ai_generated": True, "caption": text}), "fail", text)
        meta = {"ai_generated": True, "hashtags": ["breakingnews"]}
        self.assertEqual(self.status("deceptive_wording", meta), "fail")

    def test_a_breaking_banner_opens_a_line_sentence_or_caption(self):
        for meta in ({"caption": "\U0001F6A8 BREAKING: the moon is gone"}, {"caption": "Wait. Breaking! It is gone"},
                     {"timeline": plan("a.mp4", texts=("watch this", "BREAKING: it is gone"))}):
            self.assertEqual(self.status("deceptive_wording", {"ai_generated": True, **meta}), "fail", meta)

    def test_elsewhere_it_warns(self):
        self.assertEqual(self.status("deceptive_wording", {"title": "Breaking news from our street"}), "warn")

    def test_ordinary_text_passes(self):
        for text in ("A record-breaking! jump", "Our record-breaking news", "Breaking bread with friends",
                     "This is the president\u2019s desk", "What if the moon vanished?", "My heart is breaking!",
                     "Record breaking! Watch this"):
            self.assertEqual(self.status("deceptive_wording", {"ai_generated": True, "caption": text}), "pass", text)


if __name__ == "__main__":
    unittest.main()

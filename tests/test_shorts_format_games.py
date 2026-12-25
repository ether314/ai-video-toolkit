"""The round games: quiz, this_or_that and myth_vs_fact. All media is generated here."""
from __future__ import annotations

import importlib.util
import itertools
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

NEEDED = ("numpy", "cv2", "PIL")
MISSING = [name for name in NEEDED if importlib.util.find_spec(name) is None]
READY = not MISSING and shutil.which("ffmpeg") and shutil.which("ffprobe")

if READY:
    import cv2
    import numpy as np

    from shorts.assets import Asset
    from shorts.cli import main
    from shorts.formats import make, registry
    from shorts.media import Media
    from shorts.render import render
    from shorts.render.draw import _Text
    from shorts.report import run_checks

GAMES = ("quiz", "this_or_that", "myth_vs_fact")
STRICT = (120, 270, 940, 1248)
QUIZ = [{"question": "Which city is this?", "options": ["Paris", "Rome", "Oslo"], "answer": "b"},
        {"question": "How many legs has a spider?", "answer": "Eight"}]
PAIRS = [{"a": "Beach", "b": "Mountains"}, {"a": "Coffee", "b": "Tea", "pick": "b"}]
MYTHS = [{"claim": "Lightning never strikes twice", "verdict": "myth", "why": ["Towers are hit often"]},
         {"claim": "Honey keeps for years", "verdict": "fact"}]
ROUNDS = {"quiz": QUIZ, "this_or_that": PAIRS, "myth_vs_fact": MYTHS}

# the longest of everything each format lets through, in wide letters
_W = lambda n: ("Wm wmw " * 20)[:n].strip().ljust(n, "w")
LONGEST = {
    "quiz": [{"question": _W(48), "options": [_W(24), "M" + _W(23), "W" + _W(23)], "answer": "c"},
             {"question": _W(24), "answer": _W(28)}],
    "this_or_that": [{"a": _W(28), "b": _W(28), "pick": "a"}, {"a": _W(28), "b": _W(28)}],
    "myth_vs_fact": [{"claim": _W(48), "verdict": "myth", "why": [_W(44), _W(44)]},
                     {"claim": _W(24), "verdict": "fact", "why": _W(44)}],
}


@unittest.skipUnless(READY, "needs ffmpeg, numpy, opencv and Pillow")
class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name).resolve()
        cls.env = mock.patch.dict(os.environ, {"SHORTS_SOUNDS": str(cls.dir / "sounds")})
        cls.env.start()
        cls.photos = []
        for i, color in enumerate(((40, 90, 200), (60, 180, 60), (200, 80, 40), (180, 60, 180))):
            picture = np.full((960, 540, 3), color, np.uint8)
            picture[::40] = 255                                   # not one flat color
            path = cls.dir / "photos" / f"p{i}.png"
            path.parent.mkdir(exist_ok=True)
            cv2.imencode(".png", picture)[1].tofile(path)
            cls.photos.append(Asset(str(path), "image", license="CC0", ai_generated=False))

    @classmethod
    def tearDownClass(cls):
        cls.env.stop()
        cls.tmp.cleanup()

    def build(self, name, rounds=None, assets=None, **options):
        return make(name, list(assets or self.photos), {"rounds": rounds or ROUNDS[name], "seed": 0, **options})

    def shown(self, timeline, text):
        return [t for t in timeline.texts if t.text == text]


class PlanTest(Base):
    def test_each_is_a_format_with_a_plan_that_can_be_drawn(self):
        for name in GAMES:
            with self.subTest(name):
                self.assertIn(name, registry.all())
                timeline = self.build(name)
                self.assertEqual(timeline.validate(), [])
                self.assertEqual(timeline.meta["format"], name)
                prompt = timeline.meta["caption"]
                self.assertIn("omment", prompt)
                last = self.shown(timeline, prompt)[0]
                self.assertEqual(last.role, "cta")
                self.assertAlmostEqual(last.start + last.duration, timeline.duration, places=2)
                self.assertEqual(min(t.start for t in timeline.texts), 0.0)
                self.assertEqual(timeline.to_dict(), self.build(name).to_dict())      # same seed, same plan

    def test_timer_counts_down_with_ticks_then_reveals(self):
        for name in GAMES:
            with self.subTest(name):
                timeline = self.build(name)
                threes, ones = self.shown(timeline, "3"), self.shown(timeline, "1")
                self.assertEqual(len(threes), 2)
                two = self.shown(timeline, "2")[0]
                self.assertAlmostEqual(two.start, threes[0].start + 1.0, places=2)
                ticks = [t.start for t in timeline.tracks if Path(t.src).name.startswith("tick-")]
                self.assertEqual(len(ticks), 6)
                self.assertAlmostEqual(ticks[0], threes[0].start, places=2)
                done = ones[0].start + ones[0].duration
                self.assertTrue(any(abs(t.start - done) < 0.01 and Path(t.src).name.split("-")[0] in ("ding", "buzz")
                                    for t in timeline.tracks))

    def test_quiz_reveals_only_the_right_answer(self):
        timeline = self.build("quiz")
        right, wrong = self.shown(timeline, "B. Rome"), self.shown(timeline, "A. Paris")
        self.assertEqual((len(right), len(wrong)), (2, 1))
        reveal = wrong[0].start + wrong[0].duration
        self.assertAlmostEqual(right[1].start, reveal, places=2)
        self.assertEqual(right[1].position, right[0].position)
        self.assertTrue(right[1].words)                                   # highlighted
        answer = self.shown(timeline, "Eight")[0]
        ticks = [t.start for t in timeline.tracks if Path(t.src).name.startswith("tick-")]
        self.assertGreater(answer.start, ticks[-1])                       # not before the timer ends
        self.assertIn("Answer: Rome", timeline.meta["say"])
        self.assertNotIn("Rome", timeline.meta["caption"])

    def test_this_or_that_splits_the_screen_and_marks_only_a_given_pick(self):
        timeline = self.build("this_or_that")
        self.assertEqual({c.region for c in timeline.clips}, {(0.0, 0.0, 1.0, 0.5), (0.0, 0.5, 1.0, 0.5)})
        top, bottom = timeline.clips[:2]
        self.assertNotEqual(top.src, bottom.src)
        self.assertEqual(len(self.shown(timeline, "LOCKED IN")), 1)
        self.assertEqual(len(self.shown(timeline, "OUR PICK")), 1)
        self.assertEqual(len(self.shown(timeline, "Coffee")), 1)
        self.assertEqual(len(self.shown(timeline, "Tea")), 2)

    def test_this_or_that_halves_differ_when_one_picture_is_named(self):
        two = self.photos[:2]
        for key in ("a_image", "b_image"):
            rounds = [{"a": "x", "b": "y", key: "p0.png"}, {"a": "c", "b": "d"}]
            for seed in range(4):
                with self.subTest(key=key, seed=seed):
                    clips = self.build("this_or_that", rounds, two, seed=seed).clips
                    self.assertEqual(len(clips), 4)
                    for above, below in zip(clips[::2], clips[1::2]):
                        self.assertNotEqual(above.src, below.src)

    def test_myth_vs_fact_stamps_the_verdict_after_the_timer(self):
        timeline = self.build("myth_vs_fact")
        myth, fact = self.shown(timeline, "MYTH")[0], self.shown(timeline, "FACT")[0]
        why = self.shown(timeline, "Towers are hit often")[0]
        self.assertGreater(why.start, myth.start)
        self.assertLess(myth.start, fact.start)
        kinds = [Path(t.src).name.split("-")[0] for t in timeline.tracks]
        self.assertEqual((kinds.count("buzz"), kinds.count("ding")), (1, 1))

    def test_rounds_from_a_file_with_settings_and_named_pictures(self):
        path = self.dir / "quiz.json"
        path.write_text(json.dumps({"title": "Cities", "hook": "GUESS THE CITY", "prompt": "Score?",
                                    "hashtags": ["cities"],
                                    "rounds": [{**QUIZ[0], "image": "p2.png"}]}), encoding="utf-8")
        timeline = self.build("quiz", str(path))
        self.assertEqual({c.src for c in timeline.clips}, {self.photos[2].path})
        self.assertEqual((timeline.meta["title"], timeline.meta["caption"], timeline.meta["hashtags"]),
                         ("Cities", "Score?", ["cities"]))
        self.assertTrue(self.shown(timeline, "GUESS THE CITY"))
        self.assertTrue(self.shown(self.build("quiz", str(path), text="NEW HOOK"), "NEW HOOK"))

    def test_seed_deals_the_unnamed_pictures_and_seconds_stretches_the_reveal(self):
        orders = {tuple(c.src for c in self.build("this_or_that", seed=seed).clips) for seed in range(6)}
        self.assertGreater(len(orders), 1)
        self.assertAlmostEqual(self.build("quiz", seconds=20.0).duration, 20.0, places=1)
        with self.assertRaisesRegex(ValueError, "seconds long"):
            self.build("quiz", seconds=90.0)

    def test_an_audio_asset_is_the_music_and_without_one_a_bed_is_made(self):
        def music(timeline):
            return [t for t in timeline.tracks if t.role == "music"]

        bed = music(self.build("quiz"))
        self.assertTrue(Path(bed[0].src).name.startswith("bed-"))
        self.assertIn(bed[0].src, self.build("quiz").meta["generated"])
        song = Asset(str(self.dir / "song.wav"), "audio", license="CC0")
        timeline = self.build("quiz", assets=[*self.photos, song])
        self.assertEqual([t.src for t in music(timeline)], [song.path])

    def test_wrong_rounds_are_refused(self):
        cases = [
            ("quiz", None, "give the rounds"),
            ("quiz", str(self.dir / "none.json"), "cannot read"),
            ("quiz", [{"question": "Q?", "anwser": "x"}], "unknown keys"),
            ("quiz", [{"question": "Q?"}], "needs answer"),
            ("quiz", [{"question": "Q?", "options": ["a1", "b1"], "answer": "z"}], "none of the options"),
            ("quiz", [{"question": "Q" * 49, "answer": "x"}], "at most 48"),
            ("quiz", [{"question": "Q?", "answer": "x", "image": "nope.png"}], "called 'nope.png'"),
            ("quiz", QUIZ * 6, "1 to 10"),
            ("this_or_that", [{"a": "x", "b": "y", "pick": "c"}], "pick must be"),
            ("myth_vs_fact", [{"claim": "x", "verdict": "maybe"}], "verdict must be"),
            ("myth_vs_fact", [{"claim": "x", "verdict": "fact", "why": ["1", "2", "3"]}], "at most two"),
        ]
        for name, rounds, message in cases:
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                make(name, list(self.photos), {"rounds": rounds} if rounds else {})
        with self.assertRaisesRegex(ValueError, "image or video"):
            make("quiz", [], {"rounds": QUIZ})

    def test_texts_on_screen_together_never_cover_each_other(self):
        for name in GAMES:
            timeline = self.build(name, LONGEST[name], hook=_W(28), prompt=_W(60))
            boxes = []
            for text in timeline.texts:
                drawn = _Text(text, 30, 1080, 1920, STRICT)
                canvas = np.zeros((1920, 1080, 3), np.uint8)
                canvas[:] = (0, 255, 0)
                drawn.draw(canvas, drawn.first)
                rows, cols = np.nonzero((canvas != (0, 255, 0)).any(axis=2))
                boxes.append((text, cols.min(), rows.min(), cols.max(), rows.max()))
            for (a, *one), (b, *two) in itertools.combinations(boxes, 2):
                together = a.start < b.start + b.duration - 0.01 and b.start < a.start + a.duration - 0.01
                apart = one[2] < two[0] or two[2] < one[0] or one[3] < two[1] or two[3] < one[1]
                with self.subTest(name=name, a=a.text, b=b.text):
                    self.assertTrue(apart or not together)


class RenderTest(Base):
    def test_split_screen_and_bed_render_and_pass_the_sound_checks(self):
        for name in GAMES:
            with self.subTest(name):
                timeline = self.build(name, ROUNDS[name][:1])
                timeline.width, timeline.height, timeline.fps = 360, 640, 10
                video = render(timeline, self.dir / f"{name}.mp4")
                results = run_checks(Media(video), only=["audio.loudness", "audio.true_peak", "picture.blank"]) \
                    .to_dict()["results"]
                self.assertEqual({k: v["status"] for k, v in results.items() if v["status"] == "fail"}, {})
                if name == "this_or_that":
                    frame = Media(video).frames(fps=1, width=360)[1][0]
                    self.assertGreater(np.abs(frame[60].astype(int) - frame[580].astype(int)).mean(), 20)

    def test_make_counts_the_synthesized_sounds_as_recorded_and_not_ai(self):
        rounds = self.dir / "one.json"
        rounds.write_text(json.dumps(PAIRS[:1]), encoding="utf-8")
        photos = self.dir / "photos"
        (photos / "credits.json").write_text(
            json.dumps([{"filename": f"p{i}.png", "provider": "own", "license": "CC0"} for i in range(4)]))
        out = self.dir / "out"
        code = main(["make", "this_or_that", "--assets", str(photos), "--not-ai", "-o", str(out),
                     "--option", f"rounds={rounds}"])
        self.assertIn(code, (0, 1))
        meta = json.loads((out / "this-or-that-s0.meta.json").read_text(encoding="utf-8"))
        self.assertIs(meta["ai_generated"], False)
        results = json.loads((out / "this-or-that-s0.report.json").read_text(encoding="utf-8"))["results"]
        self.assertEqual(results["compliance.rights"]["status"], "pass", results["compliance.rights"])
        self.assertEqual(results["compliance.ai_disclosure"]["status"], "pass")


if __name__ == "__main__":
    unittest.main()

"""The list formats: countdown, how_to and scale_comparison, planned from generated media and drawn as drafts."""
from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    import cv2
    import numpy  # noqa: F401
    HAVE = shutil.which("ffmpeg") is not None
except ImportError:
    HAVE = False
try:
    import PIL  # noqa: F401
    HAVE_TEXT = HAVE
except ImportError:
    HAVE_TEXT = False

from shorts.assets import Asset
from shorts.formats import make, registry

if HAVE:
    from shorts.media import Media
    from tests.shorts_media import ffmpeg, make_video


@unittest.skipUnless(HAVE, "needs ffmpeg, numpy and opencv")
class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        root = Path(cls.folder.name)

        def picture(name, color, size="270x480"):
            ffmpeg("-f", "lavfi", "-i", f"color=c={color}:size={size}", "-frames:v", "1", str(root / name))
            return Asset(str(root / name), "image", source="mine", license="own work", ai_generated=False)

        cls.a, cls.b, cls.c = picture("a.png", "red"), picture("b.png", "green"), picture("c.png", "blue")
        cls.wide = picture("wide.png", "yellow", "640x360")
        ffmpeg("-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000", "-t", "2.5", str(root / "song.wav"))
        cls.song = Asset(str(root / "song.wav"), "audio", source="mine", license="own work", ai_generated=False)
        cls.root = root

    def assert_sound(self, timeline, ident):
        self.assertEqual(timeline.validate(), [])
        self.assertEqual(timeline.meta["format"], ident)
        self.assertEqual((timeline.texts[0].start, timeline.texts[0].role), (0.0, "hook"))

    def shown(self, timeline):
        return [Path(clip.src).name for clip in timeline.clips]

    def words(self, timeline, clip):
        """The texts that are up during the last moment of a clip."""
        now = clip.start + clip.duration - 0.05
        return [t.text for t in timeline.texts if t.start <= now < t.start + t.duration]


class CountdownTest(Base):
    def test_counts_down_to_number_one_with_badges_and_the_longest_hold(self):
        plan = make("countdown", [self.a, self.b, self.c, self.song], {"text": "Best | Middle | Last"})
        self.assert_sound(plan, "countdown")
        self.assertEqual(self.shown(plan), ["c.png", "b.png", "a.png"])
        self.assertEqual([self.words(plan, clip) for clip in plan.clips],
                         [["#3", "Last"], ["#2", "Middle"], ["#1", "Best"]])
        self.assertEqual(plan.texts[0].text, "TOP 3")
        lengths = [clip.duration for clip in plan.clips]
        self.assertEqual(max(lengths), lengths[-1])
        self.assertGreater(lengths[-1], sorted(lengths)[-2])
        self.assertEqual(plan.clips[-1].transition, "flash")
        hook = plan.texts[0]
        self.assertTrue(all(t.start >= hook.duration - 1e-3 for t in plan.texts[1:]), "the hook has the screen alone")

    def test_seconds_stretch_the_holds_and_names_stay_optional(self):
        plan = make("countdown", [self.a, self.b], {"seconds": 20, "title": "Which wins?", "seed": 3})
        self.assert_sound(plan, "countdown")
        self.assertAlmostEqual(plan.duration, 20, places=2)
        self.assertGreater(plan.clips[1].duration, plan.clips[0].duration)
        self.assertEqual([t.text for t in plan.texts], ["Which wins?", "#2", "#1"])
        self.assertEqual(plan.tracks, [])
        again = make("countdown", [self.a, self.b], {"seconds": 20, "title": "Which wins?", "seed": 3})
        self.assertEqual(plan.to_dict(), again.to_dict())

    def test_a_short_song_starts_over_and_wide_pictures_are_shown_whole(self):
        plan = make("countdown", [self.a, self.wide, self.song], {})
        starts = [track.start for track in plan.tracks]
        self.assertEqual(starts[:3], [0.0, 2.5, 5.0])
        self.assertLess(starts[-1], plan.duration)
        self.assertEqual([clip.fit for clip in plan.clips], ["blur", "cover"])
        self.assertEqual({record["path"] for record in plan.meta["assets"]},
                         {self.a.path, self.wide.path, self.song.path})

    def test_a_wide_winner_ends_on_the_whole_picture(self):
        plan = make("countdown", [self.wide, self.a], {})
        self.assertEqual((plan.clips[-1].fit, plan.clips[-1].motion), ("blur", "zoom_out"))
        plan = make("countdown", [self.a, self.wide], {})
        self.assertEqual((plan.clips[-1].fit, plan.clips[-1].motion), ("cover", "zoom_in"))

    def test_refuses_what_it_cannot_do(self):
        for assets, options, message in (([self.a, self.song], {}, "at least 2"),
                                         ([self.a, self.b], {"text": "only one"}, "one line per item"),
                                         ([self.a, self.b], {"seconds": 2}, "too short"),
                                         ([self.a, self.b], {"fit": "stretch"}, "fit must be")):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                make("countdown", assets, options)


class HowToTest(Base):
    def test_the_result_comes_first_then_the_numbered_steps(self):
        plan = make("how_to", [self.a, self.b, self.c], {"text": "Mix it | Bake it for a good long while"})
        self.assert_sound(plan, "how_to")
        self.assertEqual(self.shown(plan), ["c.png", "a.png", "b.png"])
        self.assertEqual([self.words(plan, clip) for clip in plan.clips],
                         [["2 STEPS TO THIS"], ["STEP 1 OF 2", "Mix it"],
                          ["STEP 2 OF 2", "Bake it for a good long while"]])
        self.assertGreater(plan.clips[2].duration, plan.clips[1].duration, "a longer line stays up longer")

    def test_the_result_can_be_named_and_every_step_needs_its_words(self):
        assets = [self.a, self.b, self.c]
        plan = make("how_to", assets, {"lines": ["one", "two"], "result": "a.png", "title": "Cake", "seconds": 12})
        self.assertEqual(self.shown(plan), ["a.png", "b.png", "c.png"])
        self.assertAlmostEqual(plan.duration, 12, places=2)
        for options, message in (({"text": "one"}, "one line per step"), ({}, "one line per step"),
                                 ({"text": "one|two", "result": "nope.png"}, "must name one")):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, message):
                make("how_to", assets, options)
        with self.assertRaisesRegex(ValueError, "at least 3"):
            make("how_to", [self.a, self.b], {"text": "one"})


class ScaleComparisonTest(Base):
    def test_sorted_smallest_to_largest_with_one_steady_zoom(self):
        plan = make("scale_comparison", [self.a, self.b, self.wide],
                    {"text": "Elephant | Ant | Cat", "sizes": [3200, 5, 460], "unit": "mm"})
        self.assert_sound(plan, "scale_comparison")
        self.assertEqual(self.shown(plan), ["b.png", "wide.png", "a.png"])
        self.assertEqual([self.words(plan, clip) for clip in plan.clips],
                         [["5 mm", "Ant"], ["460 mm", "Cat"], ["3,200 mm", "Elephant"]])
        self.assertEqual({(clip.motion, clip.duration, clip.fit) for clip in plan.clips}, {("zoom_out", 3.0, "blur")})
        self.assertEqual(plan.meta["order"], "sorted by sizes")

    def test_tiny_sizes_are_written_out_in_full(self):
        plan = make("scale_comparison", [self.a, self.b], {"text": "atom | ant", "sizes": [1e-7, 0.005], "unit": "m"})
        self.assertEqual([t.text for t in plan.texts if t.role == "title"], ["0.0000001 m", "0.005 m"])

    def test_without_sizes_the_order_given_is_kept_and_no_badge_is_made_up(self):
        plan = make("scale_comparison", [self.a, self.b], {"text": "small | big", "seconds": 4})
        self.assertEqual(self.shown(plan), ["a.png", "b.png"])
        self.assertEqual([t.text for t in plan.texts], ["SMALLEST TO LARGEST", "small", "big"])
        self.assertEqual(plan.meta["order"], "as given")
        self.assertAlmostEqual(plan.duration, 4, places=2)

    def test_refuses_what_it_cannot_do(self):
        for options, message in (({}, "one line per item"), ({"text": "a|b", "sizes": [1]}, "positive numbers"),
                                 ({"text": "a|b", "sizes": [1, -2]}, "positive numbers"),
                                 ({"text": "a|b", "sizes": "1,2"}, "positive numbers"),
                                 ({"text": "a|b", "unit": "m"}, "unit needs sizes"),
                                 ({"text": "a|b", "seconds": 2}, "too short")):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, message):
                make("scale_comparison", [self.a, self.b], options)


@unittest.skipUnless(HAVE_TEXT, "needs ffmpeg, numpy, opencv and Pillow")
class DrawnTest(Base):
    def test_each_format_draws_and_a_short_video_keeps_moving(self):
        from shorts.render import render

        clip = make_video(self.root / "short.mp4", size="270x480", seconds=1.0, sound=None)
        video = Asset(str(clip), "video", source="mine", license="own work", ai_generated=False)
        assets = [self.a, video, self.wide, self.song]
        for ident, options in (("countdown", {"text": "Red | Moving | Yellow"}),
                               ("how_to", {"text": "Start here | Then this"}),
                               ("scale_comparison", {"text": "Red | Moving | Yellow"})):
            with self.subTest(format=ident):
                plan = make(ident, list(assets), {**options, "seconds": 8})
                self.assertNotIn("none", [c.motion for c in plan.clips], "a video too short to move is zoomed")
                out = render(plan, self.root / f"{ident}.mp4", draft=True)
                drawn = Media(out)
                self.assertEqual((drawn.video.width, drawn.video.height), (540, 960))
                self.assertAlmostEqual(drawn.duration, 8, delta=0.2)
                self.assertNotIn("render_warnings", drawn.meta)

    def test_a_long_enough_video_is_left_to_move_by_itself(self):
        clip = make_video(self.root / "long.mp4", size="270x480", seconds=6.0, sound=None)
        video = Asset(str(clip), "video", source="mine", license="own work", ai_generated=False)
        plan = make("how_to", [video, self.a, self.b], {"text": "one | two"})
        self.assertEqual(plan.clips[1].motion, "none")


class ListedTest(unittest.TestCase):
    def test_the_formats_are_listed(self):
        self.assertLessEqual({"countdown", "how_to", "scale_comparison"}, set(registry.all()))
        self.assertEqual([name for name in registry.broken if "list" in name or "how_to" in name
                          or "count" in name or "scale" in name], [])


if __name__ == "__main__":
    unittest.main()

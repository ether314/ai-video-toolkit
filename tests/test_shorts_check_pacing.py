"""Shot detection and the pacing checks, on pictures ffmpeg draws itself: flat colors stand still, test patterns
move. No model, no download."""
from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    import numpy as np
    HAVE = shutil.which("ffmpeg") is not None
except ImportError:
    HAVE = False

from shorts import platforms
from shorts.checks import pacing
from shorts.media import Media
from shorts.report import run_checks
from shorts.vision import shots

if HAVE:
    from tests.shorts_media import ffmpeg

LENGTH, STILL, LULL, ENDING = ("pacing.shot_length", "pacing.static_stretch", "pacing.mid_lull",
                               "pacing.dead_ending")
IDS = [LENGTH, STILL, LULL, ENDING]
RED, BLUE, GREEN, WHITE = "color=c=red", "color=c=blue", "color=c=green", "color=c=white"
MOVING = "testsrc2"


def draw(path: Path, *parts, join: str = "concat", fade_in: float = 0, fade_out: float = 0) -> Path:
    """A silent video of `parts`, each (lavfi source, seconds), cut one after another. join="fade" cross-fades
    them over 0.4 s instead, each fade taking 0.4 s off the total. fade_in and fade_out: seconds from and to black."""
    args, graph = [], ""
    for source, seconds in parts:
        joiner = ":" if "=" in source else "="
        args += ["-f", "lavfi", "-t", str(seconds), "-i", f"{source}{joiner}size=270x480:rate=24"]
    if join == "concat":
        graph = "".join(f"[{i}:v]" for i in range(len(parts))) + f"concat=n={len(parts)}:v=1:a=0,format=yuv420p[v]"
    else:
        label, at = "[0:v]", 0.0
        for i in range(1, len(parts)):
            at += parts[i - 1][1] - 0.4
            graph += f"{label}[{i}:v]xfade=transition=fade:duration=0.4:offset={at:g}[x{i}];"
            label = f"[x{i}]"
        graph += f"{label}format=yuv420p[v]"
    fades = []
    if fade_in:
        fades.append(f"fade=t=in:st=0:d={fade_in:g}")
    if fade_out:
        end = sum(seconds for _, seconds in parts)          # concat only
        fades.append(f"fade=t=out:st={end - fade_out:g}:d={fade_out:g}")
    if fades:
        graph = graph.replace("format=yuv420p[v]", ",".join([*fades, "format=yuv420p[v]"]))
    ffmpeg(*args, "-filter_complex", graph, "-map", "[v]", "-c:v", "libx264", "-preset", "ultrafast", str(path))
    return path


@unittest.skipUnless(HAVE, "needs ffmpeg and numpy")
class PacingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name)
        cls.even = draw(cls.tmp / "even.mp4", (RED, 2), (BLUE, 2), (GREEN, 2), (WHITE, 2))
        cls.lull = draw(cls.tmp / "lull.mp4", (RED, 1.5), (BLUE, 1.5), (MOVING, 6), (GREEN, 1.5), (WHITE, 1.5))
        cls.tail = draw(cls.tmp / "tail.mp4", (MOVING, 4), (BLUE, 3.5))
        cls.long_last = draw(cls.tmp / "last.mp4", (RED, 1.5), (BLUE, 1.5), (GREEN, 1.5), (MOVING, 6))

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def results(self, video: Path, meta: dict | None = None) -> dict:
        return run_checks(Media(video, meta=meta or {}), only=IDS).results

    def assertCuts(self, found: list, wanted: list):
        self.assertEqual(len(found), len(wanted), found)
        for got, time in zip(found, wanted):
            self.assertAlmostEqual(got, time, delta=0.2, msg=str(found))

    def test_hard_cuts_are_found_and_cached(self):
        media = Media(self.even, meta={})
        self.assertCuts(shots.cuts(media), [2.0, 4.0, 6.0])
        self.assertCuts([shot.length for shot in shots.shots(media)], [2.0, 2.0, 2.0, 2.0])
        with mock.patch.object(Media, "_decode", side_effect=AssertionError("decoded again")):
            self.assertEqual(len(shots.shots(media)), 4)

    def test_a_cross_fade_is_a_cut(self):
        video = draw(self.tmp / "fade.mp4", (RED, 3), (BLUE, 3), (WHITE, 3), join="fade")
        self.assertCuts(shots.cuts(Media(video, meta={})), [2.8, 5.4])

    def test_movement_is_not_a_cut(self):
        video = draw(self.tmp / "moving.mp4", (MOVING, 6))
        self.assertEqual(shots.cuts(Media(video, meta={})), [])

    def test_the_timeline_tells_where_clips_start(self):
        video = draw(self.tmp / "one.mp4", (MOVING, 6))
        clips = [{"start": 0.0, "duration": 2.0}, {"start": 2.0, "duration": 2.0}, {"start": 4.0, "duration": 2.0},
                 {"start": "soon"}, {"start": 99.0}, "junk"]
        self.assertCuts(shots.cuts(Media(video, meta={"timeline": {"clips": clips}})), [2.0, 4.0])
        self.assertEqual(shots.cuts(Media(video, meta={"timeline": "junk"})), [])

    def test_a_timeline_of_another_length_is_not_believed(self):
        video = draw(self.tmp / "trimmed.mp4", (MOVING, 5.5))
        clips = [{"start": float(at), "duration": 2.0} for at in (0, 2, 4)]
        self.assertEqual(shots.cuts(Media(video, meta={"timeline": {"clips": clips}})), [])

    def test_a_fade_from_and_to_black_is_no_cut(self):
        for seconds in (0.2, 0.3, 0.5, 1.0, 1.5):
            video = draw(self.tmp / f"faded{seconds}.mp4", (MOVING, 8), fade_in=seconds, fade_out=seconds)
            self.assertEqual(shots.cuts(Media(video, meta={})), [], seconds)
        video = draw(self.tmp / "faded_long.mp4", (MOVING, 20), fade_in=0.5, fade_out=0.5)
        results = self.results(video)
        self.assertEqual((results[LENGTH].status, results[LULL].status), ("warn", "skip"))

    def test_cuts_between_the_fades_are_still_found(self):
        video = draw(self.tmp / "cut_faded.mp4", (RED, 2), (BLUE, 2), (GREEN, 2), fade_in=0.5, fade_out=0.5)
        self.assertCuts(shots.cuts(Media(video, meta={})), [2.0, 4.0])

    def test_a_fade_out_does_not_hide_a_frozen_ending(self):
        for seconds in (0.5, 1.0):
            video = draw(self.tmp / f"frozen_fade{seconds}.mp4", (MOVING, 4), (BLUE, 4), fade_out=seconds)
            result = self.results(video)[ENDING]
            self.assertEqual(result.status, "warn", seconds)
            self.assertIn("before it fades out", result.message)
            self.assertAlmostEqual(result.measured, 4 - seconds, delta=0.3)
        moving = draw(self.tmp / "moving_fade.mp4", (MOVING, 8), fade_out=1.0)
        self.assertEqual(self.results(moving)[ENDING].status, "pass")

    def test_the_last_shot_is_compared_only_with_two_or_more_before_it(self):
        video = draw(self.tmp / "two.mp4", (RED, 1), (MOVING, 9))
        result = self.results(video)[ENDING]
        self.assertEqual(result.status, "pass", result.message)
        self.assertNotIn("last shot", result.expected)
        self.assertIn("last shot", self.results(self.even)[ENDING].expected)

    def test_an_even_pace_passes(self):
        results = self.results(self.even)
        self.assertEqual({i: r.status for i, r in results.items()}, dict.fromkeys(IDS, "pass"))
        self.assertAlmostEqual(results[LENGTH].measured, 2.0, delta=0.2)

    def test_long_shots_warn_and_a_format_may_allow_them(self):
        video = draw(self.tmp / "slow.mp4", (RED, 4.5), (BLUE, 4.5), (GREEN, 4.5))
        result = self.results(video)[LENGTH]
        self.assertEqual(result.status, "warn")
        self.assertAlmostEqual(result.measured, 4.5, delta=0.2)
        self.assertEqual(self.results(video, {"format": "how_to"})[LENGTH].status, "pass")
        self.assertEqual(self.results(self.even, {"format": "beat_montage"})[LENGTH].status, "pass")
        self.assertEqual(self.results(video, {"format": "beat_montage"})[LENGTH].status, "warn")

    def test_one_take_is_skipped_when_short_and_warns_when_long(self):
        short = draw(self.tmp / "take.mp4", (MOVING, 8))
        result = self.results(short)[LENGTH]
        self.assertEqual(result.status, "skip", result.message)
        results = self.results(short)
        self.assertEqual((results[STILL].status, results[ENDING].status, results[LULL].status),
                         ("pass", "pass", "skip"))
        long = draw(self.tmp / "long.mp4", (MOVING, 17))
        self.assertEqual(self.results(long)[LENGTH].status, "warn")
        self.assertEqual(self.results(long, {"format": "seamless_loop"})[LENGTH].status, "skip")

    def test_a_still_picture_warns_and_a_slow_zoom_does_not(self):
        frozen = draw(self.tmp / "frozen.mp4", (RED, 7))
        result = self.results(frozen)[STILL]
        self.assertEqual(result.status, "warn")
        self.assertAlmostEqual(result.measured, 7.0, delta=0.2)

        photo = self.tmp / "photo.png"
        ffmpeg("-f", "lavfi", "-i", "testsrc=size=1080x1920", "-frames:v", "1", str(photo))
        zoomed = self.tmp / "zoom.mp4"
        ffmpeg("-i", str(photo), "-vf", "zoompan=z='1+0.15*on/168':x='iw/2-iw/zoom/2':y='ih/2-ih/zoom/2':d=168:"
               "s=270x480:fps=24,format=yuv420p", "-c:v", "libx264", "-preset", "ultrafast", str(zoomed))
        result = self.results(zoomed)[STILL]
        self.assertEqual(result.status, "pass", result.message)

    def test_a_lull_in_the_middle_warns(self):
        result = self.results(self.lull)[LULL]
        self.assertEqual(result.status, "warn")
        self.assertIn("from 3.0s to 9.0s", result.message)

    def test_an_ending_that_stands_still_warns(self):
        result = self.results(self.tail)[ENDING]
        self.assertEqual(result.status, "warn")
        self.assertIn("stands still", result.message)
        self.assertAlmostEqual(result.measured, 3.5, delta=0.2)

    def test_a_last_shot_that_drags_warns(self):
        results = self.results(self.long_last)
        self.assertEqual(results[ENDING].status, "warn")
        self.assertIn("last shot drags", results[ENDING].message)
        self.assertEqual(results[LULL].status, "pass", "the last shot is the ending's matter")

    def test_platforms_json_overrides_the_numbers_also_per_format(self):
        spec = platforms.load()
        spec.values[STILL] = {"max_s": 1.0, "formats": {"quiz": {"max_s": 30.0}}}
        video = draw(self.tmp / "set.mp4", (RED, 4))
        for meta, status in (({}, "warn"), ({"format": "quiz"}, "pass"), ({"format": "beat_montage"}, "warn")):
            media = Media(video, meta=meta)
            media.spec = spec
            self.assertEqual(pacing.static_stretch(media).status, status, meta)

    def test_no_decoded_picture_is_never_a_pass(self):
        class Empty:
            meta: dict = {}
            spec = platforms.load()

            def frames(self, fps, width):
                return np.zeros(0), np.zeros((0, 0, 0, 3), np.uint8)

            def cached(self, key, make):
                return make()

        for check in (pacing.shot_length, pacing.static_stretch, pacing.mid_lull, pacing.dead_ending):
            self.assertEqual(check(Empty()).status, "skip", check.__name__)


if __name__ == "__main__":
    unittest.main()

"""The picture defect checks, on pictures ffmpeg draws itself. No model, no download."""
from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    import numpy as np
    HAVE = shutil.which("ffmpeg") is not None
except ImportError:
    HAVE = False

from shorts.media import Media
from shorts.report import run_checks

if HAVE:
    from tests.shorts_media import ffmpeg

FROZEN, JUDDER, BLUR, BLOCKING = "picture.frozen", "picture.judder", "picture.blur", "picture.blocking"
EXPOSURE, BARS, FLASHING = "picture.exposure", "picture.letterbox", "picture.flashing"
MOVING = "testsrc2=size=540x960:rate=30"


@unittest.skipUnless(HAVE, "needs ffmpeg and numpy")
class PictureDefectsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name)
        cls.good = cls.draw("good", seconds=5)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    @classmethod
    def draw(cls, name: str, *, source: str = MOVING, filters: str = "null", seconds: float = 3,
             encode: tuple = ()) -> Path:
        path = cls.tmp / f"{name}.mp4"
        ffmpeg("-f", "lavfi", "-i", source, "-t", str(seconds), "-vf", f"{filters},format=yuv420p",
               "-c:v", "libx264", "-preset", "ultrafast", *encode, str(path))
        return path

    def result(self, video: Path, ident: str):
        return run_checks(Media(video), only=[ident]).results[ident]

    def assert_status(self, video: Path, ident: str, status: str):
        result = self.result(video, ident)
        self.assertEqual(result.status, status, f"{ident} on {video.name}: {result.message} {result.measured}")
        return result

    def test_a_moving_sharp_picture_passes_everything(self):
        for ident in (FROZEN, JUDDER, BLUR, BLOCKING, EXPOSURE, BARS, FLASHING):
            self.assert_status(self.good, ident, "pass")

    # -------------------------------------------------------------- freeze and judder
    def test_a_frozen_stretch_is_found(self):
        video = self.draw("frozen", filters="trim=duration=2,tpad=stop_mode=clone:stop_duration=4", seconds=6)
        result = self.assert_status(video, FROZEN, "warn")
        self.assertGreater(result.measured, 3)

    def test_repeated_frames_in_motion_are_judder(self):
        uneven = self.draw("uneven", source="testsrc2=size=540x960:rate=24", filters="fps=30", seconds=4)
        self.assert_status(uneven, JUDDER, "warn")
        slow = self.draw("slow", source="testsrc2=size=540x960:rate=15", filters="fps=30", seconds=4)
        self.assert_status(slow, JUDDER, "warn")

    def test_a_very_low_frame_rate_is_judder(self):
        video = self.draw("five", source="testsrc2=size=540x960:rate=5", filters="fps=30", seconds=4)
        result = self.assert_status(video, JUDDER, "warn")
        self.assertIn("5 new pictures a second", result.message)

    def test_a_short_slow_stretch_is_not_judder(self):
        video = self.draw("slow_start", filters="select='gte(t,1)+not(mod(n,2))',fps=30", seconds=10)
        self.assert_status(video, JUDDER, "pass")

    def test_an_even_double_frame_rate_is_smooth(self):
        video = self.draw("double", filters="fps=60", seconds=3)
        self.assert_status(video, JUDDER, "pass")

    # -------------------------------------------------------------- blur and blocking
    def test_a_soft_picture_is_found(self):
        video = self.draw("soft", filters="gblur=sigma=5")
        self.assert_status(video, BLUR, "fail")

    def test_one_soft_shot_among_sharp_ones_warns(self):
        video = self.draw("one_soft", filters="gblur=sigma=5:enable='between(t,3,4.5)',"
                                              "hue=h=120:enable='between(t,3,4.5)'", seconds=8)
        result = self.assert_status(video, BLUR, "warn")
        self.assertIn("soft picture at 3.0", result.message)

    def test_edges_in_one_direction_are_not_soft(self):
        across = ",".join(f"drawbox=x={x}:w=30:h=960:c=white:t=fill" for x in range(0, 540, 60))
        down = ",".join(f"drawbox=y={y}:w=540:h=30:c=white:t=fill" for y in range(0, 960, 60))
        panel = "drawbox=x=100:y=200:w=340:h=500:c=white:t=fill"
        for name, ground, filters in (("across", "black", across), ("down", "black", down), ("panel", "gray", panel)):
            source = f"color=c={ground}:size=540x960:rate=30"
            self.assert_status(self.draw(name, source=source, filters=filters), BLUR, "pass")
            soft = self.draw(f"soft_{name}", source=source, filters=f"{filters},gblur=sigma=5")
            self.assert_status(soft, BLUR, "fail")

    def test_compression_blocks_are_found(self):
        video = self.draw("blocky", source="gradients=size=540x960:rate=30:speed=0.05:c0=0x202040:c1=0xc0a080",
                          filters="scale=68:120:flags=area,scale=544:960:flags=neighbor")
        self.assert_status(video, BLOCKING, "warn")

    # -------------------------------------------------------------- exposure
    def test_under_and_over_exposure_are_found(self):
        dark = self.draw("dark", filters="lutyuv=y=16+(val-16)*0.2:u=128:v=128")
        self.assertIn("underexposed", self.assert_status(dark, EXPOSURE, "fail").message)
        light = self.draw("light", filters="lutyuv=y=200+(val-16)*0.15:u=128:v=128")
        self.assertIn("overexposed", self.assert_status(light, EXPOSURE, "fail").message)

    def test_a_flat_bright_color_is_not_overexposed(self):
        video = self.draw("yellow", filters="drawbox=c=yellow:t=fill,drawbox=x=100:y=100:w=200:h=200:c=blue:t=fill")
        self.assert_status(video, EXPOSURE, "pass")

    # -------------------------------------------------------------- black bars
    def test_letterbox_and_pillarbox_bars_are_found(self):
        letter = self.draw("letter", source="testsrc2=size=540x304:rate=30", filters="pad=540:960:0:328:black")
        self.assertIn("letterbox", self.assert_status(letter, BARS, "fail").message)
        pillar = self.draw("pillar", source="testsrc2=size=480x960:rate=30", filters="pad=540:960:30:0:black")
        self.assertIn("pillarbox", self.assert_status(pillar, BARS, "warn").message)

    def test_a_full_frame_opening_does_not_hide_bars(self):
        video = self.draw("late_bars", filters="drawbox=w=540:h=250:c=black:t=fill:enable='gte(t,1)',"
                                               "drawbox=y=710:w=540:h=250:c=black:t=fill:enable='gte(t,1)'", seconds=8)
        result = self.assert_status(video, BARS, "fail")
        self.assertIn("letterbox", result.message)
        self.assertAlmostEqual(result.measured, 0.52, delta=0.03)

    def test_words_on_a_black_ground_are_not_bars(self):
        video = self.draw("card", source="color=c=black:size=540x960:rate=30",
                          filters="drawbox=x=170:y=400:w=200:h=120:c=white:t=fill,"
                                  "drawbox=x=220:y=500:w=100:h=120:c=white:t=fill")
        self.assert_status(video, BARS, "pass")

    # -------------------------------------------------------------- flashing
    def strobe(self, name: str, hertz: int, color: str = "white", ground: str = "black") -> Path:
        return self.draw(name, source=f"color=c={ground}:size=270x480:rate=30",
                         filters=f"drawbox=c={color}:t=fill:enable='lt(mod(t*{hertz}+0.01,1),0.5)'")

    def test_fast_flashing_fails(self):
        result = self.assert_status(self.strobe("fast", 6), FLASHING, "fail")
        self.assertGreater(result.measured, 3)

    def test_fast_red_flashing_fails(self):
        # a gray as light as pure red, so only the red rule can see it
        result = self.assert_status(self.strobe("red", 6, "red", "0x7f7f7f"), FLASHING, "fail")
        self.assertIn("red flashes", result.message)

    def test_a_fifth_of_the_picture_flashing_fails(self):
        video = self.draw("band", source="color=c=black:size=270x480:rate=30",
                          filters="drawbox=w=270:h=96:c=white:t=fill:enable='lt(mod(t*10+0.01,1),0.5)'")
        self.assert_status(video, FLASHING, "fail")

    def test_a_moving_bar_is_not_flashing(self):
        video = self.draw("sweep", source="color=c=black:size=540x480:rate=30",
                          filters="drawbox=x=200:w=60:h=480:c=white:t=fill,crop=270:480:x='mod(t*270,270)':y=0")
        self.assert_status(video, FLASHING, "pass")

    def test_two_flashes_a_second_pass(self):
        self.assert_status(self.strobe("slow_strobe", 2), FLASHING, "pass")

    def test_a_small_flashing_light_passes(self):
        video = self.draw("lamp", source="color=c=black:size=270x480:rate=30",
                          filters="drawbox=w=60:h=60:c=white:t=fill:enable='lt(mod(t*6+0.01,1),0.5)'")
        self.assert_status(video, FLASHING, "pass")


if __name__ == "__main__":
    unittest.main()

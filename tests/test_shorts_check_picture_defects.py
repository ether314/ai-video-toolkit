"""Frozen, juddering, soft, blocky, badly exposed, letterboxed and flashing pictures.

Offline: generated media only, no downloads, no keys, no faces.
"""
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
    HAVE = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None
except ImportError:
    HAVE = False

from shorts.checks import picture_defects, registry
from shorts.report import run_checks

if HAVE:
    from shorts.media import Media
    from tests.shorts_media import ffmpeg

IDS = ["picture." + name for name in ("frozen", "judder", "blur", "blocking", "exposure", "bars", "flashing")]


@unittest.skipUnless(HAVE, "needs ffmpeg and numpy")
class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.folder = Path(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def video(self, name: str, *, source: str = "testsrc2", size: str = "270x480", seconds: float = 3.0,
              rate: int = 30, filters: str = "", codec: tuple = ("-c:v", "libx264", "-preset", "ultrafast")) -> Path:
        path = self.folder / f"{name}.mp4"
        joiner = ":" if "=" in source else "="
        args = ["-f", "lavfi", "-i", f"{source}{joiner}size={size}:rate={rate}:duration={seconds}"]
        if filters:
            args += ["-vf", filters]
        ffmpeg(*args, *codec, "-pix_fmt", "yuv420p", str(path))
        return path

    def parts(self, name: str, *videos: Path) -> Path:
        path = self.folder / f"{name}.mp4"
        inputs = [arg for video in videos for arg in ("-i", str(video))]
        streams = "".join(f"[{i}:v]" for i in range(len(videos)))
        ffmpeg(*inputs, "-filter_complex", f"{streams}concat=n={len(videos)}:v=1[v]", "-map", "[v]",
               "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(path))
        return path

    def result(self, check: str, video: Path):
        ident = f"picture.{check}"
        return run_checks(Media(video, meta={}), only=[ident]).results[ident]

    def assert_status(self, check: str, video: Path, status: str, *says: str):
        result = self.result(check, video)
        self.assertEqual(result.status, status, f"picture.{check}: {result}")
        for text in says:
            self.assertIn(text, result.message)
        return result


class Library(unittest.TestCase):
    def test_the_seven_checks_are_in_the_library(self):
        self.assertLessEqual(set(IDS), set(registry.all()))
        self.assertNotIn("shorts.checks.picture_defects", registry.broken)


class Clean(Base):
    def test_a_sharp_moving_picture_passes_every_one(self):
        video = self.video("clean", size="540x960")
        results = run_checks(Media(video, meta={}), only=IDS).results
        self.assertEqual({ident: r.status for ident, r in results.items()}, dict.fromkeys(IDS, "pass"), results)


class Frozen(Base):
    def held(self, seconds: float) -> Path:
        return self.video(f"held{seconds}", seconds=2, filters=f"tpad=stop_mode=clone:stop_duration={seconds}")

    def test_a_long_freeze_fails_and_says_when(self):
        result = self.assert_status("frozen", self.held(4), "fail", "2.0-6.0s")
        self.assertAlmostEqual(result.measured, 4.0, delta=0.1)

    def test_a_short_freeze_warns(self):
        self.assert_status("frozen", self.held(2), "warn", "2.0-4.0s")

    def test_a_beat_held_passes(self):
        self.assert_status("frozen", self.held(0.8), "pass")

    def test_one_frame_that_stays_up_counts_for_as_long_as_it_stays(self):
        video = self.video("variable", seconds=7, filters="select='lt(n,30)+gte(n,150)'",
                           codec=("-fps_mode", "vfr", "-c:v", "libx264", "-preset", "ultrafast"))
        self.assert_status("frozen", video, "fail", "1.0-5.0s")


class Judder(Base):
    def test_motion_at_half_the_frame_rate_fails(self):
        result = self.assert_status("judder", self.video("half", rate=15, filters="fps=30"), "fail", "stutters")
        self.assertGreater(result.measured, 0.4)

    def test_film_rate_shown_at_thirty_warns(self):
        result = self.assert_status("judder", self.video("film", rate=24, filters="fps=30"), "warn")
        self.assertAlmostEqual(result.measured, 0.2, delta=0.05)

    def test_every_frame_new_passes(self):
        self.assert_status("judder", self.video("smooth"), "pass")

    def test_a_still_picture_has_no_motion_to_judge(self):
        self.assert_status("judder", self.video("still", source="color=c=gray"), "skip", "motion")


class Blur(Base):
    def test_a_soft_video_fails(self):
        self.assert_status("blur", self.video("soft", size="540x960", filters="gblur=sigma=6"), "fail", "soft")

    def test_only_the_soft_shot_is_named(self):
        sharp = self.video("sharp-shot", size="540x960", seconds=3)
        soft = self.video("soft-shot", source="mandelbrot", size="540x960", seconds=1.5, filters="gblur=sigma=6")
        self.assert_status("blur", self.parts("two-shots", sharp, soft), "warn", "3.0-4.5s")

    def test_a_flat_picture_is_not_judged(self):
        self.assert_status("blur", self.video("flat", source="color=c=gray"), "skip", "no detail")


class Blocking(Base):
    def test_a_starved_encode_fails(self):
        video = self.video("blocks", size="540x960", filters="noise=alls=20:allf=t",
                           codec=("-c:v", "mpeg4", "-qscale:v", "31"))
        self.assert_status("blocking", video, "fail", "blocks")

    def test_a_good_encode_passes(self):
        self.assert_status("blocking", self.video("fine", source="mandelbrot", size="540x960"), "pass")

    def test_a_flat_picture_is_not_judged(self):
        self.assert_status("blocking", self.video("flat2", source="color=c=gray"), "skip")


class Exposure(Base):
    def test_a_picture_with_nothing_bright_fails(self):
        self.assert_status("exposure", self.video("dark", filters="lutyuv=y=val*0.25"), "fail", "too dark")

    def test_a_blown_out_picture_fails(self):
        video = self.video("blown", filters="lutyuv=y='clip(val*2+160,16,235)'")
        self.assert_status("exposure", video, "fail", "washed out")

    def test_a_dark_stretch_warns_and_says_when(self):
        good = self.video("lit", seconds=3)
        dark = self.video("unlit", seconds=1.5, filters="lutyuv=y=val*0.25")
        self.assert_status("exposure", self.parts("then-dark", good, dark), "warn", "too dark at 3.0-4.5s")

    def test_white_letters_on_black_are_not_underexposed(self):
        card = "drawbox=x=60:y=200:w=150:h=40:color=white:t=fill"
        self.assert_status("exposure", self.video("card", source="color=c=black", filters=card), "pass")

    def test_hdr_is_not_judged(self):
        media = Media(self.video("hdr-stand-in"), meta={})
        media.__dict__["video"] = mock.Mock(color_transfer="smpte2084")
        self.assertEqual(picture_defects.exposure(media).status, "skip")


class Bars(Base):
    def test_a_landscape_video_letterboxed_fails(self):
        video = self.video("letterbox", size="270x152", filters="pad=270:480:0:164:black")
        result = self.assert_status("bars", video, "fail", "letterbox")
        self.assertAlmostEqual(result.measured, 0.68, delta=0.02)
        self.assertEqual(result.fixes, ("picture.reframe",))

    def test_pillarbox_bars_fail(self):
        video = self.video("pillarbox", size="190x480", filters="pad=270:480:40:0:black")
        self.assert_status("bars", video, "fail", "pillarbox")

    def test_thin_bars_warn(self):
        video = self.video("thin", size="270x450", filters="pad=270:480:0:15:black")
        self.assert_status("bars", video, "warn", "letterbox")

    def test_a_card_on_black_is_not_letterboxed(self):
        card = ("drawbox=x=100:y=200:w=20:h=40:color=white:t=fill,"
                "drawbox=x=150:y=200:w=20:h=40:color=white:t=fill")
        self.assert_status("bars", self.video("card2", source="color=c=black", filters=card), "pass")

    def test_an_all_black_video_is_not_judged(self):
        self.assert_status("bars", self.video("black", source="color=c=black"), "skip")


class Flashing(Base):
    def flashing(self, name: str, period: float, box: str = "w=iw:h=ih", color: str = "white",
                 ground: str = "black") -> Path:
        draw = f"drawbox=x=0:y=0:{box}:color={color}:t=fill:enable='lt(mod(t,{period}),{period / 2})'"
        return self.video(name, source=f"color=c={ground}", filters=draw)

    def test_four_flashes_a_second_fail(self):
        self.assert_status("flashing", self.flashing("four", 0.25), "fail", "from 0.0s", "seizures")

    def test_two_flashes_a_second_pass(self):
        self.assert_status("flashing", self.flashing("two", 0.5), "pass")

    def test_a_small_blinking_area_passes(self):
        self.assert_status("flashing", self.flashing("small", 0.25, box="w=iw/3:h=ih/3"), "pass")

    def test_red_flashes_of_the_same_brightness_fail(self):
        self.assert_status("flashing", self.flashing("red", 0.25, color="red", ground="0x7f7f7f"), "fail")

    def test_moving_pictures_are_not_flashing(self):
        self.assert_status("flashing", self.video("moving", source="mandelbrot"), "pass")


class NothingDecoded(Base):
    def test_no_frames_is_never_a_pass(self):
        media = Media(self.video("empty-stand-in"), meta={})
        nothing = (np.zeros(0), np.zeros((0, 0, 0, 3), np.uint8))
        with mock.patch.object(picture_defects, "_stream", return_value=iter(())), \
                mock.patch.object(Media, "frames", return_value=nothing):
            results = run_checks(media, only=IDS).results
        self.assertEqual({ident: r.status for ident, r in results.items()}, dict.fromkeys(IDS, "fail"), results)


if __name__ == "__main__":
    unittest.main()

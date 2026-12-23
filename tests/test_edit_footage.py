"""Tests for editkit/footage.py on small generated clips and pictures. No network, no spend.
python -m unittest discover -s tests -v"""
from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from editkit import footage  # noqa: E402

READY = bool(shutil.which("ffmpeg") and shutil.which("ffprobe")
             and all(importlib.util.find_spec(name) for name in ("cv2", "numpy", "scenedetect")))


def ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", *args], check=True, stdin=subprocess.DEVNULL)


def moving_box(path: Path, *, x: int, background: str = "gray", color: str = "red", seconds: float = 2,
               rate: int = 24, size: str = "640x360", extra: tuple[str, ...] = ()) -> Path:
    """A box swaying around `x` pixels on a plain background."""
    ffmpeg("-f", "lavfi", "-i", f"color={background}:s={size}:r={rate}:d={seconds}",
           "-f", "lavfi", "-i", f"color={color}:s=80x80:r={rate}:d={seconds}",
           "-filter_complex", f"[0][1]overlay=x='{x}+40*sin(5*t)':y=140:shortest=1",
           "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", *extra, str(path))
    return path


def channel_means(shot: footage.Shot) -> list[tuple[float, float, float]]:
    """Mean R, G, B of every frame ffmpeg returns for the shot's time span, as a renderer would cut it."""
    raw = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{shot.start}", "-t", f"{shot.end - shot.start}", "-i", shot.path,
         "-vf", "scale=8:8", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"], capture_output=True, check=True,
    ).stdout
    return [tuple(sum(raw[i + c:i + 192:3]) / 64 for c in range(3)) for i in range(0, len(raw), 192)]


@unittest.skipUnless(READY, "needs ffmpeg, numpy, opencv-python and scenedetect")
class FootageTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.said: list[str] = []

    def scan(self, source=None) -> list[footage.Shot]:
        return footage.scan(source or self.dir, say=self.said.append)

    def one(self, path: Path) -> footage.Shot:
        shots = self.scan([path])
        self.assertEqual(len(shots), 1, shots)
        return shots[0]


class CropTest(FootageTest):
    def test_the_crop_follows_a_moving_box(self):
        left = self.one(moving_box(self.dir / "left.mp4", x=80))
        right = self.one(moving_box(self.dir / "right.mp4", x=480))
        self.assertLess(left.focus, 0.3)
        self.assertGreater(right.focus, 0.7)

    def test_a_plain_picture_is_cropped_in_the_middle(self):
        ffmpeg("-f", "lavfi", "-i", "color=gray:s=640x360:r=24:d=1", "-c:v", "libx264", "-pix_fmt", "yuv420p",
               str(self.dir / "plain.mp4"))
        shot = self.one(self.dir / "plain.mp4")
        self.assertAlmostEqual(shot.focus, 0.5, delta=0.02)
        self.assertEqual(shot.motion, [0.0, 0.0])

    def test_portrait_video_is_centered_and_rotation_metadata_is_applied(self):
        tall = self.one(moving_box(self.dir / "tall.mp4", x=20, size="360x640"))
        self.assertEqual(tall.focus, 0.5)
        # The same landscape picture, stored sideways the way a phone does it.
        flat = moving_box(self.dir / "flat.mp4", x=80)
        ffmpeg("-i", str(flat), "-vf", "transpose=clock", "-c:v", "libx264", "-pix_fmt", "yuv420p",
               str(self.dir / "sideways.mp4"))
        try:
            ffmpeg("-display_rotation", "90", "-i", str(self.dir / "sideways.mp4"), "-c", "copy",
                   str(self.dir / "phone.mp4"))
        except subprocess.CalledProcessError:
            self.skipTest("this ffmpeg is too old to write rotation metadata")
        self.assertLess(self.one(self.dir / "phone.mp4").focus, 0.3)

    def test_photos(self):
        ffmpeg("-f", "lavfi", "-i", "color=gray:s=640x360,drawbox=x=480:y=140:w=80:h=80:color=red:t=fill",
               "-frames:v", "1", str(self.dir / "photo.JPG"))
        ffmpeg("-f", "lavfi", "-i", "testsrc2=s=360x640", "-frames:v", "1", str(self.dir / "tall.png"))
        photo, tall = self.scan()
        self.assertGreater(photo.focus, 0.7)
        self.assertEqual((photo.is_image, photo.start, photo.end, photo.fps, photo.motion), (True, 0.0, 3600.0, 30.0, [0.0]))
        self.assertTrue(photo.bt601)                # JPEG color is BT.601
        self.assertEqual((tall.focus, tall.bt601), (0.5, False))


class SceneTest(FootageTest):
    def joined(self, rate: int, first: float, second: float) -> Path:
        a = moving_box(self.dir / "a.tmp.mp4", x=80, background="red", color="black", seconds=first, rate=rate)
        b = moving_box(self.dir / "b.tmp.mp4", x=480, background="blue", color="white", seconds=second, rate=rate)
        ffmpeg("-i", str(a), "-i", str(b), "-filter_complex", "concat=n=2:v=1:a=0", "-c:v", "libx264",
               "-pix_fmt", "yuv420p", str(self.dir / "both.mp4"))
        return self.dir / "both.mp4"

    def check_two_scenes(self, rate: int, first: float, second: float):
        red, blue = self.scan([self.joined(rate, first, second)])
        self.assertEqual(red.start, 0.0)
        for found, expected in ((red.end, first), (blue.start, first), (blue.end, first + second)):
            self.assertAlmostEqual(found, expected, delta=0.06)
        self.assertLess(red.focus, 0.3)             # each scene gets its own crop
        self.assertGreater(blue.focus, 0.7)
        for shot, channel in ((red, 0), (blue, 2)):
            frames = channel_means(shot)
            self.assertGreater(len(frames), (shot.end - shot.start) * rate - 2)
            for means in frames:                    # not one frame of the neighboring scene
                self.assertEqual(means.index(max(means)), channel, means)
            self.assertEqual(len(shot.motion), -int(-(shot.end - shot.start - 1e-6) // 0.5))

    def test_a_hard_cut_gives_two_shots(self):
        self.check_two_scenes(24, 2.0, 1.5)

    def test_a_cut_between_two_measured_frames_of_fast_footage(self):
        self.check_two_scenes(60, 121 / 60, 1.5)

    def test_motion_is_per_half_second_and_higher_when_more_moves(self):
        ffmpeg("-f", "lavfi", "-i", "testsrc2=s=640x360:r=24:d=2", "-vf", "loop=loop=-1:size=1,trim=duration=2",
               "-c:v", "libx264", "-pix_fmt", "yuv420p", str(self.dir / "still.mp4"))
        ffmpeg("-f", "lavfi", "-i", "testsrc2=s=640x360:r=24:d=2", "-vf", "scroll=horizontal=0.02",
               "-c:v", "libx264", "-pix_fmt", "yuv420p", str(self.dir / "pan.mp4"))
        pan, still = self.scan()
        self.assertEqual(len(still.motion), 4)
        self.assertLess(max(still.motion), 0.05)
        self.assertGreater(min(pan.motion), 0.3)
        self.assertLessEqual(max(pan.motion), 1.0)


class LibraryTest(FootageTest):
    def test_color_tags(self):
        sd = moving_box(self.dir / "sd.mp4", x=80, seconds=0.5, extra=("-colorspace", "smpte170m"))
        hdr = moving_box(self.dir / "hdr.mp4", x=80, seconds=0.5)
        ffmpeg("-i", str(hdr), "-vf", "setparams=color_primaries=bt2020:color_trc=smpte2084:colorspace=bt2020nc",
               "-c:v", "libx264", str(self.dir / "pq.mp4"))
        self.assertEqual((self.one(sd).bt601, self.one(sd).hdr), (True, False))
        self.assertEqual((self.one(self.dir / "pq.mp4").hdr, self.one(hdr).hdr), (True, False))

    def test_only_new_or_changed_files_are_analyzed_again(self):
        moving_box(self.dir / "one.mp4", x=80, seconds=1)
        first = self.scan()
        self.assertTrue((self.dir / footage.CACHE_NAME).is_file())
        with mock.patch.object(footage, "_analyze", side_effect=AssertionError("should be cached")):
            self.assertEqual(self.scan(), first)

        (self.dir / "more").mkdir()
        moving_box(self.dir / "more" / "two.mp4", x=480, seconds=1)
        with mock.patch.object(footage, "_analyze", wraps=footage._analyze) as analyze:
            self.assertEqual(len(self.scan()), 2)
            self.assertEqual([call.args[0].name for call in analyze.call_args_list], ["two.mp4"])
            moving_box(self.dir / "one.mp4", x=480, seconds=1.5)
            os.utime(self.dir / "one.mp4", (1, 1))
            self.assertGreater(self.scan()[1].focus, 0.7)       # sorted: more/two.mp4 comes after one.mp4
            self.assertEqual(analyze.call_args_list[-1].args[0].name, "one.mp4")

    def test_bad_and_hidden_files_are_left_out(self):
        moving_box(self.dir / "good.mp4", x=80, seconds=1)
        moving_box(self.dir / ".hidden.mp4", x=80, seconds=1)
        (self.dir / "broken.mp4").write_bytes(b"not a video" * 100)
        (self.dir / "broken.jpg").write_bytes(b"not a picture")
        (self.dir / "notes.txt").write_text("ignored", encoding="utf-8")
        shots = self.scan()
        self.assertEqual([Path(s.path).name for s in shots], ["good.mp4"])
        self.assertTrue(os.path.isabs(shots[0].path))
        for name in ("broken.mp4", "broken.jpg"):
            self.assertTrue(any(line.startswith(f"skipped {name}:") for line in self.said), self.said)

    def test_nothing_usable_is_a_readable_error(self):
        with self.assertRaisesRegex(SystemExit, "No usable video or photo"):
            self.scan()
        (self.dir / "broken.mov").write_bytes(b"junk")
        with self.assertRaisesRegex(SystemExit, "No usable video or photo"):
            self.scan()
        with self.assertRaisesRegex(SystemExit, "No usable video or photo"):
            self.scan([self.dir / "missing.mp4"])
        self.assertTrue(any("not found" in line for line in self.said), self.said)


if __name__ == "__main__":
    unittest.main()

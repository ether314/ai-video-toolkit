"""Tests for the edit kit's 3D assets (editkit/assets.py): input checks, finding Blender, reusing finished
assets, and two tiny real renders that are skipped without Blender. No network, no spend.
python -m unittest discover -s tests -v"""
from __future__ import annotations

import json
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

from editkit import assets  # noqa: E402
from vlogkit.media import probe  # noqa: E402

try:
    import cv2
    import numpy as np
    HAVE_CV = True
except ImportError:
    HAVE_CV = False
HAVE_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))


def quiet(*_):
    pass


def fake_blender(calls: list):
    """Stands in for Blender: writes plain frames of the asked size, and remembers each job."""
    def run(spec, say):
        calls.append(spec)
        channels = 4 if spec["kind"] == "title" else 3
        frame = np.zeros((spec["height"], spec["width"], channels), np.uint8)
        frame[spec["height"] // 3:spec["height"] // 2, spec["width"] // 4:spec["width"] * 3 // 4] = 255
        for i in range(spec["frames"]):
            cv2.imwrite(str(Path(spec["out"]) / f"frame_{i + 1:04d}.png"), frame)
        hit, rest = {"impact": 0.5, "zoom": 0.08}, {"impact": 0.0, "zoom": 0.0}
        meta = [hit if i == 0 else rest for i in range(spec["frames"])]
        (Path(spec["out"]) / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return run


class TempDir(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)


class CheckTest(TempDir):
    def test_bad_input_is_refused_before_blender_is_asked_for(self):
        self.assertEqual(assets.BACKGROUNDS, ("grid", "tunnel", "baubles"))
        with mock.patch.object(assets, "_blender", side_effect=AssertionError("must not render")):
            for bad in (lambda: assets.background("ocean", self.dir / "a.mp4"),
                        lambda: assets.background("grid", self.dir / "a.mp4", color="pink"),
                        lambda: assets.background("grid", self.dir / "a.mp4", seconds=0),
                        lambda: assets.title("  \n ", self.dir / "t"),
                        lambda: assets.title("HI", self.dir / "t", color="#12345"),
                        lambda: assets.title("HI", self.dir / "t", samples=0),
                        lambda: assets.title("HI", self.dir / "t", size=(0, 1920))):
                with self.assertRaises(ValueError):
                    bad()
            with self.assertRaises(FileNotFoundError):
                assets.title("HI", self.dir / "t", font=self.dir / "missing.ttf")


class DiscoveryTest(TempDir):
    def find(self, *, env=None, bpy=False, on_path=None):
        with mock.patch.dict(os.environ, {} if env is None else {"BLENDER": env}), \
                mock.patch.object(assets, "_has_bpy", return_value=bpy), \
                mock.patch.object(assets.shutil, "which", return_value=on_path), \
                mock.patch.object(assets, "_installed", return_value=None):
            if env is None:
                os.environ.pop("BLENDER", None)
            return assets.find_blender()

    def program(self, *parts: str) -> Path:
        path = self.dir.joinpath(*parts)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")
        return path.resolve()

    def test_the_blender_variable_wins_and_may_name_a_mac_app(self):
        exe = self.program("my blender", "blender.exe")
        command = self.find(env=str(exe), bpy=True)
        self.assertEqual(command[0], str(exe))
        self.assertIn("--background", command)
        self.assertEqual(command[command.index("--python-exit-code") + 1], "1")    # a failed script must be noticed
        self.assertEqual(command[-3:], ["--python", str(assets.SCRIPT), "--"])
        inside = self.program("Blender.app", "Contents", "MacOS", "Blender")
        self.assertEqual(self.find(env=str(self.dir / "Blender.app"))[0], str(inside))

    def test_bpy_module_then_blender_on_path(self):
        command = self.find(bpy=True, on_path="/usr/bin/blender")
        self.assertEqual(command[0], sys.executable)
        self.assertEqual(command[-2:], [str(assets.SCRIPT), "--"])
        self.assertEqual(self.find(on_path="/usr/bin/blender")[0], "/usr/bin/blender")

    def test_readable_error_when_there_is_no_blender(self):
        with self.assertRaises(SystemExit) as caught:
            self.find()
        self.assertIn("pip install bpy", str(caught.exception))
        with self.assertRaises(SystemExit) as caught:
            self.find(env=str(self.dir / "nothing-here"), bpy=True)
        self.assertIn("BLENDER is set to", str(caught.exception))

    def test_newest_windows_install_is_picked(self):
        for version in ("Blender 4.2", "Blender 5.10", "Blender 5.3"):
            self.program("Blender Foundation", version, "blender.exe")
        with mock.patch.dict(os.environ, {"ProgramFiles": str(self.dir)}):
            found = assets._installed()
        if not Path("/Applications/Blender.app").exists():
            self.assertEqual(Path(found).parent.name, "Blender 5.10")


@unittest.skipUnless(HAVE_CV and HAVE_FFMPEG, "needs numpy, opencv-python and ffmpeg")
class ReuseTest(TempDir):
    def setUp(self):
        super().setUp()
        self.calls: list = []
        for name, value in (("_blender", fake_blender(self.calls)), ("BACKGROUND_SIZE", (90, 160)),
                            ("BACKGROUND_RENDER", (90, 160))):
            patch = mock.patch.object(assets, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def title(self, **settings):
        return assets.title("night  drive", self.dir / "t", size=(180, 320), say=quiet,
                            **{"seconds": 0.3, "fps": 10, **settings})

    def names(self):
        return sorted(p.name for p in (self.dir / "t").glob("frame_*.png"))

    def test_title_is_rendered_once_until_a_setting_changes(self):
        out = self.title()
        self.assertEqual(out, self.dir / "t")
        self.assertEqual(self.names(), ["frame_0001.png", "frame_0002.png", "frame_0003.png"])
        self.assertEqual(self.calls[0]["text"], "NIGHT DRIVE")
        self.title()
        self.assertEqual(len(self.calls), 1)
        self.title(color="#00ffcc")
        self.assertEqual(len(self.calls), 2)
        (self.dir / "t" / "frame_0002.png").unlink()            # something is missing: draw it again
        self.title(color="#00ffcc")
        self.assertEqual(len(self.calls), 3)
        self.title(seconds=0.2)                                 # shorter: no old frame is left behind
        self.assertEqual(self.names(), ["frame_0001.png", "frame_0002.png"])

    def test_emoji_are_left_out_of_the_lettering(self):
        assets.title("night drive \U0001F525\ufe0f", self.dir / "t", seconds=0.1, fps=10, size=(180, 320), say=quiet)
        self.assertEqual(self.calls[0]["text"], "NIGHT DRIVE")
        with self.assertRaises(ValueError):
            assets.title("\U0001F525", self.dir / "u", say=quiet)

    def test_glow_surrounds_the_letters_on_a_transparent_background(self):
        frame = cv2.imread(str(self.title(seconds=0.2) / "frame_0002.png"), cv2.IMREAD_UNCHANGED)
        self.assertEqual(frame.shape, (320, 180, 4))
        alpha = frame[:, :, 3]
        self.assertEqual(int(alpha[0, 0]), 0)
        self.assertEqual(int(alpha[133, 90]), 255)              # inside the letters
        self.assertGreater(int(alpha[100, 90]), 20)             # just above them: the halo

    def test_background_is_encoded_once_and_loops_the_asked_length(self):
        out = self.dir / "made" / "grid.mp4"
        for _ in range(2):
            self.assertEqual(assets.background("grid", out, seconds=0.5, fps=10, say=quiet), out.resolve())
        self.assertEqual(len(self.calls), 1)
        info = probe(out)
        self.assertEqual((info["width"], info["height"], info["has_audio"]), (90, 160, False))
        self.assertAlmostEqual(info["duration"], 0.5, delta=0.05)
        self.assertEqual(sorted(p.name for p in out.parent.iterdir()), ["grid.mp4", "grid.mp4.json"])
        assets.background("grid", out, seconds=0.5, fps=10, samples=2, say=quiet)
        self.assertEqual(len(self.calls), 2)

    def test_a_failed_render_is_not_kept(self):
        self.title()
        with mock.patch.object(assets, "_blender", side_effect=RuntimeError("boom")):
            with self.assertRaises(RuntimeError):
                self.title(color="#00ffcc")
        self.title()                                            # the old frames are gone, so draw again
        self.assertEqual(len(self.calls), 2)


def blender_works() -> bool:
    try:
        command = assets.find_blender()
    except SystemExit:
        return False
    check = [sys.executable, "-c", "import bpy"] if command[0] == sys.executable else [command[0], "--version"]
    try:
        return subprocess.run(check, capture_output=True, timeout=300).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


@unittest.skipUnless(HAVE_CV and HAVE_FFMPEG, "needs numpy, opencv-python and ffmpeg")
class RealRenderTest(TempDir):
    @classmethod
    def setUpClass(cls):
        if not blender_works():
            raise unittest.SkipTest("Blender is not available (no bpy module, no Blender app)")

    def test_tiny_title(self):
        out = assets.title("night drive", self.dir / "t", size=(180, 320), seconds=1.0, fps=3, samples=1, say=quiet)
        frames = sorted(out.glob("frame_*.png"))
        self.assertEqual(len(frames), 3)
        last = cv2.imread(str(frames[-1]), cv2.IMREAD_UNCHANGED)
        self.assertEqual(last.shape, (320, 180, 4))
        solid = last[:, :, 3] > 245
        self.assertGreater(solid.mean(), 0.02)                  # there is lettering
        self.assertEqual(int(last[0, 0, 3]), 0)                 # on a transparent background
        columns = np.nonzero(solid.any(axis=0))[0]
        self.assertGreaterEqual(columns.min(), 0.10 * 180)      # inside the side margins
        self.assertLessEqual(columns.max(), 0.90 * 180)

    def test_tiny_backgrounds(self):
        with mock.patch.object(assets, "BACKGROUND_SIZE", (90, 160)), \
                mock.patch.object(assets, "BACKGROUND_RENDER", (90, 160)):
            for kind in assets.BACKGROUNDS:
                out = assets.background(kind, self.dir / f"{kind}.mp4", seconds=0.2, fps=10, samples=1, say=quiet)
                info = probe(out)
                self.assertEqual((info["width"], info["height"]), (90, 160))
                self.assertGreater(out.stat().st_size, 500)


if __name__ == "__main__":
    unittest.main()

"""Tests for the post-production repair (vlogkit/retouch.py): synthetic frames and a tiny synthetic video.
No network, no spend.   python -m unittest discover -s tests -v"""
from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    import cv2
    import numpy as np
    HAVE_CV = True
except ImportError:          # the core pipeline needs only requests + ffmpeg; retouching is optional
    HAVE_CV = False

from vlogkit import retouch  # noqa: E402  (imports numpy/cv2 lazily)

LIP, TOOTH, CAVITY, SKIN = (80, 40, 200), (200, 220, 235), (12, 8, 16), (150, 160, 190)   # BGR


def mouth_frame():
    """Skin, a red lip, a dark cavity, a left tooth and an 'odd' tooth with a crack inside and a spike below."""
    rng = np.random.default_rng(1)
    f = np.full((90, 120, 3), SKIN, np.int16) + rng.integers(-6, 7, (90, 120, 3))
    f = np.clip(f, 0, 255).astype(np.uint8)
    f[20:30, 10:110] = LIP
    f[30:60, 10:110] = CAVITY
    f[32:46, 20:48] = TOOTH                     # left tooth
    f[32:46, 54:80] = TOOTH                     # odd tooth
    f[34:42, 66:68] = CAVITY                    # a crack inside it (2 px wide, enclosed)
    f[53:56, 66:69] = TOOTH                     # a stray 3 px speck in the cavity, apart from the tooth
    return f


def slot_frame(odd=True, crack=False):
    """Skin, a red lip, a dark cavity, a wide left tooth and (when odd) a smaller tooth with a 12 px dark slot between."""
    rng = np.random.default_rng(1)
    f = np.full((90, 120, 3), SKIN, np.int16) + rng.integers(-6, 7, (90, 120, 3))
    f = np.clip(f, 0, 255).astype(np.uint8)
    f[20:30, 10:110] = LIP
    f[30:60, 10:110] = CAVITY
    f[32:46, 20:50] = TOOTH                     # left tooth: 30 px wide, bigger than the odd one
    if odd:
        f[32:46, 62:88] = TOOTH                 # odd tooth: 26 px wide
    if odd and crack:
        f[34:42, 74:76] = CAVITY                # a 2 px crack inside it
    return f


ZONE = dict(ref=1, k0=0, k1=2, box=[5, 5, 115, 40], win=[16, 26, 90, 58], wide=[50, 30, 84, 58],
            notch=[48, 40, 52, 52], odd=[52, 30, 82, 58], smooth=[52, 30, 82, 54], ramp=1, temporal=1)
# the two teeth of slot_frame, seen through a wide rectangle that takes in both of them
SLOT = dict(ref=2, k0=0, k1=4, box=[5, 5, 115, 40], win=[16, 26, 90, 58], wide=[20, 30, 90, 58],
            notch=[48, 33, 64, 45], odd=[62, 30, 88, 58], smooth=[62, 30, 88, 54], ramp=1, temporal=2, st=3.5)
IDENT5 = {k: np.array([[1, 0, 0], [0, 1, 0]], np.float64) for k in range(5)} if HAVE_CV else {}
SLOT_SPOT = (slice(37, 41), slice(53, 58))      # the middle of the slot, 3 to 8 px from the left tooth


@unittest.skipUnless(HAVE_CV, "numpy and opencv-python are optional")
class ToothRepairTest(unittest.TestCase):
    def test_zone_description_is_checked(self):
        with self.assertRaises(ValueError) as caught:
            retouch.check_zone({k: v for k, v in ZONE.items() if k != "odd"})
        self.assertIn("'odd'", str(caught.exception))
        with self.assertRaises(ValueError):
            retouch.check_zone({**ZONE, "ref": 9})
        self.assertEqual(retouch.check_zone(ZONE)["rc"], retouch.DEFAULTS["rc"])     # defaults are filled in

    def test_crack_is_filled_stray_speck_is_removed_and_the_rest_is_untouched(self):
        frames = {k: mouth_frame() for k in range(3)}
        ident = np.array([[1, 0, 0], [0, 1, 0]], np.float64)
        fixed = retouch.repair_zone(frames, ZONE, T={k: ident for k in range(3)})
        self.assertEqual(sorted(fixed), [0, 1, 2])
        before, after = frames[1], fixed[1]
        self.assertLess(before[36:40, 66:68].mean(), 40)                 # the crack is dark...
        self.assertGreater(after[36:40, 66:68].mean(), 120)              # ...and is tooth-coloured afterwards
        self.assertGreater(before[54, 67].mean(), 150)                   # the speck is bright...
        self.assertLess(after[54, 67].mean(), 70)                        # ...and has gone back to cavity
        outside = np.ones(before.shape[:2], bool)
        outside[22:62, 12:94] = False                                    # the window plus a margin
        self.assertTrue(np.array_equal(before[outside], after[outside]))
        self.assertTrue(np.array_equal(before[20:60, 20:44], after[20:60, 20:44]))   # the left tooth, lip and cavity

    def test_repair_fades_in_and_out_at_the_ends_of_the_zone(self):
        frames = {k: mouth_frame() for k in range(3)}
        ident = np.array([[1, 0, 0], [0, 1, 0]], np.float64)
        fixed = retouch.repair_zone(frames, {**ZONE, "ramp": 3}, T={k: ident for k in range(3)})
        change = {k: float(np.abs(fixed[k].astype(int) - frames[k].astype(int)).sum()) for k in fixed}
        self.assertLess(change[0], change[1])                            # the first frame is repaired only partly
        self.assertLess(change[2], change[1])

    def test_a_wide_slot_between_two_teeth_is_bridged_only_when_gap_is_set(self):
        frames = {k: slot_frame() for k in range(5)}
        self.assertLess(frames[2][SLOT_SPOT].mean(), 40)                             # a dark slot, 12 px wide
        disc_only = retouch.repair_zone(frames, SLOT, T=IDENT5)
        self.assertLess(disc_only[2][SLOT_SPOT].mean(), 60)                          # the closing disc cannot span it
        bridged = retouch.repair_zone(frames, {**SLOT, "gap": 15}, T=IDENT5)
        self.assertGreater(bridged[2][SLOT_SPOT].mean(), 120)                        # the row-by-row bridge does
        self.assertLess(bridged[2][52:58, 54:58].mean(), 60)                         # the cavity under the teeth stays dark

    def test_the_outline_kept_is_the_one_in_the_odd_rectangle_not_the_biggest(self):
        frames = {k: slot_frame(crack=True) for k in range(5)}
        fixed = retouch.repair_zone(frames, SLOT, T=IDENT5)                          # no bridge: two separate teeth
        self.assertLess(frames[2][36:40, 74:76].mean(), 40)
        self.assertGreater(fixed[2][36:40, 74:76].mean(), 120)                       # the crack in the odd tooth is filled
        self.assertGreater(fixed[2][38, 66:72].mean(), 150)                          # and the odd tooth was not erased

    def test_a_bridge_that_only_some_frames_show_stays_closed_in_all_of_them(self):
        # the odd tooth is too dim to find in frames 0-2, so no bridge can be built there; frames 3 and 4 have one
        frames = {k: slot_frame(odd=k >= 3) for k in range(5)}
        zone = {**SLOT, "gap": 15}
        majority = retouch.repair_zone(frames, zone, T=IDENT5)
        sticky = retouch.repair_zone(frames, {**zone, "bridge_vote": 0.25}, T=IDENT5)
        self.assertLess(majority[2][SLOT_SPOT].mean(), 60)                           # 2 of 5 frames is not a majority
        self.assertGreater(sticky[2][SLOT_SPOT].mean(), 120)                         # but it is enough for bridge_vote
        self.assertLess(sticky[0][36:40, 66:70].mean(), 60)                          # no trail where no bridge was ever built

    def test_the_fill_rectangle_covers_a_slot_beside_a_tooth_only_in_its_frames(self):
        frames = {k: slot_frame(odd=False) for k in range(5)}                        # nothing to bridge to
        zone = {**SLOT, "st": 5.0, "fill": [48, 33, 62, 45], "fill_frames": [1, 3]}
        fixed = retouch.repair_zone(frames, zone, T=IDENT5)
        for k in (0, 4):
            self.assertTrue(np.array_equal(fixed[k][SLOT_SPOT], frames[k][SLOT_SPOT]))
        for k in (1, 2, 3):
            self.assertGreater(fixed[k][SLOT_SPOT].mean(), 100)
        self.assertTrue(np.array_equal(fixed[2][20:30], frames[2][20:30]))           # the lip is never painted
        self.assertTrue(np.array_equal(fixed[2][50:58], frames[2][50:58]))           # nor the cavity below the fill rectangle

    def test_fill_strength_fades_in_and_out_over_the_ramp(self):
        z = retouch.check_zone({**SLOT, "ramp": 3, "fill": [48, 33, 62, 45], "fill_frames": [10, 20]})
        got = [round(retouch._fill_strength(k, z), 2) for k in (9, 10, 11, 12, 15, 19, 20, 21)]
        self.assertEqual(got, [0.0, 0.33, 0.67, 1.0, 1.0, 0.67, 0.33, 0.0])
        self.assertEqual(retouch._fill_strength(5, retouch.check_zone(SLOT)), 0.0)    # no fill rectangle: off
        self.assertEqual(retouch._fill_strength(5, retouch.check_zone({**SLOT, "fill": [48, 33, 62, 45]})), 1.0)


@unittest.skipUnless(HAVE_CV, "numpy and opencv-python are optional")
class SnowTest(unittest.TestCase):
    def test_flakes_fall_only_over_the_sky_and_only_after_the_start(self):
        sky = np.zeros((160, 96, 3), np.uint8)
        sky[:80] = (110, 50, 30)                 # navy sky (BGR): blue-dominant
        sky[80:] = (70, 110, 170)                # a warm person: red-dominant
        snow = retouch.Snow(96, 160, 12, start=1.0, end=3.0, fade_in=0.2, fade_out=0.2, count=400)
        self.assertTrue(np.array_equal(snow.apply(sky, 6), sky))                 # 0.5 s: not started
        self.assertTrue(np.array_equal(snow.apply(sky, 40), sky))                # 3.3 s: over
        out = snow.apply(sky, 20).astype(int)                                    # 1.67 s: full
        changed = (np.abs(out - sky.astype(int)).sum(axis=2) > 0)
        self.assertGreater(changed[:80].mean(), 0.01)
        self.assertLess(changed[80:].mean(), changed[:80].mean() / 3)            # behind the person: hardly anything
        self.assertGreaterEqual(out.min(), 0)
        self.assertTrue((out >= sky.astype(int)).all())                          # flakes only ever brighten
        again = retouch.Snow(96, 160, 12, start=1.0, end=3.0, fade_in=0.2, fade_out=0.2, count=400)
        self.assertTrue(np.array_equal(again.apply(sky, 20), snow.apply(sky, 20)))   # deterministic


@unittest.skipUnless(HAVE_CV, "numpy and opencv-python are optional")
class VideoEditTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.src = Path(cls.tmp.name) / "src.mp4"
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                        "testsrc2=size=96x160:rate=12", "-f", "lavfi", "-i", "sine=frequency=330", "-t", "3",
                        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", str(cls.src)],
                       check=True)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @staticmethod
    def seconds(path, stream):
        out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", stream, "-show_entries", "stream=duration",
                              "-of", "csv=p=0", str(path)], capture_output=True, text=True, check=True).stdout
        return float(out.split()[0])

    def test_a_span_is_cut_from_picture_and_sound_together_and_snow_is_added(self):
        dst = Path(self.tmp.name) / "edit.mp4"
        said = []
        report = retouch.retouch_video(
            self.src, dst, {"cut": {"from": 12, "to": 24, "fade": 0.1},
                            "snow": {"start": 0.1, "end": 1.9, "fade_in": 0.2, "fade_out": 0.2, "count": 30}},
            crf=18, say=said.append)
        self.assertEqual((report["frames_in"], report["frames_out"], report["cut"]), (36, 24, [12, 24]))
        self.assertTrue(report["snow"])
        self.assertAlmostEqual(self.seconds(dst, "v:0"), 2.0, delta=0.05)
        self.assertAlmostEqual(self.seconds(dst, "a:0"), 2.0, delta=0.08)       # sound is cut with the picture

    def test_an_interrupted_edit_leaves_no_half_video_and_keeps_the_one_that_was_there(self):
        folder = Path(self.tmp.name) / "stopped"
        folder.mkdir()
        dst = folder / "muse_edit.mp4"
        dst.write_bytes(b"the edit that was there")
        snow = {"start": 0.1, "end": 2.9, "count": 30}
        calls = []

        def stopped(snow_layer, frame, k):           # Ctrl+C after half of the frames have gone to ffmpeg
            calls.append(k)
            if len(calls) > 18:
                raise KeyboardInterrupt
            return frame

        with mock.patch.object(retouch.Snow, "apply", stopped), self.assertRaises(KeyboardInterrupt):
            retouch.retouch_video(self.src, dst, {"snow": snow}, crf=18)
        self.assertEqual(dst.read_bytes(), b"the edit that was there")
        self.assertEqual([p.name for p in folder.iterdir()], ["muse_edit.mp4"])

    def test_without_a_cut_nothing_is_dropped_and_a_bad_cut_is_refused(self):
        dst = Path(self.tmp.name) / "same.mp4"
        report = retouch.retouch_video(self.src, dst, {}, crf=18)
        self.assertEqual((report["frames_in"], report["frames_out"], report["cut"]), (36, 36, None))
        self.assertAlmostEqual(self.seconds(dst, "a:0"), self.seconds(self.src, "a:0"), delta=0.08)
        with self.assertRaises(ValueError):
            retouch.retouch_video(self.src, Path(self.tmp.name) / "bad.mp4", {"cut": {"from": 20, "to": 10}})


class CoreStaysLightTest(unittest.TestCase):
    def test_importing_the_module_needs_neither_numpy_nor_opencv(self):
        code = ("import sys\nsys.modules['cv2'] = None\nsys.modules['numpy'] = None\n"
                "from vlogkit import retouch\n"
                "box = [0, 0, 1, 1]\n"
                "print('rc', retouch.check_zone(dict(ref=1, k0=0, k1=2, box=box, win=box, wide=box, notch=box, odd=box,"
                " smooth=box))['rc'])\n"
                "try:\n    retouch.head_chain({}, 0, 0, 0, (0, 0, 1, 1))\nexcept RuntimeError as e:\n    print(e)\n")
        out = subprocess.run([sys.executable, "-X", "utf8", "-c", code], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("rc 2.5", out.stdout)                                      # zones can be checked without them
        self.assertIn("pip install numpy opencv-python", out.stdout)             # running a repair says what to install


if __name__ == "__main__":
    unittest.main()

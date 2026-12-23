"""Tests for cutting the subject out so a title can sit behind it.
Offline: nothing is ever downloaded. The tests of the real model are skipped unless it is already on disk.
    python -m unittest discover -s tests -v"""
from __future__ import annotations

import dataclasses
import hashlib
import os
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    import cv2
    import numpy as np
    import requests

    from editkit import cutout
    HAVE = True
except ImportError:          # the editor's packages are optional (requirements-edit.txt)
    HAVE = False

HEIGHT, WIDTH = 480, 270
NO_NETWORK = {"side_effect": AssertionError("the tests must not download anything")}


def scene():
    """A red box on grey, and the same box as the mask a network would give for it."""
    frame = np.full((HEIGHT, WIDTH, 3), 90, np.uint8)
    frame[200:360, 60:200] = (20, 20, 200)
    truth = np.zeros((HEIGHT, WIDTH), np.float32)
    truth[200:360, 60:200] = 1
    return frame, cv2.resize(cv2.resize(truth, (80, 80), interpolation=cv2.INTER_AREA), (320, 320))


def fake(rough):
    """A Cutout whose network always answers `rough`, without loading any model."""
    cut = object.__new__(cutout.Cutout)
    cut._predict = lambda frame: rough
    return cut


@unittest.skipUnless(HAVE, "needs numpy, OpenCV and requests")
class CompositeTest(unittest.TestCase):
    def setUp(self):
        self.frame = np.full((40, 60, 3), 10, np.uint8)
        self.titled = self.frame.copy()
        self.titled[10:20, 10:50] = 250                      # the "text"
        self.mask = np.zeros((40, 60), np.uint8)
        self.mask[:, :30] = 255                              # the subject covers the left half
        self.mask[:, 30:35] = 128

    def test_subject_goes_over_the_text_and_the_rest_of_the_text_stays(self):
        before = self.frame.copy(), self.titled.copy()
        out = cutout.behind(self.frame, self.titled, self.mask)
        self.assertEqual(out[15, 20].tolist(), [10, 10, 10])
        self.assertEqual(out[15, 45].tolist(), [250, 250, 250])
        self.assertTrue(125 <= out[15, 32, 0] <= 135)        # a soft edge is a blend of the two
        np.testing.assert_array_equal(self.frame, before[0])
        np.testing.assert_array_equal(self.titled, before[1])

    def test_no_subject_or_no_text_changes_nothing(self):
        empty = np.zeros((40, 60), np.uint8)
        np.testing.assert_array_equal(cutout.behind(self.frame, self.titled, empty), self.titled)
        np.testing.assert_array_equal(cutout.behind(self.frame, self.frame, self.mask), self.frame)

    def test_sizes_must_match(self):
        with self.assertRaises(ValueError):
            cutout.behind(self.frame, self.titled, self.mask[:10])

    def test_hidden_says_how_much_of_the_title_is_covered(self):
        half = np.zeros((40, 60), np.uint8)
        half[:, :30] = 255
        self.assertAlmostEqual(cutout.hidden(self.frame, self.titled, half), 0.5)
        self.assertEqual(cutout.hidden(self.frame, self.titled, np.zeros_like(half)), 0.0)
        self.assertEqual(cutout.hidden(self.frame, self.frame, half), 0.0)


@unittest.skipUnless(HAVE, "needs numpy, OpenCV and requests")
class MaskTest(unittest.TestCase):
    def test_edges_follow_the_picture(self):
        frame, rough = scene()
        mask = fake(rough).mask(frame)
        self.assertEqual((mask.shape, mask.dtype), ((HEIGHT, WIDTH), np.dtype(np.uint8)))
        self.assertGreater(mask[206:354, 66:194].min(), 245)
        outside = mask.copy()
        outside[194:366, 54:206] = 0
        self.assertLess(outside.max(), 10)

    def test_a_faint_or_tiny_find_is_no_subject(self):
        frame, rough = scene()
        self.assertFalse(fake(rough * 0.65).mask(frame).any())
        speck = np.zeros((320, 320), np.float32)
        speck[:10, :10] = 1
        self.assertFalse(fake(speck).mask(frame).any())

    def test_flicker_is_damped_and_movement_is_followed(self):
        before = np.full((4, 4), 200, np.uint8)
        flicker = cutout._steady(np.full((4, 4), 230, np.uint8), before)
        self.assertTrue(200 < flicker[0, 0] < 225)
        moved = cutout._steady(np.zeros((4, 4), np.uint8), np.full((4, 4), 255, np.uint8))
        self.assertLess(moved[0, 0], 50)

    def test_previous_mask_counts_only_when_it_is_the_same_size(self):
        frame, rough = scene()
        cut = fake(rough)
        alone = cut.mask(frame)
        np.testing.assert_array_equal(cut.mask(frame, previous=np.zeros((10, 10), np.uint8)), alone)
        self.assertLess(cut.mask(frame, previous=np.zeros_like(alone))[280, 130], alone[280, 130])


@unittest.skipUnless(HAVE, "needs numpy, OpenCV and requests")
class ModelFileTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        patcher = mock.patch.dict(os.environ, {"EDIT_MODELS": folder.name})
        patcher.start()
        self.addCleanup(patcher.stop)

    def reply(self, data: bytes):
        response = mock.MagicMock()
        response.__enter__.return_value = response
        response.iter_content.return_value = [data]
        return mock.patch.object(cutout.requests, "get", return_value=response)

    def test_a_missing_runtime_is_explained(self):
        with mock.patch.dict(sys.modules, {"onnxruntime": None}):
            self.assertIn("pip install onnxruntime", cutout.available())
            with self.assertRaisesRegex(RuntimeError, "pip install onnxruntime"):
                cutout.Cutout()

    def test_unknown_model_names_the_choices(self):
        with self.assertRaisesRegex(ValueError, "silueta"):
            cutout.model_path("nope")

    def test_a_good_download_is_kept_and_not_fetched_again(self):
        spec = dataclasses.replace(cutout.MODELS["silueta"], sha256=hashlib.sha256(b"model").hexdigest())
        with mock.patch.dict(cutout.MODELS, {"silueta": spec}):
            with self.reply(b"model"):
                path = cutout._fetch("silueta", lambda line: None)
            self.assertEqual(path.read_bytes(), b"model")
            with mock.patch.object(cutout.requests, "get", **NO_NETWORK):
                self.assertEqual(cutout._fetch("silueta", lambda line: None), path)

    def test_a_damaged_download_is_thrown_away(self):
        with self.reply(b"not the model"), self.assertRaisesRegex(RuntimeError, "damaged"):
            cutout._fetch("silueta", lambda line: None)
        self.assertEqual(list(self.folder.iterdir()), [])

    def test_no_network_says_where_to_put_the_file(self):
        with mock.patch.object(cutout.requests, "get", side_effect=requests.ConnectionError("offline")):
            with self.assertRaisesRegex(RuntimeError, "save it as .*silueta.onnx"):
                cutout._fetch("silueta", lambda line: None)


@unittest.skipUnless(HAVE and cutout.available() is None and cutout.model_path().is_file(),
                     "needs onnxruntime and a model that has already been downloaded")
class RealModelTest(unittest.TestCase):
    def test_finds_an_obvious_subject_and_is_the_same_from_several_threads(self):
        frame = np.full((960, 540, 3), 120, np.uint8)
        cv2.circle(frame, (270, 500), 150, (20, 30, 210), -1, cv2.LINE_AA)
        with mock.patch.object(cutout.requests, "get", **NO_NETWORK):
            cut = cutout.Cutout()
        mask = cut.mask(frame)
        self.assertGreater(mask[500, 270], 240)
        self.assertLess(mask[60, 60], 15)
        with ThreadPoolExecutor(4) as pool:
            for other in pool.map(cut.mask, [frame] * 8):
                self.assertLess(np.abs(other.astype(int) - mask).mean(), 1.0)


if __name__ == "__main__":
    unittest.main()

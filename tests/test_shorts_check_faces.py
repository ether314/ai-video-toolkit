"""The face checks, with stand-ins for the two models: a "face" is a block of pure red, green or blue, and two faces
are the same one when their colors are. No model is downloaded and no real face is used."""
from __future__ import annotations

import os
import shutil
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
    HAVE = shutil.which("ffmpeg") is not None
except ImportError:
    HAVE = False

from shorts import models
from shorts.media import Media
from shorts.report import run_checks

if HAVE:
    from tests.shorts_media import ffmpeg

CUT, COVERED, SMALL, DRIFT = "picture.face_cut", "picture.face_covered", "picture.face_small", "content.face_drift"
IDS = [CUT, COVERED, SMALL, DRIFT]
MIDDLE = (180, 280, 180, 220)       # x, y, w, h on 540x960: well inside every safe zone


class Detector:
    turned = False                  # True: the nose sits beside the eyes, as on a face seen from the side

    @classmethod
    def create(cls, model, config, size, score, nms, top_k):
        return cls()

    def detect(self, image):
        high = image.max(axis=2) > 150
        pure = high & (np.sort(image, axis=2)[:, :, 1] < 100)
        count, _, stats, _ = cv2.connectedComponentsWithStats(pure.astype(np.uint8))
        rows = []
        for x, y, w, h, area in stats[1:count]:
            if area < 20:
                continue
            nose = x + w * (0.9 if self.turned else 0.5)
            rows.append([x, y, w, h, x + 0.3 * w, y + 0.4 * h, x + 0.7 * w, y + 0.4 * h, nose, y + 0.6 * h,
                         x + 0.35 * w, y + 0.8 * h, x + 0.65 * w, y + 0.8 * h, 0.95])
        return 1, np.array(rows, np.float32) if rows else None


class SideDetector(Detector):
    turned = True


class FailingDetector(Detector):
    def detect(self, image):
        raise cv2.error("unsupported input shape")


class Recognizer:
    @classmethod
    def create(cls, model, config):
        return cls()

    def alignCrop(self, image, row):
        x, y, w, h = (int(value) for value in row[:4])
        return image[y:y + h, x:x + w]

    def feature(self, crop):
        return crop.reshape(-1, 3).mean(axis=0).reshape(1, 3)


def draw(path: Path, *boxes, seconds: float = 4.0, size: str = "540x960", background: str = "gray",
         change: tuple = (), fade: tuple = ()) -> Path:
    """`boxes` are ((x, y, w, h), color, from, to); `change` is (color, from) for the background,
    `fade` (from, seconds) fades the background to black."""
    filters = []
    if fade:
        filters.append(f"fade=t=out:st={fade[0]}:d={fade[1]}")
    if change:
        filters.append(f"drawbox=x=0:y=0:w=iw:h=ih:color={change[0]}:t=fill:enable='gte(t,{change[1]})'")
    for (x, y, w, h), color, start, end in boxes:
        filters.append(f"drawbox=x={x}:y={y}:w={w}:h={h}:color={color}:t=fill:enable='gte(t,{start})*lt(t,{end})'")
    ffmpeg("-f", "lavfi", "-i", f"color=c={background}:size={size}:rate=16", "-t", str(seconds),
           "-vf", ",".join(filters) or "null", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
           str(path))
    return path


@unittest.skipUnless(HAVE, "needs ffmpeg, numpy and OpenCV")
class FaceCheckTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.fetch = self.patch(models, "fetch", mock.Mock(return_value=self.tmp / "stand-in.onnx"))
        self.patch(cv2, "FaceDetectorYN", Detector)
        self.patch(cv2, "FaceRecognizerSF", Recognizer)

    def patch(self, target, name, value):
        patcher = mock.patch.object(target, name, value, create=True)
        patcher.start()
        self.addCleanup(patcher.stop)
        return value

    def results(self, *boxes, meta=None, **options):
        report = run_checks(Media(draw(self.tmp / "v.mp4", *boxes, **options), meta=meta), only=IDS)
        self.assertEqual(sorted(report.results), sorted(IDS))
        self.assertEqual(report.ids("error"), [], report.to_markdown())
        return report.results

    def statuses(self, results):
        return {ident: result.status for ident, result in results.items()}

    def test_a_face_in_the_middle_passes(self):
        results = self.results((MIDDLE, "red", 0, 4))
        self.assertEqual(self.statuses(results), dict.fromkeys(IDS, "pass"))

    def test_the_detector_finds_faces_once_for_all_four_checks(self):
        self.results((MIDDLE, "red", 0, 4))
        self.assertEqual([call.args[0] for call in self.fetch.call_args_list], ["yunet", "sface"])

    def test_a_face_cut_off_by_the_edge_warns(self):
        result = self.results(((0, 300, 160, 200), "red", 0, 4))[CUT]
        self.assertEqual(result.status, "warn", result)
        self.assertIn("frame edge at 0.0s", result.message)

    def test_a_face_that_only_passes_the_edge_is_not_reported(self):
        results = self.results(((0, 300, 160, 200), "red", 1.0, 1.4), (MIDDLE, "red", 1.4, 4))
        self.assertEqual(results[CUT].status, "pass", results[CUT])

    def test_a_face_under_the_buttons_fails_and_near_them_warns(self):
        low = self.results(((180, 710, 180, 200), "red", 0, 4))[COVERED]
        self.assertEqual(low.status, "fail", low)
        near = self.results(((180, 540, 180, 180), "red", 0, 4))[COVERED]
        self.assertEqual(near.status, "warn", near)

    def test_a_face_under_the_buttons_for_one_sample_passes_and_says_why(self):
        under = (180, 710, 180, 200)
        result = self.results((MIDDLE, "red", 0, 1.0), (under, "red", 1.0, 1.4), (MIDDLE, "red", 1.4, 4))[COVERED]
        self.assertEqual(result.status, "pass", result)
        self.assertGreater(result.measured, 0.25)           # the worst single sample
        self.assertIn("no two samples in a row", result.expected)

    def test_zones_are_not_judged_on_a_wide_video(self):
        result = self.results(((390, 160, 180, 220), "red", 0, 4), size="960x540")[COVERED]
        self.assertEqual(result.status, "skip")
        self.assertIn("9:16", result.message)

    def test_tiny_faces_warn(self):
        results = self.results(((250, 400, 36, 44), "red", 0, 4))
        self.assertEqual(results[SMALL].status, "warn", results[SMALL])
        self.assertEqual({results[i].status for i in (CUT, COVERED, DRIFT)}, {"skip"})
        self.assertEqual(results[SMALL].measured, 1.0)      # the share of tiny frames, which decides the result

    def test_a_small_face_behind_a_large_one_is_left_alone(self):
        results = self.results((MIDDLE, "red", 0, 4), ((0, 800, 36, 44), "blue", 0, 4))
        self.assertEqual(self.statuses(results), dict.fromkeys(IDS, "pass"))

    def test_a_face_changing_within_a_shot_warns(self):
        result = self.results((MIDDLE, "red", 0, 2), (MIDDLE, "lime", 2, 4))[DRIFT]
        self.assertEqual(result.status, "warn", result)
        self.assertLess(result.measured, 0.363)
        self.assertIn("2.0s", result.message)

    def test_another_face_after_a_cut_is_not_a_change(self):
        result = self.results((MIDDLE, "red", 0, 2), (MIDDLE, "lime", 2, 4), change=("black", 2))[DRIFT]
        self.assertEqual(result.status, "pass", result)

    def test_a_cut_over_one_backdrop_is_known_from_the_timeline(self):
        boxes = (MIDDLE, "red", 0, 2), (MIDDLE, "lime", 2, 4)
        meta = {"timeline": {"clips": [{"start": 0.0}, {"start": 2.0}]}}
        result = self.results(*boxes, meta=meta)[DRIFT]
        self.assertEqual(result.status, "pass", result)

    def test_another_face_during_a_fade_is_not_a_change(self):
        boxes = (MIDDLE, "red", 0, 2), (MIDDLE, "lime", 2, 6)
        result = self.results(*boxes, seconds=6.0, fade=(1.5, 1.0))[DRIFT]
        self.assertEqual(result.status, "pass", result)

    def test_two_faces_side_by_side_are_followed_apart(self):
        result = self.results(((70, 300, 130, 170), "red", 0, 4), ((330, 300, 130, 170), "lime", 0, 4))[DRIFT]
        self.assertEqual(result.status, "pass", result)

    def test_a_face_seen_from_the_side_is_not_compared(self):
        self.patch(cv2, "FaceDetectorYN", SideDetector)
        result = self.results((MIDDLE, "red", 0, 2), (MIDDLE, "lime", 2, 4))[DRIFT]
        self.assertEqual(result.status, "skip", result)

    def test_no_face_is_skipped_not_passed(self):
        results = self.results(seconds=2)
        self.assertEqual(self.statuses(results), dict.fromkeys(IDS, "skip"))
        self.assertIn("no face", results[CUT].message)

    def test_a_missing_model_is_skipped_and_asked_for_once(self):
        self.fetch.side_effect = models.ModelUnavailable("could not download the yunet model")
        results = self.results((MIDDLE, "red", 0, 2), seconds=2)
        self.assertEqual(self.statuses(results), dict.fromkeys(IDS, "skip"))
        self.assertIn("yunet", results[DRIFT].message)
        self.assertEqual(self.fetch.call_count, 1)

    def test_a_missing_recognizer_skips_only_the_comparison(self):
        def fetch(name):
            if name == "sface":
                raise models.ModelUnavailable("could not download the sface model")
            return self.tmp / "stand-in.onnx"
        self.fetch.side_effect = fetch
        results = self.results((MIDDLE, "red", 0, 4))
        self.assertEqual(self.statuses(results), {CUT: "pass", COVERED: "pass", SMALL: "pass", DRIFT: "skip"})

    def test_a_model_opencv_cannot_run_is_skipped(self):
        self.patch(cv2, "FaceDetectorYN", FailingDetector)
        results = self.results((MIDDLE, "red", 0, 2), seconds=2)
        self.assertEqual(self.statuses(results), dict.fromkeys(IDS, "skip"))
        self.assertIn("cannot run the yunet model", results[CUT].message)

    def test_a_model_opencv_cannot_load_is_skipped(self):
        mock.patch.stopall()
        broken = self.tmp / "broken.onnx"
        broken.write_bytes(b"not a model")
        with mock.patch.object(models, "fetch", return_value=broken), \
                mock.patch.dict(os.environ, {"OPENCV_LOG_LEVEL": "SILENT"}):
            results = self.results((MIDDLE, "red", 0, 2), seconds=2)
        self.assertEqual(self.statuses(results), dict.fromkeys(IDS, "skip"))
        self.assertIn("cannot load the yunet model", results[CUT].message)


if __name__ == "__main__":
    unittest.main()

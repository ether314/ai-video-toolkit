"""The safe zone check for on-screen text, with stand-ins for the two OCR models: "text" is a bright block, found by
the stand-in detector; a white one reads as HI, a yellow one cannot be read, and the two pale yellows read with middling
confidence. No model is downloaded."""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    import cv2  # noqa: F401
    import numpy as np
    import onnxruntime
    HAVE = shutil.which("ffmpeg") is not None
except ImportError:
    HAVE = False

from shorts import models
from shorts.checks import safe_zones
from shorts.media import Media
from shorts.report import run_checks
from shorts.vision import text

if HAVE:
    from tests.shorts_media import ffmpeg

ZONE = "text.safe_zone"
# x, y, w, h on 540x960, where the strict zone is 60..470 x 135..624 and the hard one 32..470 x 96..718
MIDDLE = (150, 380, 200, 26)
NEAR = (150, 650, 200, 26)          # under the strict zone, inside the hard one
UNDER = (150, 800, 200, 26)         # under both
PALE, PALER = "0xffff70", "0xffffd8"    # read with confidence 0.6: PALE as HI, PALER as HIHI
# 10x10 dots under both zones. The detector grows each to about 17 px of 960, which is 34 px of 1920.
SPECKS = [((x, y, 10, 10), "white", 0, 3) for x, y in ((60, 780), (200, 830), (330, 870), (450, 910), (120, 930))]
LIST = """Global:
  model_name: stand-in
PostProcess:
  name: CTCLabelDecode
  character_dict:
  - H
  - I
  - ''''
  - '"'
  - \\
  - "\\u3000"
  - "\\x41"
  - \u3000
"""


class Session:
    """Stands in for onnxruntime.InferenceSession: which of the two models it is follows from the file's name."""

    def __init__(self, path, providers=None):
        self.detects = "det" in Path(path).name

    def get_inputs(self):
        return [SimpleNamespace(name="x")]

    def run(self, outputs, feed):
        data = feed["x"]
        if self.detects:
            picture = data[0].transpose(1, 2, 0) * text.STD + text.MEAN
            bright = (picture[:, :, 1] > 0.8) & (picture[:, :, 2] > 0.8)       # white or yellow
            return [bright.astype(np.float32)[None, None]]
        row = data[0, 0, 24]                                                   # blue along the middle row
        blue = float(np.median(row[row != 0]))                                 # without the padding
        steps = ((1, 1), (2, 1), (4, 2))                                       # H H (blank) I reads as HI
        if 0.4 < blue < 0.85:
            steps = ((1, 1), (2, 2), (3, 1), (4, 2))                           # HIHI
        score = 0.9 if blue >= 0.85 else 0.6 if blue > -0.5 else 0.2
        chances = np.zeros((1, 6, 10), np.float32)                             # blank, 8 listed, space
        chances[0, :, 0] = 1.0
        for step, index in steps:
            chances[0, step] = 0.0
            chances[0, step, index] = score
        return [chances]


def draw(path: Path, *blocks, seconds: float = 3.0, size: str = "540x960") -> Path:
    """`blocks` are ((x, y, w, h), color, from, to)."""
    filters = [f"drawbox=x={x}:y={y}:w={w}:h={h}:color={color}:t=fill:enable='gte(t,{start})*lt(t,{end})'"
               for (x, y, w, h), color, start, end in blocks]
    ffmpeg("-f", "lavfi", "-i", f"color=c=0x404040:size={size}:rate=16", "-t", str(seconds),
           "-vf", ",".join(filters) or "null", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
           str(path))
    return path


@unittest.skipUnless(HAVE, "needs ffmpeg, numpy, OpenCV and onnxruntime")
class SafeZoneTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        (self.tmp / "list.yml").write_text(LIST, encoding="utf-8")
        self.missing = ()
        self.fetch = self.patch(models, "fetch", mock.Mock(side_effect=self.path_for))
        self.patch(onnxruntime, "InferenceSession", Session)

    def path_for(self, name):
        if name in self.missing:
            raise models.ModelUnavailable(f"could not download the {name} model")
        return self.tmp / ("list.yml" if name == "ppocr-rec-chars" else f"{name}.onnx")

    def patch(self, target, name, value):
        patcher = mock.patch.object(target, name, value)
        patcher.start()
        self.addCleanup(patcher.stop)
        return value

    def result(self, *blocks, **options):
        report = run_checks(Media(draw(self.tmp / "v.mp4", *blocks, **options)), only=[ZONE])
        self.assertEqual(report.ids("error"), [], report.to_markdown())
        return report.results[ZONE]

    def test_text_in_the_middle_passes(self):
        result = self.result((MIDDLE, "white", 0, 3))
        self.assertEqual((result.status, result.measured), ("pass", 0), result)

    def test_text_between_the_zones_warns(self):
        result = self.result((NEAR, "white", 0, 3))
        self.assertEqual(result.status, "warn", result)
        self.assertIn("strict safe zone at 0.0s: 'HI'", result.message)

    def test_text_outside_the_hard_zone_fails(self):
        for block in (UNDER, (150, 30, 200, 26), (4, 380, 200, 26), (330, 380, 200, 26)):
            with self.subTest(block=block):
                result = self.result((MIDDLE, "white", 0, 3), (block, "white", 1.0, 3))
                self.assertEqual(result.status, "fail", result)
                self.assertIn("hard safe zone at 1.0s: 'HI'", result.message)
                self.assertGreater(result.measured, 12)

    def test_large_text_may_overlap_by_its_own_margin(self):
        # About 40 px (on 1080x1920) past the hard box: nothing for a 400 px block of letters, too much for a line.
        self.patch(text, "UNCLIP", 0.0)
        self.assertEqual(self.result(((150, 540, 200, 198), "white", 0, 3)).status, "warn")
        self.assertEqual(self.result(((150, 712, 200, 26), "white", 0, 3)).status, "fail")

    def test_text_outside_for_one_sample_passes_and_says_how_far(self):
        result = self.result((MIDDLE, "white", 0, 3), (UNDER, "white", 1.0, 1.4))
        self.assertEqual(result.status, "pass", result)
        self.assertGreater(result.measured, 12)

    def test_a_one_sample_flash_does_not_set_how_far_a_failure_was(self):
        near = ((150, 710, 200, 26), "white", 0, 1.0)
        alone = self.result(near)
        flashed = self.result(near, ((150, 900, 200, 26), "white", 2.0, 2.4))
        self.assertEqual((alone.status, flashed.status), ("fail", "fail"), flashed)
        self.assertEqual(flashed.measured, alone.measured)

    def test_a_shape_that_cannot_be_read_does_not_fail(self):
        result = self.result((MIDDLE, "white", 0, 3), (UNDER, "yellow", 0, 3))
        self.assertEqual(result.status, "pass", result)

    def test_only_unreadable_shapes_are_skipped_not_passed(self):
        for block in (MIDDLE, UNDER):
            result = self.result((block, "yellow", 0, 3))
            self.assertEqual(result.status, "skip", result)
            self.assertIn("could be read", result.message)

    def test_tiny_text_is_not_judged(self):
        self.patch(text, "UNCLIP", 0.0)
        result = self.result(((150, 850, 40, 8), "white", 0, 3))
        self.assertEqual(result.status, "skip", result)
        self.assertIn("too small", result.message)

    def test_specks_in_the_background_are_not_text(self):
        result = self.result((MIDDLE, "white", 0, 3), *SPECKS)
        self.assertEqual((result.status, result.measured), ("pass", 0), result)

    def test_only_specks_are_skipped(self):
        result = self.result(*SPECKS)
        self.assertEqual(result.status, "skip", result)
        self.assertIn("too small", result.message)

    def test_a_tilted_pair_of_specks_is_judged_by_its_short_side(self):
        # 16 px thick and 40 long at 45 degrees in a 960 px frame: the upright box around it is 40 px tall.
        quad = ((100, 900), (128, 928), (117, 939), (89, 911))
        box = text.Box((89 / 540, 900 / 960, 128 / 540, 939 / 960), quad, 0.9)
        self.assertGreater(box.height, safe_zones.MIN_HEIGHT)
        self.assertLess(safe_zones._line_height(box, np.zeros((960, 540, 3))), safe_zones.MIN_HEIGHT)

    def test_two_letters_need_more_confidence_than_a_word(self):
        result = self.result((MIDDLE, "white", 0, 3), (UNDER, PALE, 0, 3))
        self.assertEqual(result.status, "pass", result)
        result = self.result((MIDDLE, "white", 0, 3), (UNDER, PALER, 0, 3))
        self.assertEqual(result.status, "fail", result)
        self.assertIn("'HIHI'", result.message)

    def test_no_text_is_skipped_not_passed(self):
        result = self.result()
        self.assertEqual(result.status, "skip", result)
        self.assertIn("no text found", result.message)

    def test_other_shapes_are_skipped_without_asking_for_a_model(self):
        result = self.result((MIDDLE, "white", 0, 3), size="960x540")
        self.assertEqual(result.status, "skip", result)
        self.assertIn("9:16", result.message)
        self.fetch.assert_not_called()

    def test_any_missing_model_is_skipped(self):
        for name in ("ppocr-det", "ppocr-rec", "ppocr-rec-chars"):
            with self.subTest(name=name):
                self.missing = (name,)
                result = self.result((UNDER, "white", 0, 3))
                self.assertEqual(result.status, "skip", result)
                self.assertIn(f"the {name} model", result.message)

    def test_a_missing_detector_is_asked_for_once(self):
        self.missing = ("ppocr-det",)
        media = Media(draw(self.tmp / "v.mp4"))
        for _ in range(2):
            with self.assertRaises(models.ModelUnavailable):
                text.find(media)
        self.assertEqual(self.fetch.call_count, 1)

    def test_a_model_onnxruntime_cannot_load_is_skipped(self):
        def broken(path, providers=None):
            raise ValueError("invalid protobuf")
        with mock.patch.object(onnxruntime, "InferenceSession", broken):
            result = self.result((UNDER, "white", 0, 3))
        self.assertEqual(result.status, "skip", result)
        self.assertIn("cannot load the ppocr-det model", result.message)

    def test_a_list_that_does_not_fit_the_model_is_skipped(self):
        (self.tmp / "list.yml").write_text(LIST.replace("  - H\n", ""), encoding="utf-8")
        result = self.result((UNDER, "white", 0, 3))
        self.assertEqual(result.status, "skip", result)
        self.assertIn("does not fit", result.message)

    def test_the_text_is_read_from_its_box(self):
        media = Media(draw(self.tmp / "v.mp4", (MIDDLE, "white", 0, 3)))
        sample = text.find(media)[0]
        self.assertEqual(len(sample.boxes), 1)
        left, top, right, bottom = sample.boxes[0].box
        self.assertTrue(left < 150 / 540 < 350 / 540 < right and top < 380 / 960 < 406 / 960 < bottom, sample.boxes)
        line = text.Reader().read(sample.image, sample.boxes[0])
        self.assertEqual(line.text, "HI")
        self.assertAlmostEqual(line.score, 0.9, places=5)


class CharacterListTest(unittest.TestCase):
    def test_quoted_escaped_and_blank_looking_entries(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "inference.yml"
            path.write_bytes(LIST.replace("\n", "\r\n").encode("utf-8"))
            self.assertEqual(text.characters(path), ["H", "I", "'", '"', "\\", "\u3000", "A", "\u3000"])
            path.write_text("PostProcess:\n  name: other\n", encoding="utf-8")
            with self.assertRaises(models.ModelUnavailable):
                text.characters(path)

    def test_the_list_is_pinned_like_a_model(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.dict(os.environ, {"SHORTS_MODELS": tmp, "SHORTS_OFFLINE": "1"}):
            self.assertEqual(models.path_of("ppocr-rec-chars").name, "ppocr-rec-chars.yml")
            self.assertEqual(models.path_of("ppocr-rec").name, "ppocr-rec.onnx")
            models.path_of("ppocr-rec-chars").write_text("character_dict:\n- x\n", encoding="utf-8")
            with self.assertRaises(models.ModelUnavailable):
                models.fetch("ppocr-rec-chars")


if __name__ == "__main__":
    unittest.main()

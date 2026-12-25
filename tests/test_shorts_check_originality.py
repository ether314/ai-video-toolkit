"""The originality checks: reused footage, slideshows without a story, corner watermarks."""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from PIL import Image, ImageDraw

from shorts import originality
from shorts.media import Media
from shorts.report import run_checks
from shorts_media import ffmpeg

W, H = 270, 480


def scene(folder: Path, seed: int) -> Path:
    """A still picture of its own: a smooth random landscape of colors with a few hard-edged shapes."""
    path = folder / f"scene{seed}.png"
    if not path.is_file():
        rng = np.random.default_rng(seed)
        image = Image.fromarray(rng.integers(20, 235, (8, 5, 3), dtype=np.uint8)).resize((W, H), Image.BICUBIC)
        draw = ImageDraw.Draw(image)
        for _ in range(6):
            x, y = int(rng.integers(0, W - 60)), int(rng.integers(90, H - 200))
            box = [x, y, x + int(rng.integers(25, 90)), y + int(rng.integers(25, 90))]
            draw.rectangle(box, fill=tuple(int(v) for v in rng.integers(0, 255, 3)))
        image.save(path)
    return path


def video(path: Path, pictures: list, *, each: float = 2.0, size: str = f"{W}x{H}", crf: int = 23,
          overlay: Path | None = None, extra: str = "") -> Path:
    """The pictures one after another, `each` seconds apiece; `overlay` is a see-through PNG laid over all of it."""
    inputs, chains = [], []
    for i, picture in enumerate(pictures):
        inputs += ["-loop", "1", "-framerate", "12", "-t", str(each), "-i", str(picture)]
        chains.append(f"[{i}:v]scale={size.replace('x', ':')},setsar=1[v{i}]")
    joined = "".join(f"[v{i}]" for i in range(len(pictures)))
    graph = ";".join(chains) + f";{joined}concat=n={len(pictures)}:v=1:a=0{extra}[all]"
    out = "[all]"
    if overlay:
        inputs += ["-i", str(overlay)]
        graph += f";[all][{len(pictures)}:v]overlay=0:0[marked]"
        out = "[marked]"
    ffmpeg(*inputs, "-filter_complex", graph, "-map", out, "-c:v", "libx264", "-preset", "ultrafast",
           "-crf", str(crf), "-pix_fmt", "yuv420p", str(path))
    return path


class Case(unittest.TestCase):
    CHECK = ""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.folder = Path(cls.tmp.name).resolve()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        self.history = self.folder / self.id().rsplit(".", 1)[-1] / "delivered.json"
        patch = mock.patch.dict(os.environ, {"SHORTS_HISTORY": str(self.history)})
        patch.start()
        self.addCleanup(patch.stop)

    def make(self, name: str, seeds: list, **options) -> Path:
        return video(self.folder / f"{name}.mp4", [scene(self.folder, seed) for seed in seeds], **options)

    def result(self, path: Path, *, meta: dict | None = None, platform: str = "default"):
        return run_checks(Media(path, platform, meta=meta), only=[self.CHECK]).results[self.CHECK]


class Reuse(Case):
    CHECK = "originality.reuse"

    def test_no_history_is_skipped_not_passed(self):
        result = self.result(self.make("first", [1, 2]))
        self.assertEqual(result.status, "skip", result.message)

    def test_a_reencoded_resized_reupload_fails(self):
        originality.record(self.make("posted", [1, 2, 3]))
        again = self.make("again", [1, 2, 3], size="180x320", crf=34)
        result = self.result(again)
        self.assertEqual(result.status, "fail", result.message)
        self.assertGreater(result.measured, 0.95)
        self.assertIn("posted.mp4", result.message)

    def test_the_share_of_reused_shots_decides(self):
        originality.record(self.make("old", [1, 2, 3]))
        mostly_old = self.result(self.make("mostly-old", [3, 1, 4]))
        self.assertEqual(mostly_old.status, "fail", mostly_old.message)
        self.assertAlmostEqual(mostly_old.measured, 2 / 3, delta=0.1)
        mostly_new = self.result(self.make("mostly-new", [2, 5, 6]))
        self.assertEqual(mostly_new.status, "pass", mostly_new.message)
        self.assertAlmostEqual(mostly_new.measured, 1 / 3, delta=0.1)

    def test_shots_from_several_posts_add_up(self):
        originality.record(self.make("one", [1]))
        originality.record(self.make("two", [2]))
        result = self.result(self.make("stitched", [1, 2, 7]))
        self.assertEqual(result.status, "fail", result.message)

    def test_a_new_caption_does_not_make_footage_new(self):
        originality.record(self.make("plain", [1, 2]))
        caption = Image.new("RGBA", (W, H))
        ImageDraw.Draw(caption).rectangle([40, 300, 230, 340], fill=(0, 0, 0, 255))
        ImageDraw.Draw(caption).text((70, 312), "BRAND NEW CAPTION", fill="white")
        caption.save(self.folder / "caption.png")
        result = self.result(self.make("captioned", [1, 2], overlay=self.folder / "caption.png"))
        self.assertEqual(result.status, "fail", result.message)

    def test_text_cards_on_one_background_are_not_one_picture(self):
        def card(name: str, words: list) -> Path:
            image = Image.new("RGB", (W, H), (30, 40, 90))
            draw = ImageDraw.Draw(image)
            for x, y, text in words:
                draw.text((x, y), text, fill="white", font_size=34)
            image.save(self.folder / name)
            return self.folder / name

        first = card("card1.png", [(30, 120, "CATS OR"), (30, 170, "DOGS?")])
        second = card("card2.png", [(60, 260, "WHICH CITY"), (40, 320, "WOULD YOU")])
        originality.record(video(self.folder / "card-old.mp4", [first]))
        result = self.result(video(self.folder / "card-new.mp4", [second]))
        self.assertEqual(result.status, "pass", result.message)

    def test_the_recorded_file_is_not_compared_with_itself_but_a_copy_is_a_reupload(self):
        posted = self.make("kit-video", [8, 9])
        originality.record(posted)
        self.assertEqual(self.result(posted).status, "skip")
        copy = Path(shutil.copy(posted, self.folder / "copy-of-kit-video.mp4"))
        result = self.result(copy)
        self.assertEqual(result.status, "fail", result.message)
        self.assertIn("re-upload", result.message)

    def test_black_frames_are_not_reused_footage(self):
        black = self.folder / "black.png"
        Image.new("RGB", (W, H)).save(black)
        originality.record(video(self.folder / "black-old.mp4", [black, scene(self.folder, 1)]))
        new = video(self.folder / "black-new.mp4", [black, black, scene(self.folder, 10)])
        result = self.result(new)
        self.assertEqual((result.status, result.measured), ("pass", 0.0), result.message)

    def test_a_broken_history_is_an_error(self):
        self.history.parent.mkdir(parents=True)
        self.history.write_text("[]", encoding="utf-8")
        result = self.result(self.make("any", [1]))
        self.assertEqual(result.status, "error", result.message)


if __name__ == "__main__":
    unittest.main()

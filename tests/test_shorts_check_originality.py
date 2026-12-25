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

from shorts import models, originality
from shorts.vision import text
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


def moving(path: Path, seconds: float = 4.0, fps: int = 12) -> Path:
    """Footage in which things move on their own: blocks crossing each other over a still ground."""
    rng = np.random.default_rng(5)
    frames = path.with_suffix("")
    frames.mkdir()
    ground = Image.fromarray(rng.integers(40, 200, (8, 5, 3), dtype=np.uint8)).resize((W, H), Image.BICUBIC)
    for i in range(int(seconds * fps)):
        image = ground.copy()
        draw = ImageDraw.Draw(image)
        for k in range(8):
            x = (30 * k + i * (7 + 3 * k)) % (W - 50) if k % 2 else (W - 60 - i * (5 + 2 * k) - 20 * k) % (W - 50)
            y = 40 + 52 * k + (i * (k - 3) * 3) % 40
            draw.ellipse([x, y, x + 55, y + 55], fill=((60 * k) % 255, 255 - 30 * k, (110 * k) % 255))
        image.save(frames / f"{i:03}.png")
    ffmpeg("-framerate", str(fps), "-i", str(frames / "%03d.png"), "-c:v", "libx264", "-preset", "ultrafast",
           "-pix_fmt", "yuv420p", str(path))
    return path


def plan(pictures: list, texts: list = (), tracks: list = ()) -> dict:
    return {"timeline": {"clips": [{"src": str(src), "start": 2 * i, "duration": 2} for i, src in enumerate(pictures)],
                         "texts": [{"text": value, "start": 0, "duration": 1, "role": role} for role, value in texts],
                         "tracks": [{"src": "a.wav", "role": role} for role in tracks]}}


def no_models(*_):
    raise models.ModelUnavailable("no model in this test")


STORY = ("caption", "My grandmother kept every ticket stub from forty years of trains, and last winter we "
                    "finally learned why she saved them")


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


class Narrative(Case):
    CHECK = "originality.narrative"

    def setUp(self):
        super().setUp()
        patch = mock.patch.object(models, "fetch", no_models)
        patch.start()
        self.addCleanup(patch.stop)

    def show(self) -> Path:
        path = self.folder / "show.mp4"
        return path if path.is_file() else self.make("show", [1, 2, 3])

    def test_a_silent_photo_slideshow_with_a_title_only(self):
        meta = plan(["a.jpg", "b.jpg", "c.jpg"], [("hook", "My trip 2026"), ("cta", "Follow for more of these " * 4)],
                    ["music"])
        result = self.result(self.show(), meta=meta)
        self.assertEqual((result.status, result.measured), ("warn", 2), result.message)
        result = self.result(self.show(), meta=meta, platform="shorts")
        self.assertEqual(result.status, "fail", result.message)

    def test_story_text_or_a_voice_track_is_enough(self):
        stills = ["a.jpg", "b.jpg", "c.jpg"]
        told = self.result(self.show(), meta=plan(stills, [STORY]), platform="shorts")
        self.assertEqual(told.status, "pass", told.message)
        spoken = self.result(self.show(), meta=plan(stills, tracks=["music", "voice"]), platform="shorts")
        self.assertEqual((spoken.status, spoken.message), ("pass", "a narrated slideshow"))

    def test_a_script_nobody_speaks_is_not_narration(self):
        meta = {**plan(["a.jpg", "b.jpg"], tracks=["music"]), "script": STORY[1]}
        self.assertEqual(self.result(self.show(), meta=meta).status, "warn")

    def test_a_plan_of_footage_is_not_a_slideshow(self):
        result = self.result(self.show(), meta=plan(["a.mp4", "b.mp4", "c.jpg"]), platform="shorts")
        self.assertEqual((result.status, result.message), ("pass", "not a slideshow"))

    def test_pictures_held_and_zoomed_are_found_without_a_plan(self):
        zoomed = self.folder / "zoomed.mp4"
        inputs, chains = [], []
        for i, seed in enumerate([1, 2, 3]):
            inputs += ["-i", str(scene(self.folder, seed))]
            chains.append(f"[{i}:v]scale={W * 4}:{H * 4},zoompan=z='1+0.004*on':x='iw/2-iw/zoom/2':"
                          f"y='ih/2-ih/zoom/2':d=30:s={W}x{H}:fps=12,setsar=1[v{i}]")
        ffmpeg(*inputs, "-filter_complex", ";".join(chains) + ";[v0][v1][v2]concat=n=3[out]", "-map", "[out]",
               "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(zoomed))
        with mock.patch.object(text, "find", return_value=[]):
            for path in (zoomed, self.show()):
                result = self.result(path, platform="shorts")
                self.assertEqual(result.status, "fail", f"{path.name}: {result.message}")

    def test_without_the_reading_model_it_is_skipped(self):
        result = self.result(self.show(), platform="shorts")
        self.assertEqual(result.status, "skip", result.message)

    def test_words_read_off_the_picture_count(self):
        sample = text.Sample(0.0, None, (object(),))
        line = text.Line(STORY[1], 0.9)
        with mock.patch.object(text, "find", return_value=[sample]), mock.patch.object(text, "Reader") as reader:
            reader.return_value.read.return_value = line
            result = self.result(self.show(), platform="shorts")
        self.assertEqual(result.status, "pass", result.message)

    def test_text_that_cannot_be_read_is_skipped_not_failed(self):
        sample = text.Sample(0.0, None, (object(), object()))
        with mock.patch.object(text, "find", return_value=[sample]), mock.patch.object(text, "Reader") as reader:
            reader.return_value.read.return_value = text.Line("??", 0.2)
            result = self.result(self.show(), platform="shorts")
        self.assertEqual(result.status, "skip", result.message)
        self.assertIn("could not be read", result.message)

    def test_vowel_signs_do_not_break_words(self):
        hindi = ("मेरी दादी ने चालीस साल तक रेलगाड़ी के हर टिकट को संभालकर रखा और पिछली सर्दियों में हमें "
                 "आखिर पता चला")
        meta = plan(["a.jpg", "b.jpg", "c.jpg"], [("caption", hindi)], ["music"])
        result = self.result(self.show(), meta=meta, platform="shorts")
        self.assertEqual(result.status, "pass", result.message)
        self.assertGreaterEqual(result.measured, 18)

    def test_writing_without_spaces_is_skipped(self):
        meta = plan(["a.jpg", "b.jpg"], [("caption", "คุณยายของฉันเก็บตั๋วรถไฟทุกใบไว้")], ["music"])
        result = self.result(self.show(), meta=meta, platform="shorts")
        self.assertEqual(result.status, "skip", result.message)

    def test_moving_footage_is_not_a_slideshow(self):
        result = self.result(moving(self.folder / "moving.mp4"), platform="shorts")
        self.assertEqual((result.status, result.message), ("pass", "not a slideshow"))


def mark(path: Path, at: tuple, *, words: str = "@someone.else", alpha: int = 255) -> Path:
    """A handle as another app would stamp it."""
    image = Image.new("RGBA", (W, H))
    ImageDraw.Draw(image).text(at, words, fill=(255, 255, 255, alpha), font_size=20, stroke_width=1,
                               stroke_fill=(0, 0, 0, alpha))
    image.save(path)
    return path


class Watermark(Case):
    CHECK = "originality.watermark"

    def marked(self, name: str, at: tuple, seeds: list = (1, 2, 3, 4), **options) -> Path:
        stamp = {key: options.pop(key) for key in ("words", "alpha") if key in options}
        return self.make(name, list(seeds), each=1.0, overlay=mark(self.folder / f"{name}.png", at, **stamp),
                         **options)

    def test_a_handle_that_stays_through_cuts_fails_and_is_placed(self):
        for name, at, corner in (("top", (10, 22), "top left"), ("low", (135, 410), "bottom right")):
            result = self.result(self.marked(name, at))
            self.assertEqual((result.status, result.measured), ("fail", [corner]), result.message)

    def test_a_see_through_mark_over_one_cut_and_a_reencode(self):
        result = self.result(self.marked("faint", (10, 30), seeds=[5, 6], alpha=170, crf=32))
        self.assertEqual(result.status, "fail", result.message)

    def test_a_mark_that_changes_corner_halfway(self):
        first = self.marked("hop-a", (10, 22), seeds=[1, 2, 3])
        second = self.marked("hop-b", (135, 410), seeds=[4, 5, 6])
        both = self.folder / "hop.mp4"
        ffmpeg("-i", str(first), "-i", str(second), "-filter_complex", "[0:v][1:v]concat=n=2[out]", "-map", "[out]",
               "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(both))
        result = self.result(both)
        self.assertEqual(result.measured, ["top left", "bottom right"], result.message)

    def test_clean_cuts_pass(self):
        result = self.result(self.make("clean", list(range(1, 9)), each=1.0))
        self.assertEqual((result.status, result.measured), ("pass", []), result.message)

    def noise(self, seed: int, spread: int = 127) -> Path:
        """A picture that is texture all over: brightness at random within `spread` of the middle."""
        path = self.folder / f"noise{seed}-{spread}.png"
        rng = np.random.default_rng(seed)
        values = rng.integers(128 - spread, 128 + spread, (H // 4, W // 4), dtype=np.uint8)
        Image.fromarray(values).resize((W, H), Image.BICUBIC).save(path)
        return path

    def test_busy_textures_do_not_add_up_to_a_mark(self):
        for count in (2, 3, 6):
            path = video(self.folder / f"noise{count}.mp4", [self.noise(i) for i in range(count)], each=1.0)
            result = self.result(path)
            self.assertEqual(result.status, "pass", f"{count} shots: {result.message}")

    def test_a_mark_on_textured_pictures_is_still_found(self):
        path = video(self.folder / "noise-marked.mp4", [self.noise(i, 60) for i in (1, 2, 3, 4)], each=1.0,
                     overlay=mark(self.folder / "noise-marked.png", (10, 22)))
        result = self.result(path)
        self.assertEqual((result.status, result.measured), ("fail", ["top left"]), result.message)

    def test_words_in_the_middle_and_letterbox_bars_are_not_marks(self):
        caption = self.marked("caption", (60, 200), words="POV: you made it")
        self.assertEqual(self.result(caption).status, "pass")
        boxed = video(self.folder / "boxed.mp4", [scene(self.folder, s) for s in (1, 2, 3)], each=1.0,
                      extra=f",crop={W}:200,pad={W}:{H}:0:140")
        self.assertEqual(self.result(boxed).status, "pass", self.result(boxed).message)

    def room(self, name: str, thing: int, light: int) -> Path:
        """One fixed viewpoint: framed things in two corners and a window stay, what is in the middle changes."""
        image = Image.new("RGB", (W, H), (110, 100, 90))
        draw = ImageDraw.Draw(image)
        for left, top in ((12, 14), (190, 390)):
            draw.rectangle([left, top, left + 60, top + 40], outline=(230, 230, 230), width=4)
            draw.ellipse([left + 15, top + 8, left + 45, top + 32], fill=(20, 20, 20))
        draw.rectangle([20, 120, 80, 200], outline=(235, 235, 235), width=4)
        rng = np.random.default_rng(thing)
        for _ in range(4):
            x, y = int(rng.integers(90, 170)), int(rng.integers(150, 290))
            draw.rectangle([x, y, x + 60, y + 60], fill=tuple(int(v) for v in rng.integers(0, 255, 3)))
        path = self.folder / f"{name}.png"
        image.point(lambda value: min(255, max(0, value + light))).save(path)
        return path

    def test_a_fixed_camera_under_changing_light_is_not_a_mark(self):
        rooms = [self.room(f"room{i}", i, light) for i, light in enumerate((0, 28, -10))]
        result = self.result(video(self.folder / "rooms.mp4", rooms))
        self.assertEqual(result.status, "skip", result.message)

    def test_one_shot_cannot_be_judged(self):
        for path in (self.marked("still", (10, 22), seeds=[1]), moving(self.folder / "one-take.mp4")):
            result = self.result(path)
            self.assertEqual(result.status, "skip", result.message)


if __name__ == "__main__":
    unittest.main()

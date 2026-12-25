"""The library: one record per asset however many copies there are, with its credits. Offline, generated media."""
from __future__ import annotations

import contextlib
import io
import json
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
    import numpy  # noqa: F401
    import PIL  # noqa: F401
    HAVE = shutil.which("ffmpeg") is not None
except ImportError:
    HAVE = False

from shorts.cli import main

if HAVE:
    from shorts.library import Library, locked
    from tests.shorts_media import ffmpeg, make_video


def picture(path: Path, source: str = "testsrc2", size: str = "270x480", *args: str) -> Path:
    joiner = ":" if "=" in source else "="
    ffmpeg("-f", "lavfi", "-i", f"{source}{joiner}size={size}", "-frames:v", "1", "-update", "1", *args, str(path))
    return path


def sound(path: Path, source: str = "sine=frequency=440", seconds: float = 3.0) -> Path:
    ffmpeg("-f", "lavfi", "-i", source, "-t", str(seconds), str(path))
    return path


def video(path: Path, **options) -> Path:
    return make_video(path, **{"size": "270x480", "seconds": 3.0, **options})


def words(path: Path, text: str, px: int, over: Path | None = None) -> Path:
    """A 540x960 picture of `text` about `px` high, on a flat color, on `over`, or ("-layer") on nothing."""
    from PIL import Image, ImageDraw

    small = Image.new("RGBA", (5400 // px, 9600 // px))
    draw = ImageDraw.Draw(small)
    draw.text(((small.width - draw.textlength(text)) / 2, small.height * 0.7), text, fill="white")
    layer = small.resize((540, 960), Image.Resampling.NEAREST)
    if not path.stem.endswith("-layer"):
        under = Image.open(over).convert("RGBA") if over else Image.new("RGBA", layer.size, (20, 20, 40, 255))
        layer = Image.alpha_composite(under, layer).convert("RGB")
    layer.save(path)
    return path


@unittest.skipUnless(HAVE, "needs ffmpeg, numpy and Pillow")
class LibraryTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = Path(folder.name)
        self.inbox = self.tmp / "inbox"
        self.inbox.mkdir()
        self.library = Library(self.tmp / "library")

    def statuses(self, *paths, **given):
        return [outcome.status for outcome in self.library.ingest(paths, **given)]

    def test_catalog_records_what_was_probed_and_survives_a_reload(self):
        video(self.inbox / "a.mp4")
        picture(self.inbox / "b.png", "smptebars")
        sound(self.inbox / "c.wav")
        (self.inbox / "notes.txt").write_text("not media")
        self.assertEqual(self.statuses(self.inbox), ["added"] * 3)
        self.library.save()
        a, b, c = Library(self.tmp / "library").assets
        self.assertEqual((a.kind, a.width, a.height), ("video", 270, 480))
        self.assertAlmostEqual(a.duration, 3.0, delta=0.2)
        self.assertEqual((b.kind, b.width, b.height, b.duration), ("image", 270, 480, 0.0))
        self.assertEqual((c.kind, c.width), ("audio", 0))
        self.assertEqual(Path(a.path), self.inbox / "a.mp4")
        self.assertEqual(len(a.sha256), 64)
        self.assertEqual((a.source, a.license, a.ai_generated), ("local", "", None))

    def test_the_same_bytes_count_once(self):
        first = video(self.inbox / "a.mp4")
        shutil.copy(first, self.inbox / "b.mp4")
        self.assertEqual(self.statuses(self.inbox), ["added", "duplicate"])
        self.assertEqual(self.statuses(self.inbox), ["known", "known"])
        self.assertEqual(len(self.library.assets), 1)
        self.assertEqual(len(self.library.assets[0].copies), 1)

    def test_re_encodes_and_resizes_count_once(self):
        first = video(self.inbox / "a.mp4", size="540x960")
        ffmpeg("-i", str(first), "-vf", "scale=270:480", "-r", "24", "-c:v", "libx264", "-crf", "32", "-c:a", "aac",
               "-b:a", "64k", str(self.inbox / "b.mov"))
        photo = picture(self.inbox / "c.png", "smptebars", "540x960")
        ffmpeg("-i", str(photo), "-vf", "scale=270:480", "-q:v", "8", str(self.inbox / "d.jpg"))
        song = sound(self.inbox / "e.wav", "anoisesrc=color=pink:seed=1")
        ffmpeg("-i", str(song), "-b:a", "96k", str(self.inbox / "f.m4a"))
        self.assertEqual(self.statuses(self.inbox), ["added", "near-duplicate"] * 3)
        self.assertEqual([a.kind for a in self.library.assets], ["video", "image", "audio"])

    def test_different_material_is_kept(self):
        video(self.inbox / "a.mp4")
        video(self.inbox / "b-other-picture.mp4", picture="smptebars")
        video(self.inbox / "c-other-sound.mp4", sound="sine=frequency=1500")
        video(self.inbox / "d-silent.mp4", sound=None)
        video(self.inbox / "e-longer.mp4", seconds=5.0)
        picture(self.inbox / "f-red.png", "color=c=red")
        picture(self.inbox / "g-blue.png", "color=c=blue")
        picture(self.inbox / "h-wide.png", "color=c=blue", "480x270")
        sound(self.inbox / "i.wav")
        sound(self.inbox / "j.wav", "sine=frequency=880")
        self.assertEqual(self.statuses(self.inbox), ["added"] * 10)

    def test_a_changed_part_of_a_picture_or_the_end_of_a_video_is_another_asset(self):
        picture(self.inbox / "a.png", "color=c=white")
        picture(self.inbox / "b.png", "color=c=white", "270x480", "-vf", "drawbox=x=60:y=200:w=60:h=60:c=black:t=fill")
        video(self.inbox / "c.mp4")
        ffmpeg("-i", str(self.inbox / "c.mp4"), "-vf", "drawbox=c=black:t=fill:enable='gt(t,2.5)'", "-c:v", "libx264",
               "-c:a", "copy", str(self.inbox / "d.mp4"))
        self.assertEqual(self.statuses(self.inbox), ["added"] * 4)

    def test_pictures_that_differ_only_in_their_text_are_kept_apart(self):
        photo = picture(self.tmp / "photo.png", "mandelbrot", "540x960")
        for name, text, px, over in (("a", "YES", 80, None), ("b", "NO", 80, None), ("c", "Buy now", 50, None),
                                     ("d", "Sold out", 50, None), ("e", "Summer is here", 30, photo),
                                     ("f", "Winter is near", 30, photo)):
            words(self.inbox / f"{name}.png", text, px, over)
        self.assertEqual(self.statuses(self.inbox), ["added"] * 6)
        ffmpeg("-i", str(self.inbox / "c.png"), "-vf", "scale=270:480", "-q:v", "8", str(self.tmp / "c.jpg"))
        ffmpeg("-i", str(self.inbox / "e.png"), "-vf", "scale=270:480", "-q:v", "8", str(self.tmp / "e.jpg"))
        self.assertEqual(self.statuses(self.tmp / "c.jpg", self.tmp / "e.jpg"), ["near-duplicate"] * 2)

    def test_one_clip_with_two_captions_is_two_assets(self):
        clip = video(self.tmp / "clip.mp4", size="540x960")
        for name, text in (("a", "I love this place"), ("b", "Me encanta este sitio")):
            layer = words(self.tmp / f"{name}-layer.png", text, 30)
            ffmpeg("-i", str(clip), "-i", str(layer), "-filter_complex", "overlay", "-c:v", "libx264",
                   "-pix_fmt", "yuv420p", "-c:a", "copy", str(self.inbox / f"{name}.mp4"))
        ffmpeg("-i", str(self.inbox / "a.mp4"), "-vf", "scale=270:480", "-r", "24", "-c:v", "libx264", "-crf", "32",
               "-c:a", "aac", str(self.inbox / "c.mov"))
        self.assertEqual(self.statuses(self.inbox), ["added", "added", "near-duplicate"])

    def test_different_recordings_that_are_equally_loud_are_kept_apart(self):
        def chord(third):
            return (f"aevalsrc='(sin(2*PI*220*t)+sin(2*PI*{third}*t)+sin(2*PI*329.63*t))/4*lt(mod(t,0.5),0.25)'"
                    ":s=48000")

        sources = ["sine=frequency=440", "sine=frequency=470", "anoisesrc=color=pink:seed=1",
                   "anoisesrc=color=pink:seed=2", chord(277.18), chord(261.63), "anoisesrc=color=white:seed=1"]
        for number, source in enumerate(sources):
            sound(self.inbox / f"{number}.wav", source)
        self.assertEqual(self.statuses(self.inbox), ["added"] * len(sources))
        again = [self.tmp / "4.mp3", self.tmp / "6.m4a"]            # the same recordings, re-encoded
        for path in again:
            ffmpeg("-i", str(self.inbox / f"{path.stem}.wav"), "-b:a", "64k", str(path))
        self.assertEqual(self.statuses(*again), ["near-duplicate"] * 2)

    def test_a_copy_keeps_its_own_terms(self):
        first = picture(self.inbox / "a.png", "smptebars", "540x960")
        self.statuses(first, credit="Ann", license="CC0")
        ffmpeg("-i", str(first), "-vf", "scale=270:480", str(self.inbox / "b.png"))
        self.statuses(self.inbox / "b.png", credit="Bob", license="Editorial use only")
        self.library.save()
        self.library = Library(self.tmp / "library")
        found, = self.library.query()
        self.assertEqual((found.credit, found.license), ("Ann", "CC0"))
        first.unlink()
        found, = self.library.query()
        self.assertEqual((Path(found.path).name, found.credit, found.license), ("b.png", "Bob", "Editorial use only"))
        picture(first, "testsrc2")                                  # replaced: the copy is promoted with its terms
        self.statuses(first)
        kept = self.library.assets[0]
        self.assertEqual((Path(kept.path).name, kept.credit, kept.license), ("b.png", "Bob", "Editorial use only"))

    def test_another_path_only_fills_blanks_of_a_record_waiting_for_its_file(self):
        first = picture(self.inbox / "a.png", "smptebars")
        original = first.read_bytes()
        self.statuses(first, credit="Ann", license="CC0", ai_generated=True)
        picture(first, "testsrc2")
        self.statuses(first)
        keep = self.inbox / "keep.png"
        keep.write_bytes(original)
        self.statuses(keep, credit="Bob", license="Editorial", url="https://example.com/k")
        entry = self.library.assets[0]
        self.assertEqual((Path(entry.path).name, entry.credit, entry.license, entry.url, entry.ai_generated),
                         ("keep.png", "Ann", "CC0", "https://example.com/k", True))
        found = self.library.query()[0]
        self.assertEqual((found.credit, found.license), ("Bob", "Editorial"))

    def test_a_video_trimmed_in_place_says_what_it_no_longer_carries(self):
        first = video(self.inbox / "a.mp4", seconds=6.0)
        where = str(self.tmp / "library")

        def run(*args):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(main(["ingest", str(first), "--library", where, *args]), 0, out.getvalue())
            return out.getvalue()

        run("--credit", "Ann", "--ai")
        ffmpeg("-i", str(first), "-t", "4", "-c", "copy", str(self.tmp / "cut.mp4"))
        (self.tmp / "cut.mp4").replace(first)
        out = run()
        for text in ('credit "Ann"', "AI flag", "--ai", "holds 1 assets, and 1 without a file"):
            self.assertIn(text, out)
        self.assertNotIn("Ann", run())                              # said once

    def test_one_ingest_at_a_time(self):
        picture(self.inbox / "a.png")
        where = str(self.tmp / "library")
        out = io.StringIO()
        with contextlib.redirect_stderr(out), contextlib.redirect_stdout(out):
            with locked(where):
                self.assertEqual(main(["ingest", str(self.inbox), "--library", where]), 2)
            self.assertIn("another ingest", out.getvalue())
            self.assertEqual(main(["ingest", str(self.inbox), "--library", where]), 0)
        self.assertEqual(len(Library(where).assets), 1)

    def test_linked_folders_are_searched_once(self):
        photos = self.tmp / "photos"
        photos.mkdir()
        picture(photos / "a.png")
        try:
            (self.inbox / "linked").symlink_to(photos, target_is_directory=True)
            (photos / "back").symlink_to(self.inbox, target_is_directory=True)     # a loop
        except OSError:
            self.skipTest("no symlinks here")
        outcomes = self.library.ingest([self.inbox])
        self.assertEqual([(o.status, Path(o.path).name) for o in outcomes], [("added", "a.png")])

    def test_credits_come_from_the_sidecar_then_the_stock_file_then_the_command_line(self):
        picture(self.inbox / "pexels-7.png", "smptebars")
        picture(self.inbox / "own.png")
        (self.inbox / "credits.json").write_text(json.dumps([{
            "filename": "pexels-7.png", "provider": "pexels", "author": "Ann", "page_url": "https://example.com/7",
            "license": "Pexels License", "query": "Night Drive"}]))
        (self.inbox / "own.meta.json").write_text(json.dumps({"credit": "Me", "ai_generated": True,
                                                              "tags": ["Test Card"]}))
        self.statuses(self.inbox, source="phone", license="all mine", credit="someone", tags=["Trip"],
                      ai_generated=False)
        own, stock = self.library.assets
        self.assertEqual((own.source, own.license, own.credit, own.ai_generated), ("phone", "all mine", "Me", True))
        self.assertEqual(own.tags, ["test card", "trip"])
        self.assertEqual((stock.source, stock.license, stock.credit, stock.url),
                         ("pexels", "Pexels License", "Ann", "https://example.com/7"))
        self.assertEqual(stock.tags, ["night drive", "trip"])
        self.assertIs(stock.ai_generated, False)

    def test_a_copy_fills_blanks_and_an_ai_flag_is_never_lost(self):
        first = picture(self.inbox / "a.png", "smptebars")
        self.statuses(first, credit="Ann")
        copy = self.inbox / "b.png"
        shutil.copy(first, copy)
        self.statuses(copy, credit="Bob", license="CC0", ai_generated=True)
        entry, = self.library.assets
        self.assertEqual((entry.credit, entry.license, entry.ai_generated), ("Ann", "CC0", True))
        self.statuses(first, credit="Cy", ai_generated=False)      # the same path: the newer word, but still AI
        self.assertEqual((entry.credit, entry.ai_generated), ("Cy", True))

    def test_unreadable_credits_and_broken_files_are_rejected(self):
        picture(self.inbox / "a.png")
        (self.inbox / "a.meta.json").write_text('{"ai_generated": "yes"}')
        (self.inbox / "b.mp4").write_bytes(b"not a video")
        (self.inbox / "c.heic").write_bytes(b"x")
        outcomes = self.library.ingest([self.inbox, self.tmp / "missing.mp4"])
        self.assertEqual([o.status for o in outcomes], ["rejected"] * 4)
        self.assertTrue(all(o.reason for o in outcomes))
        self.assertEqual(self.library.assets, [])

    def test_a_photo_with_a_percent_sign_is_that_file(self):
        picture(self.tmp / "plain.png").rename(self.inbox / "shot %d.png")
        self.assertEqual(self.statuses(self.inbox), ["added"])

    def test_a_replaced_file_does_not_keep_the_old_record(self):
        first = picture(self.inbox / "a.png", "smptebars")
        shutil.copy(first, self.inbox / "b.png")
        self.statuses(self.inbox, credit="Ann")
        picture(self.tmp / "new.png").replace(first)
        self.assertEqual(self.statuses(first), ["added"])
        old, new = self.library.assets
        self.assertEqual((Path(old.path).name, old.credit), ("b.png", "Ann"))
        self.assertEqual((Path(new.path).name, new.credit), ("a.png", ""))

    def test_a_file_that_broke_in_place_keeps_its_record(self):
        first = picture(self.inbox / "a.png", "smptebars")
        self.statuses(first, credit="Ann")
        first.write_bytes(b"half a copy")
        self.assertEqual(self.statuses(first), ["rejected"])
        entry, = self.library.assets
        self.assertEqual((Path(entry.path).name, entry.credit), ("a.png", "Ann"))

    def test_a_file_re_encoded_in_place_keeps_its_credits(self):
        first = picture(self.inbox / "a.jpg", "smptebars")
        self.statuses(first, credit="Ann", ai_generated=True)
        before = self.library.assets[0].sha256
        picture(first, "smptebars", "270x480", "-q:v", "12")
        self.assertEqual(self.statuses(first), ["added"])
        entry, = self.library.assets
        self.assertNotEqual(entry.sha256, before)
        self.assertEqual((entry.credit, entry.ai_generated), ("Ann", True))

    def test_a_cut_off_photo_is_rejected_and_keeps_its_record(self):
        first = picture(self.inbox / "a.jpg", "testsrc2")
        self.statuses(first, credit="Ann", ai_generated=True)
        whole = first.read_bytes()
        first.write_bytes(whole[: len(whole) // 2])
        self.assertEqual(self.statuses(first), ["rejected"])
        entry, = self.library.assets
        self.assertEqual((Path(entry.path).name, entry.credit, entry.ai_generated), ("a.jpg", "Ann", True))

    def test_credits_outlive_a_cut_off_file_that_still_decodes(self):
        first = sound(self.inbox / "a.mp3", "anoisesrc=color=pink:seed=1")
        self.statuses(first, credit="Ann", ai_generated=True)
        whole = first.read_bytes()
        first.write_bytes(whole[: len(whole) // 2])
        outcome, = self.library.ingest([first])
        self.assertEqual(outcome.status, "added")
        self.assertIn('credit "Ann", AI flag', outcome.reason)
        self.library.save()
        self.library = Library(self.tmp / "library")
        self.assertEqual([a.credit for a in self.library.query()], [""])
        first.write_bytes(whole)
        self.assertEqual(self.statuses(first), ["added"])
        entry, = self.library.assets
        self.assertEqual((Path(entry.path), entry.credit, entry.ai_generated), (first, "Ann", True))

    def test_a_photo_is_measured_upright(self):
        from PIL import Image

        stored = Image.open(picture(self.tmp / "wide.png", "testsrc2", "400x300")).convert("RGB")
        exif = Image.Exif()
        exif[274] = 6                       # orientation: turn a quarter clockwise to show
        for name in ("a.jpg", "c.webp", "d.png"):
            folder = self.tmp / name[0]
            folder.mkdir()
            stored.save(folder / name, exif=exif)
            stored.transpose(Image.Transpose.ROTATE_270).save(folder / f"baked-{name}")
            self.library = Library(self.tmp / "library")
            self.assertEqual(self.statuses(folder / name, folder / f"baked-{name}"), ["added", "near-duplicate"], name)
            entry, = self.library.assets
            self.assertEqual((entry.width, entry.height), (300, 400), name)

    def test_a_copy_that_stands_in_is_described_by_its_own_measurements(self):
        first = picture(self.inbox / "a.png", "smptebars", "540x960")
        ffmpeg("-i", str(first), "-vf", "scale=270:480", str(self.inbox / "b.png"))
        shutil.copy(self.inbox / "b.png", self.inbox / "c.png")
        self.statuses(self.inbox)
        self.library.save()
        self.library = Library(self.tmp / "library")
        first.unlink()
        found, = self.library.query()
        self.assertEqual((Path(found.path).name, found.width, found.height), ("b.png", 270, 480))
        picture(first, "testsrc2")                                  # replaced: a copy is promoted for good
        self.statuses(first)
        kept = self.library.assets[0]
        self.assertEqual((Path(kept.path).name, kept.width, kept.height), ("b.png", 270, 480))
        self.assertEqual(kept.fingerprint, kept.copies[0]["fingerprint"])

    def test_a_folder_that_cannot_be_listed_is_reported(self):
        locked = self.inbox / "locked"
        locked.mkdir()
        picture(self.inbox / "a.png")
        scandir = os.scandir

        def refuse(path="."):
            if Path(path) == locked:            # root ignores chmod, so refuse here
                raise PermissionError(13, "Permission denied", str(path))
            return scandir(path)

        with mock.patch("os.scandir", refuse):
            outcomes = self.library.ingest([self.inbox])
        self.assertEqual([(o.status, Path(o.path).name) for o in outcomes],
                         [("rejected", "locked"), ("added", "a.png")])
        self.assertIn("Permission denied", outcomes[0].reason)

    def test_query_by_kind_and_tag_gives_paths_that_exist(self):
        photo = picture(self.inbox / "a.png", "smptebars")
        self.statuses(photo, tags=["beach", "sun"])
        self.statuses(sound(self.inbox / "b.wav"), tags=["beach"])
        shutil.copy(photo, self.inbox / "copy.png")
        self.statuses(self.inbox / "copy.png")
        self.assertEqual(len(self.library.query(tags=["Beach"])), 2)
        self.assertEqual([a.kind for a in self.library.query(kind="image", tags=["beach", "sun"])], ["image"])
        self.assertEqual(self.library.query(tags=["snow"]), [])
        photo.unlink()
        self.assertEqual([Path(a.path).name for a in self.library.query(kind="image")], ["copy.png"])
        (self.inbox / "copy.png").unlink()
        self.assertEqual(self.library.query(kind="image"), [])

    def test_files_inside_the_library_are_recorded_relative_to_it(self):
        inside = self.tmp / "library" / "clips"
        inside.mkdir(parents=True)
        self.statuses(picture(inside / "a.png"))
        self.library.save()
        data = json.loads((self.tmp / "library" / "catalog.json").read_text())
        self.assertEqual(data["assets"][0]["path"], "clips/a.png")
        shutil.move(self.tmp / "library", self.tmp / "moved")
        self.assertEqual(Path(Library(self.tmp / "moved").query()[0].path), self.tmp / "moved" / "clips" / "a.png")

    def test_the_command_ingests_and_never_overwrites_a_catalog_it_cannot_read(self):
        picture(self.inbox / "a.png")
        where = str(self.tmp / "library")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = main(["ingest", str(self.inbox), "--library", where, "--source", "cam", "--tag", "x", "--ai"])
        self.assertEqual(code, 0, out.getvalue())
        self.assertIn("1 added", out.getvalue())
        entry, = Library(where).assets
        self.assertEqual((entry.source, entry.tags, entry.ai_generated), ("cam", ["x"], True))
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(["ingest", str(self.tmp / "missing"), "--library", where]), 1)
        catalog = self.tmp / "library" / "catalog.json"
        catalog.write_text("{broken")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(["ingest", str(self.inbox), "--library", where]), 2)
        self.assertEqual(catalog.read_text(), "{broken")


if __name__ == "__main__":
    unittest.main()

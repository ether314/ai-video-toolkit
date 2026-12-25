"""formats.make() puts the asset records and AI flag that the compliance checks read into the timeline's meta."""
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
    import cv2  # noqa: F401
    import numpy  # noqa: F401
    HAVE = shutil.which("ffmpeg") is not None
except ImportError:
    HAVE = False

from shorts.assets import Asset
from shorts.formats import Format, make, registry
from shorts.media import Media
from shorts.report import run_checks
from shorts.timeline import Clip, Timeline, Track

if HAVE:
    from shorts.render import render
    from tests.shorts_media import make_video


def photo(path, ai=False, **known):
    return Asset(str(path), "image", ai_generated=ai, **{"source": "stock", "license": "CC0", **known})


def song(path, ai=False):
    return Asset(str(path), "audio", source="mine", license="own work", ai_generated=ai)


class Base(unittest.TestCase):
    def make(self, assets, build):
        """make() with a format that exists only for this call."""
        registry.load()
        with mock.patch.dict(registry._items, {"_test": Format("_test", "for tests", build)}):
            return make("_test", assets)


def draw_all(given, options, **meta):
    photos = [a for a in given if a.kind == "image"]
    return Timeline(clips=[Clip(a.path, i, 1) for i, a in enumerate(photos)],
                    tracks=[Track(a.path) for a in given if a.kind == "audio"], meta=dict(meta))


class RecordsTest(Base):
    def test_every_asset_used_is_recorded_once_and_the_others_are_not(self):
        used, music = photo("a.jpg", credit="Ann", url="https://example.org/a", tags=["sea"]), song("s.wav")
        unused = photo("b.jpg", ai=True)

        def build(assets, options):
            return Timeline(clips=[Clip(used.path, 0, 1), Clip(used.path, 1, 1)], tracks=[Track(music.path)])

        meta = self.make([used, unused, music], build).meta
        self.assertEqual(meta["assets"], [used.to_dict(), music.to_dict()])
        self.assertNotIn("ai_generated", meta, "an AI asset that is not used must not label the video")

    def test_one_ai_made_asset_used_marks_the_video_but_promises_no_label(self):
        for assets in ([photo("a.jpg"), photo("b.jpg", ai=True)], [photo("a.jpg"), song("s.wav", ai=True)]):
            meta = self.make(assets, draw_all).meta
            self.assertIs(meta["ai_generated"], True)
            self.assertNotIn("ai_disclosure", meta, "only whoever posts can promise the label")

    def test_a_format_cannot_call_ai_material_not_ai(self):
        def build(assets, options):
            return draw_all(assets, options, ai_generated=False)

        self.assertIs(self.make([photo("a.jpg", ai=True)], build).meta["ai_generated"], True)
        self.assertIs(self.make([photo("a.jpg")], build).meta["ai_generated"], False)

    def test_a_disclosure_the_format_passes_on_is_left_as_it_is(self):
        for said in (True, False):
            meta = self.make([photo("a.jpg", ai=True)], lambda a, o: draw_all(a, o, ai_disclosure=said)).meta
            self.assertIs(meta["ai_disclosure"], said)

    def test_what_the_format_says_is_ai_marks_the_video_too(self):
        for said in ({"ai_generated": True}, {"ai_persona": True},
                     {"assets": [{"path": "card.png", "ai_generated": True}]},
                     {"credits": [{"file": "card.png", "ai_generated": True}]}):
            meta = self.make([photo("a.jpg")], lambda a, o: draw_all(a, o, **said)).meta
            self.assertIs(meta.get("ai_generated"), True, said)
            self.assertNotIn("ai_disclosure", meta, said)

    def test_the_formats_own_records_are_kept(self):
        card = {"path": "card.png", "source": "this format", "license": "own work", "ai_generated": False}
        asset = photo("a.jpg")
        meta = self.make([asset], lambda a, o: draw_all(a, o, assets=[card, asset.to_dict()])).meta
        self.assertEqual(meta["assets"], [card, asset.to_dict()])

    def test_a_record_is_spelled_as_the_timeline_spells_the_file(self):
        asset = photo("clips/a.jpg")
        full = os.path.abspath(asset.path)
        meta = self.make([asset], lambda a, o: Timeline(clips=[Clip(full, 0, 1)])).meta
        self.assertEqual(meta["assets"], [{**asset.to_dict(), "path": full}])

    def test_a_format_may_use_up_the_list_it_is_handed(self):
        asset = photo("a.jpg", ai=True)
        meta = self.make([asset], lambda a, o: Timeline(clips=[Clip(a.pop().path, 0, 1)])).meta
        self.assertEqual(meta["assets"], [asset.to_dict()])
        self.assertIs(meta["ai_generated"], True)


@unittest.skipUnless(HAVE, "needs ffmpeg, numpy and OpenCV")
class RenderedTest(Base):
    def test_a_made_video_passes_rights_and_ai_material_fails_until_it_is_disclosed(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            clip = make_video(folder / "clip.mp4", size="180x320", seconds=1, sound=None)
            for ai, disclosed in ((False, False), (True, False), (True, True)):
                asset = Asset(str(clip), "video", source="stock", license="CC0", ai_generated=ai)

                def build(assets, options):
                    return Timeline(clips=[Clip(assets[0].path, 0, 0.5)], width=180, height=320, fps=10)

                timeline = self.make([asset], build)
                if disclosed:
                    timeline.meta["ai_disclosure"] = True          # as whoever posts it would
                video = render(timeline, folder / "out" / f"ai-{ai}-{disclosed}.mp4")
                report = run_checks(Media(video), only=["compliance.rights", "compliance.ai_disclosure"])
                told = "pass" if disclosed or not ai else "fail"
                self.assertIn("compliance.rights", report.ids("pass"), report.to_markdown())
                self.assertIn("compliance.ai_disclosure", report.ids(told), report.to_markdown())


if __name__ == "__main__":
    unittest.main()

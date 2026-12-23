"""Tests for the edit kit's core: cut planning, frame effects, rendering and the command line.
Generated media only, no network, no keys.   python -m unittest discover -s tests -v"""
from __future__ import annotations

import contextlib
import io
import json
import math
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    import cv2
    import librosa  # noqa: F401
    import numpy as np
    import pedalboard  # noqa: F401
    import scenedetect  # noqa: F401
    HAVE = True
except ImportError:          # the editor's packages are optional (requirements-edit.txt)
    HAVE = False

if HAVE:
    import edit
    from editkit import effects, plan as planner, styles
    from editkit.render import DRAFT, Title, render


def fake_beats(bpm: float = 120.0, count: int = 96, drop: int = 32):
    period = 60 / bpm
    return SimpleNamespace(bpm=bpm, times=[0.25 + i * period for i in range(count)], drop=drop,
                           energy=[0.2] * drop + [0.9] * (count - drop), duration=count * period)


def fake_shot(path: str, seconds: float = 20.0, motion: float = 0.3):
    return SimpleNamespace(path=path, start=0.0, end=seconds, motion=[motion] * int(seconds * 2), focus=0.5,
                           is_image=False, fps=30.0, hdr=False, bt601=False)


def make_clip(path: Path, source: str, size: str, seconds: int = 6) -> Path:
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"{source}=size={size}:rate=30",
                    "-t", str(seconds), "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(path)],
                   check=True, stdin=subprocess.DEVNULL)
    return path


def make_song(path: Path, bpm: float = 120.0, seconds: int = 32, drop_at: float = 12.0) -> Path:
    """A click on every beat, with a bass note joining from `drop_at`."""
    rate = 44100
    t = np.arange(seconds * rate) / rate
    period = 60 / bpm
    since = np.mod(t, period)
    signal = 0.5 * np.exp(-since * 60) * np.sin(2 * math.pi * 1500 * since)
    signal += np.where(t >= drop_at, 0.45 * np.exp(-since * 8) * np.sin(2 * math.pi * 60 * since), 0)
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes((np.clip(signal, -1, 1) * 32767).astype("<i2").tobytes())
    return path


def probe(path: Path) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-print_format", "json", "-show_streams", str(path)],
                         capture_output=True, text=True, check=True, stdin=subprocess.DEVNULL).stdout
    return {s["codec_type"]: s for s in json.loads(out)["streams"]}


@unittest.skipUnless(HAVE, "edit kit packages are not installed")
class PlanTest(unittest.TestCase):
    def plan(self, style="phonk", shots=None, **kw):
        shots = shots or [fake_shot(f"/clips/{i}.mp4", motion=0.1 * i) for i in range(5)]
        return planner.build(beats=fake_beats(), shots=shots, style_name=style, **{"seconds": 15, "seed": 3, **kw})

    def test_speed_ramps(self):
        times, span = planner.source_times(30, 30, [1.0])
        self.assertAlmostEqual(span, 1.0, places=6)
        self.assertAlmostEqual(times[15], 0.5, places=6)
        times, span = planner.source_times(60, 30, [2.0])
        self.assertAlmostEqual(span, 4.0, places=6)
        times, _ = planner.source_times(60, 30, [2.8, 0.3, 0.3, 1.6])
        steps = np.diff(times)
        self.assertTrue((steps > 0).all())
        self.assertGreater(steps[0], 4 * steps[30])                  # rushes in, then hangs

    def test_every_style_cuts_on_the_beat_and_ends_on_a_bar(self):
        beats = fake_beats()
        for name in styles.STYLES:
            with self.subTest(name):
                plan = self.plan(name)
                origin = plan["music"]["start"]
                beat_frames = {round((t - origin) * 30) for t in beats.times}
                beat_frames |= {f + d for f in beat_frames for d in (-1, 1)}          # rounding of the start itself
                cuts = np.cumsum([s["frames"] for s in plan["segments"]]).tolist()
                self.assertEqual(cuts[-1], plan["frames"])
                self.assertTrue(set(cuts) <= beat_frames, name)
                self.assertAlmostEqual(plan["frames"] / 30 % 2.0, 0.0, delta=0.05)    # whole bars at 120 BPM
                drop = round(plan["music"]["drop"] * 30)
                self.assertIn(drop, cuts)                                             # the drop is always a cut

    def test_same_seed_same_edit_and_no_clip_twice_in_a_row(self):
        self.assertEqual(self.plan(), self.plan())
        self.assertNotEqual(self.plan()["segments"], self.plan(seed=4)["segments"])
        clips = [s["clip"] for s in self.plan()["segments"]]
        self.assertTrue(all(a != b for a, b in zip(clips, clips[1:])))

    def test_a_short_clip_is_slowed_to_fill_its_shot(self):
        plan = self.plan("cinematic", shots=[fake_shot("/clips/short.mp4", seconds=1.0)])
        for shot in plan["segments"]:
            _, used = planner.source_times(shot["frames"], 30, shot["speed"])
            self.assertLessEqual(shot["in"] + used, 1.0 + 1e-6)

    def test_titles(self):
        plan = self.plan(title="night drive", drop_title="go")
        first, second = plan["titles"]
        self.assertEqual((first["from"], first["to"]), (0, second["from"]))
        self.assertAlmostEqual(second["from"] / 30, plan["music"]["drop"], places=2)

    def test_burnt_out_moments_are_avoided(self):
        shot = fake_shot("/clips/glare.mp4", seconds=30)
        shot.blown = [0.6] * 30 + [0.0] * 30                        # the first 15 s are headlights in the lens
        plan = self.plan("cinematic", shots=[shot])
        self.assertTrue(all(s["in"] >= 14.0 for s in plan["segments"]), [s["in"] for s in plan["segments"]])

    def test_reroll_changes_only_the_chosen_shot(self):
        shots = [fake_shot(f"/clips/{i}.mp4") for i in range(5)]
        plan = self.plan(shots=shots)
        before = json.loads(json.dumps(plan))
        planner.reroll(plan, shots, [2], seed=1)
        self.assertNotEqual(plan["segments"][1]["clip"], before["segments"][1]["clip"])
        self.assertEqual(plan["segments"][1]["frames"], before["segments"][1]["frames"])
        self.assertEqual([s for i, s in enumerate(plan["segments"]) if i != 1],
                         [s for i, s in enumerate(before["segments"]) if i != 1])
        with self.assertRaises(ValueError):
            planner.reroll(plan, shots, [999], seed=1)


@unittest.skipUnless(HAVE, "edit kit packages are not installed")
class EffectsTest(unittest.TestCase):
    def test_basics(self):
        frame = np.random.default_rng(0).integers(0, 200, (192, 108, 3), np.uint8)
        self.assertTrue((effects.flash(frame, 1.0) == 255).all())
        self.assertIs(effects.rgb_split(frame, 0), frame)
        boxed = effects.letterbox(frame.copy(), 0.1)
        self.assertEqual(int(boxed[:19].max()), 0)
        self.assertEqual(effects.transform(frame, 54, 96, 1.0).shape, (96, 54, 3))

    def test_long_titles_stay_inside_the_safe_width(self):
        art = effects.title_art("an extremely long hook that must still fit on a phone screen", 1080)
        solid = np.nonzero((art[:, :, 3] > 200).any(axis=0))[0]
        self.assertLessEqual(solid[-1] - solid[0], 1080 * 0.80)


@unittest.skipUnless(HAVE, "edit kit packages are not installed")
class BehindTitleTest(unittest.TestCase):
    """Where a title goes when a subject is to cover part of it (the subject mask is made up here)."""

    def setUp(self):
        spec = {"text": "NIGHT DRIVE", "from": 0, "to": 30, "look": "flat"}
        self.title = Title(spec, DRAFT, 30, Path("."), None, print)
        self.mask = np.zeros((DRAFT.height, DRAFT.width), np.uint8)

    def test_stays_put_with_nothing_in_the_way(self):
        self.assertEqual(self.title.room_behind(self.mask), 0.0)

    def test_moves_so_that_no_line_is_swallowed(self):
        self.mask[int(DRAFT.height * 0.30):] = 255          # covers the whole lower line where it starts
        self.assertGreater(self.title.covered(self.mask, 0.0), 0.3)
        lift = self.title.room_behind(self.mask)
        self.assertGreater(lift, 0)
        self.assertLessEqual(self.title.covered(self.mask, lift), 0.3)

    def test_sits_on_top_of_a_subject_that_fills_the_frame(self):
        self.mask[:] = 255
        self.assertIsNone(self.title.room_behind(self.mask))


class RenderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.footage = cls.dir / "footage"
        cls.footage.mkdir()
        make_clip(cls.footage / "tall.mp4", "testsrc2", "360x640")
        make_clip(cls.footage / "wide.mp4", "mandelbrot", "640x360")
        cls.song = make_song(cls.dir / "song.wav")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_make_then_reroll_from_the_command_line(self):
        edits, edit.EDITS = edit.EDITS, self.dir / "edits"
        self.addCleanup(setattr, edit, "EDITS", edits)
        said = io.StringIO()
        with contextlib.redirect_stdout(said), contextlib.redirect_stderr(said):
            code = edit.main(["make", "--music", str(self.song), "--footage", str(self.footage), "--style", "phonk",
                              "--seconds", "6", "--title", "hello", "--seed", "1", "--draft", "--name", "t"])
        self.assertEqual(code, 0, said.getvalue())
        folder = self.dir / "edits" / "t"
        plan = json.loads((folder / "plan.json").read_text(encoding="utf-8"))
        streams = probe(folder / "draft.mp4")
        self.assertEqual((streams["video"]["width"], streams["video"]["height"]), (540, 960))
        self.assertEqual(int(streams["video"]["nb_read_frames"]), plan["frames"])
        self.assertAlmostEqual(float(streams["audio"]["duration"]), plan["frames"] / 30, delta=0.1)
        self.assertTrue((folder / "sheet.jpg").is_file() and (folder / "cover.jpg").is_file())

        said = io.StringIO()
        with contextlib.redirect_stdout(said), contextlib.redirect_stderr(said):
            code = edit.main(["reroll", str(folder / "plan.json"), "2", "--draft"])
        self.assertEqual(code, 0, said.getvalue())
        self.assertIn(f"Rendering 1 of {len(plan['segments'])} shots", said.getvalue())   # the rest came from the cache

    def test_silent_render_has_no_sound_and_missing_footage_is_named(self):
        plan = planner.build(beats=fake_beats(), shots=[fake_shot(str(self.footage / "tall.mp4"), seconds=6)],
                             style_name="clean", seconds=4)
        plan["music"]["path"] = str(self.song)
        out = render(plan, self.dir / "silent", draft=True, silent=True, say=lambda *_: None)
        self.assertNotIn("audio", probe(out))
        plan["segments"][0]["clip"] = str(self.dir / "gone.mp4")
        with self.assertRaisesRegex(FileNotFoundError, "gone.mp4"):
            render(plan, self.dir / "silent", draft=True, say=lambda *_: None)


if __name__ == "__main__":
    unittest.main()

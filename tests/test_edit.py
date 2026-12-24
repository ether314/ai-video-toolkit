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
    from editkit import effects, footage, plan as planner, styles
    from editkit.render import DRAFT, Title, _decoder, render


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
        plan = self.plan("cinematic", shots=[fake_shot("/clips/short.mp4", seconds=1.0)], repeat=True)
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
        plan = self.plan("cinematic", shots=[shot], repeat=True)
        self.assertTrue(all(s["in"] >= 14.0 for s in plan["segments"]), [s["in"] for s in plan["segments"]])

    def test_the_opening_shot_is_the_one_with_something_to_look_at(self):
        shots = [fake_shot(f"/clips/{name}.mp4") for name in ("plain", "busy", "flat")]
        for shot, detail in zip(shots, (0.05, 0.4, 0.12)):
            shot.detail = [detail] * 40
        for seed in range(8):
            self.assertEqual(self.plan(shots=shots, seed=seed)["segments"][0]["clip"], "/clips/busy.mp4")
        forced = self.plan(shots=shots, hook="/clips/flat.mp4")
        self.assertEqual(forced["segments"][0]["clip"], "/clips/flat.mp4")
        with self.assertRaisesRegex(ValueError, "opening clip"):
            self.plan(shots=shots, hook="/clips/nothing.mp4")

    def test_black_moments_are_avoided(self):
        shot = fake_shot("/clips/dark.mp4", seconds=30)
        shot.detail = [0.0] * 30 + [0.3] * 30
        plan = self.plan("cinematic", shots=[shot], repeat=True)
        self.assertTrue(all(s["in"] >= 14.0 for s in plan["segments"]), [s["in"] for s in plan["segments"]])

    def test_rejected_and_already_used_moments(self):
        shots = [fake_shot("/clips/a.mp4"), fake_shot("/clips/b.mp4"), fake_shot("/clips/c.mp4")]
        plan = self.plan(shots=shots, avoid={"/clips/a.mp4": [(0.0, 20.0)]}, repeat=True)
        self.assertNotIn("/clips/a.mp4", {s["clip"] for s in plan["segments"]})
        only = [fake_shot("/clips/long.mp4", seconds=60)]
        plan = self.plan("cinematic", shots=only, seen={"/clips/long.mp4": [(0.0, 30.0)]}, repeat=True)
        self.assertGreaterEqual(plan["segments"][0]["in"], 29.0)

    def assert_loops(self, plan):
        first, last = plan["segments"][0], plan["segments"][-1]
        _, used = planner.source_times(last["frames"], 30, last["speed"])
        self.assertTrue(plan["loop"])
        self.assertEqual(last["clip"], first["clip"])
        self.assertAlmostEqual(last["in"] + used, first["in"], delta=0.002)          # it arrives where it began
        self.assertEqual(last["speed"], [first["speed"][0]])
        self.assertEqual(last["zoom"][1], first["zoom"][0])

    def test_a_looping_edit_ends_where_it_starts_even_after_a_reroll(self):
        shots = [fake_shot(f"/clips/{i}.mp4") for i in range(5)]
        for name in styles.STYLES:
            with self.subTest(name):
                self.assert_loops(self.plan(name, shots=shots, loop=True, repeat=True))
        plan = self.plan(shots=shots, loop=True, repeat=True)
        opening = plan["segments"][0]["clip"]
        planner.reroll(plan, shots, [len(plan["segments"])], seed=2)                 # the end belongs to the start
        self.assertNotEqual(plan["segments"][0]["clip"], opening)
        self.assert_loops(plan)
        self.assertFalse(self.plan(shots=[fake_shot("/clips/tiny.mp4", seconds=0.6)], loop=True, repeat=True)["loop"])

    def test_a_loop_does_not_double_a_file_or_keep_a_rejected_lead_in(self):
        shots = [fake_shot(f"{name}.mp4") for name in "abc"]
        for seed in range(30):
            plan = self.plan(shots=shots, seed=seed, loop=True, repeat=True)
            self.assert_loops(plan)
            self.assertNotEqual(plan["segments"][-2]["clip"], plan["segments"][-1]["clip"], seed)

        span = lambda s: planner.source_times(s["frames"], 30, s["speed"])[1]
        other = fake_shot("other.mp4")
        roomy = self.plan(shots=[fake_shot("tight.mp4"), other], hook="tight.mp4", loop=True, repeat=True)["segments"]
        # an opening clip with room for one lead-in and no more
        tight = fake_shot("tight.mp4", seconds=0.14 + span(roomy[0]) + span(roomy[-1]))
        plan = self.plan(shots=[tight, other], hook="tight.mp4", loop=True, repeat=True)
        old = dict(plan["segments"][-1])
        planner.reroll(plan, [tight], [len(plan["segments"])], seed=5,
                       avoid={old["clip"]: [(old["in"], old["in"] + span(old))]})
        self.assertFalse(plan["loop"])
        new = plan["segments"][-1]
        self.assertNotEqual((new["clip"], new["in"]), (old["clip"], old["in"]))

    def test_no_video_is_used_twice_in_an_edit(self):
        for count in (2, 3, 7, 40):
            for style in styles.STYLES:
                shots = [fake_shot(f"/clips/{i}.mp4", motion=0.02 * i) for i in range(count)]
                plan = self.plan(style, shots=shots, seconds=30)
                used = [s["clip"] for s in plan["segments"]]
                self.assertEqual(len(used), len(set(used)), (style, count))
                self.assertEqual(planner.repeats(plan), [])
                self.assertEqual(sum(s["frames"] for s in plan["segments"]), plan["frames"], (style, count))
                if plan["music"]["drop"] is not None and count > 2:      # the drop is still a cut
                    starts = np.cumsum([0] + [s["frames"] for s in plan["segments"]])
                    self.assertIn(round(plan["music"]["drop"] * 30), starts.tolist(), (style, count))
        plenty = len(self.plan(shots=[fake_shot(f"/c/{i}.mp4") for i in range(80)], seconds=30)["segments"])
        few = self.plan(shots=[fake_shot(f"/c/{i}.mp4") for i in range(12)], seconds=30)["segments"]
        self.assertGreater(plenty, 12)
        self.assertEqual(len(few), 12)                                        # every one of them, once each

    def test_two_stretches_of_one_file_still_count_as_that_file(self):
        shots = [fake_shot("a.mp4"), fake_shot("a.mp4"), fake_shot("b.mp4"), fake_shot("c.mp4")]
        used = [s["clip"] for s in self.plan(shots=shots, seconds=30)["segments"]]
        self.assertEqual(sorted(used), ["a.mp4", "b.mp4", "c.mp4"])

    def test_reroll_never_brings_in_a_video_already_shown(self):
        shots = [fake_shot(f"/c/{i}.mp4") for i in range(12)]
        plan = self.plan(shots=shots, seconds=30)
        spare = fake_shot("/c/spare.mp4")
        planner.reroll(plan, [*shots, spare], [2, 5, 7], seed=1)
        self.assertEqual(planner.repeats(plan), [])
        before = plan["segments"][3]["clip"]                  # nothing spare: the same video, not another shot's
        planner.reroll(plan, [s for s in [*shots, spare] if s.path in {x["clip"] for x in plan["segments"]}], [4], seed=2)
        self.assertEqual(plan["segments"][3]["clip"], before)

    def test_a_seamless_loop_needs_repeats_and_one_video_is_not_enough(self):
        with self.assertRaisesRegex(ValueError, "--repeats"):
            self.plan(loop=True)
        with self.assertRaisesRegex(ValueError, "at least 2 different videos"):
            self.plan(shots=[fake_shot("only.mp4")])

    def test_reroll_changes_only_the_chosen_shot(self):
        shots = [fake_shot(f"/clips/{i}.mp4", motion=0.01 * i) for i in range(40)]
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
    def test_snow_falls_and_the_warm_grade_leans_red(self):
        dark = np.full((320, 180, 3), 40, np.uint8)
        snowy = effects.Look({"snow": 1.0}, 180, 320)
        first, later = snowy.apply(dark.copy(), 0), snowy.apply(dark.copy(), 10)
        self.assertGreater((first > 80).any(axis=2).sum(), 10)                # flakes on the picture
        self.assertTrue((first >= 40).all())                                  # they only ever add light
        self.assertFalse(np.array_equal(first, later))                        # and they move
        self.assertFalse(np.array_equal(first, snowy.apply(dark.copy(), 0, phase=999)))
        np.testing.assert_array_equal(first, snowy.apply(dark.copy(), 0))     # the same every time
        np.testing.assert_array_equal(effects.Look({}, 180, 320).apply(dark.copy(), 0), dark)
        blue, _, red = effects.Look({"grade": "warm"}, 180, 320).apply(np.full((320, 180, 3), 128, np.uint8), 0)[0, 0]
        self.assertGreater(int(red), int(blue) + 15)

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
class UnusualInputTest(unittest.TestCase):
    """Inputs that once crashed the editor or quietly spoiled the edit."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)

    def build(self, shots, beats=None, style="phonk", **kw):
        return planner.build(beats=beats or fake_beats(), shots=shots, style_name=style,
                             **{"seed": 3, "repeat": True, **kw})

    def test_a_short_song_is_not_overrun(self):
        beats = fake_beats(count=20, drop=8)                                   # 10 s at 120 BPM
        plan = self.build([fake_shot("a.mp4"), fake_shot("b.mp4")], beats, seconds=15)
        self.assertLessEqual(plan["music"]["start"] + plan["frames"] / 30, beats.duration + 0.15)
        self.assertAlmostEqual(plan["frames"] / 30 % 2.0, 0.0, delta=0.05)     # still whole bars
        with self.assertRaisesRegex(ValueError, "--start"):
            self.build([fake_shot("a.mp4")], beats, start=500)

    def test_a_start_at_the_drop_does_not_stack_two_titles(self):
        beats = fake_beats()
        plan = self.build([fake_shot("a.mp4")], beats, start=beats.times[beats.drop], title="hook", drop_title="drop")
        self.assertEqual([t["text"] for t in plan["titles"]], ["drop"])

    def test_one_long_take_gives_different_moments(self):
        plan = self.build([fake_shot("drive.mp4", seconds=720)])
        self.assertGreater(len({s["in"] for s in plan["segments"]}), len(plan["segments"]) // 2)

    def test_reroll_forgets_an_old_slow_down_and_avoids_both_neighbors(self):
        plan = self.build([fake_shot("tiny.mp4", seconds=0.5)], style="clean", seconds=8)
        self.assertLess(plan["segments"][0]["speed"][0], 0.5)
        planner.reroll(plan, [fake_shot("long.mp4")], [1], seed=1)
        self.assertEqual(plan["segments"][0]["speed"], list(styles.get("clean").intro_speed))
        self.assertNotIn("base_speed", plan["segments"][0])
        shots = [fake_shot(name) for name in ("a.mp4", "b.mp4", "c.mp4")]
        plan = self.build(shots)
        for seed in range(20):
            planner.reroll(plan, shots, [2], seed=seed)
            clips = [s["clip"] for s in plan["segments"][:3]]
            self.assertTrue(clips[0] != clips[1] != clips[2], clips)

    def test_emoji_are_left_out_of_flat_titles(self):
        np.testing.assert_array_equal(effects.title_art("night drive \U0001F525\u2728", 540),
                                      effects.title_art("night drive", 540))

    def test_odd_files(self):
        def ffmpeg(*args):
            subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True, stdin=subprocess.DEVNULL)

        still = self.dir / "still.png"
        ffmpeg("-f", "lavfi", "-i", "testsrc2=size=360x640", "-frames:v", "1", str(still))
        still.rename(self.dir / "photo %d.png")
        ffmpeg("-f", "lavfi", "-i", "testsrc2=size=360x640:rate=30", "-frames:v", "2", "-pix_fmt", "yuv420p",
               str(self.dir / "blip.mp4"))
        held = self.dir / "screen.mp4"                  # half a second of movement, one long held frame, then more
        ffmpeg("-f", "lavfi", "-i", "testsrc2=size=360x640:rate=30:duration=10", "-vf",
               "select='lt(n,15)+gte(n,240)'", "-fps_mode", "vfr", "-pix_fmt", "yuv420p", str(held))
        found = {Path(s.path).name for s in footage.scan(self.dir, say=lambda *_: None)}
        self.assertEqual(found, {"photo %d.png", "screen.mp4"})

        for shot in ({"clip": str(held), "in": 3.0, "focus": 0.5},
                     {"clip": str(self.dir / "photo %d.png"), "in": 0.0, "focus": 0.5, "image": True}):
            stream = _decoder(shot, 1.0, 30.0, 108, 192)
            self.addCleanup(stream.close)
            self.assertEqual(stream.get(20).shape, (192, 108, 3), shot["clip"])


@unittest.skipUnless(HAVE, "edit kit packages are not installed")
class ComposedSongTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)
        for name in ("MUSIC", "EDITS"):
            self.addCleanup(setattr, edit, name, getattr(edit, name))
            setattr(edit, name, self.dir / name.lower())

    def run_edit(self, *args):
        said = io.StringIO()
        with contextlib.redirect_stdout(said), contextlib.redirect_stderr(said):
            code = edit.main(list(args))
        return code, said.getvalue()

    def test_its_beats_are_known_exactly_and_follow_speed_effects(self):
        song = edit.write_song("phonk", seed=5, seconds=16)
        grid = edit.known_beats(song, [])
        self.assertEqual(grid.bpm, 140.0)
        fast = edit.known_beats(song, ["sped-up"])
        self.assertAlmostEqual(fast.bpm, 175.0)
        self.assertAlmostEqual(fast.times[fast.drop], grid.times[grid.drop] / 1.25)
        named = edit.write_song("phonk", self.dir / "mine.mp3", seed=5, seconds=8)
        self.assertEqual(named.name, "mine.wav")
        make_song(song)                                        # another recording under the same name
        self.assertIsNone(edit.known_beats(song, []))

    def test_make_composes_a_song_when_given_a_kind(self):
        make_clip(self.dir / "clip.mp4", "testsrc2", "360x640")
        code, said = self.run_edit("make", "--music", "phonk", "--footage", str(self.dir / "clip.mp4"), "--seconds", "4",
                                   "--seed", "2", "--draft", "--name", "c", "--repeats")
        self.assertEqual(code, 0, said)
        music = json.loads((self.dir / "edits" / "c" / "plan.json").read_text(encoding="utf-8"))["music"]
        self.assertEqual((Path(music["path"]).name, music["bpm"]), ("phonk-2.wav", 140.0))
        self.assertEqual((music["muffle"], music["sfx"]), (False, False))
        self.assertIn("audio", probe(self.dir / "edits" / "c" / "draft.mp4"))
        code, said = self.run_edit("make", "--music", "polka", "--footage", str(self.dir / "clip.mp4"))
        self.assertEqual(code, 1)
        self.assertIn("phonk", said)                           # told what there is to choose from


@unittest.skipUnless(HAVE, "edit kit packages are not installed")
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
                              "--seconds", "6", "--title", "hello", "--theme", "none", "--seed", "1", "--draft", "--name", "t",
                              "--drop", "8", "--hook", str(self.footage / "wide.mp4"), "--loop", "--repeats"])
        self.assertEqual(code, 0, said.getvalue())
        folder = self.dir / "edits" / "t"
        plan = json.loads((folder / "plan.json").read_text(encoding="utf-8"))
        streams = probe(folder / "draft.mp4")
        self.assertEqual((streams["video"]["width"], streams["video"]["height"]), (540, 960))
        self.assertEqual(int(streams["video"]["nb_read_frames"]), plan["frames"])
        self.assertAlmostEqual(plan["music"]["start"] + plan["music"]["drop"], 8.0, delta=0.3)     # --drop
        self.assertEqual(Path(plan["segments"][0]["clip"]).name, "wide.mp4")                       # --hook
        self.assertAlmostEqual(float(streams["audio"]["duration"]), plan["frames"] / 30, delta=0.1)
        self.assertTrue((folder / "sheet.jpg").is_file() and (folder / "cover.jpg").is_file())

        said = io.StringIO()
        with contextlib.redirect_stdout(said), contextlib.redirect_stderr(said):
            code = edit.main(["reroll", str(folder / "plan.json"), "2", "--draft"])
        self.assertEqual(code, 0, said.getvalue())
        self.assertIn(f"Rendering 1 of {len(plan['segments'])} shots", said.getvalue())   # the rest came from the cache

        shown = edit.moments(json.loads((folder / "plan.json").read_text(encoding="utf-8")), [2])[0]
        with contextlib.redirect_stdout(said), contextlib.redirect_stderr(said):
            code = edit.main(["reroll", str(folder / "plan.json"), "2", "--never", "--draft"])
        self.assertEqual(code, 0, said.getvalue())
        self.assertEqual(edit.rejected(), [shown])
        self.assertIn(shown, edit.used_before() + edit.rejected())
        after = edit.moments(json.loads((folder / "plan.json").read_text(encoding="utf-8")), [2])[0]
        overlap = min(shown[2], after[2]) - max(shown[1], after[1]) if shown[0] == after[0] else 0
        self.assertLessEqual(overlap, 0.01, (shown, after))

    def test_silent_render_has_no_sound_and_missing_footage_is_named(self):
        plan = planner.build(beats=fake_beats(), shots=[fake_shot(str(self.footage / "tall.mp4"), seconds=6)], repeat=True,
                             style_name="clean", seconds=4)
        plan["music"]["path"] = str(self.song)
        out = render(plan, self.dir / "silent", draft=True, silent=True, say=lambda *_: None)
        self.assertNotIn("audio", probe(out))
        plan["segments"][0]["clip"] = str(self.dir / "gone.mp4")
        with self.assertRaisesRegex(FileNotFoundError, "gone.mp4"):
            render(plan, self.dir / "silent", draft=True, say=lambda *_: None)


if __name__ == "__main__":
    unittest.main()

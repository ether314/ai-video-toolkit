"""The renderer: a Timeline in, a finished MP4 out. All media is generated here."""
from __future__ import annotations

import importlib.util
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

NEEDED = ("numpy", "cv2", "PIL")
MISSING = [name for name in NEEDED if importlib.util.find_spec(name) is None]
READY = not MISSING and shutil.which("ffmpeg") and shutil.which("ffprobe")

if READY:
    import cv2
    import numpy as np

    from shorts.media import Media
    from shorts.render import render, sound
    from shorts.timeline import Clip, Text, Timeline, Track
    from shorts_media import ffmpeg

RED, GREEN, BLUE, WHITE, BLACK = (0, 0, 255), (0, 255, 0), (255, 0, 0), (255, 255, 255), (0, 0, 0)   # BGR


@unittest.skipUnless(READY, "needs ffmpeg, numpy, opencv and Pillow")
class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def image(self, name: str, picture) -> str:
        path = self.dir / name
        cv2.imencode(".png", picture)[1].tofile(path)
        return str(path)

    def flat(self, name: str, color, width: int = 180, height: int = 320) -> str:
        return self.image(name, np.full((height, width, 3), color, np.uint8))

    def halves(self, name: str, left, right, width: int = 640, height: int = 320) -> str:
        picture = np.full((height, width, 3), left, np.uint8)
        picture[:, width // 2:] = right
        return self.image(name, picture)

    def tone(self, name: str, frequency: int, seconds: float, volume: float = 0.5, silent_until: float = 0.0,
             silent_from: float | None = None) -> str:
        path = self.dir / name
        gate = f"between(t,{silent_until},{silent_from if silent_from is not None else seconds})"
        ffmpeg("-f", "lavfi", "-i", f"sine=frequency={frequency}:sample_rate=48000:duration={seconds}",
               "-af", f"volume='{volume}*{gate}':eval=frame", str(path))
        return str(path)

    def draw(self, name: str, clips, *, texts=(), tracks=(), size=(180, 320), fps=10, meta=None, draft=False):
        timeline = Timeline(clips=list(clips), texts=list(texts), tracks=list(tracks), width=size[0],
                            height=size[1], fps=fps, meta=meta or {})
        out = render(timeline, self.dir / name, draft=draft)
        return Media(out)

    def frames(self, media):
        return media.frames(fps=0, width=media.video.width)[1]

    def assertColor(self, pixel, color, within: int = 60):
        self.assertTrue(np.all(np.abs(pixel.astype(int) - np.array(color)) <= within), f"{pixel} is not {color}")


class Delivery(Base):
    def test_the_file_is_what_the_platforms_take(self):
        meta = {"format": "photo_slideshow", "title": "A title", "ai_generated": False}
        media = self.draw("final.mp4", [Clip(self.flat("a.png", RED), 0, 1.0)], size=(1080, 1920), fps=30, meta=meta,
                          tracks=[Track(self.tone("t.wav", 440, 2), gain_db=-20)])
        video, audio = media.video, media.audio
        self.assertEqual((video.width, video.height, video.codec, video.profile, video.pix_fmt),
                         (1080, 1920, "h264", "High", "yuv420p"))
        self.assertEqual(video.fps, 30)
        stream = next(s for s in media.probe["streams"] if s["codec_type"] == "video")
        self.assertEqual([stream.get(k) for k in ("color_space", "color_primaries", "color_transfer")], ["bt709"] * 3)
        self.assertEqual((audio.codec, audio.sample_rate, audio.channels), ("aac", 48000, 2))
        self.assertAlmostEqual(media.duration, 1.0, delta=0.1)
        self.assertEqual(len(self.frames(media)), 30)
        data = media.path.read_bytes()
        self.assertLess(data.index(b"moov"), data.index(b"mdat"), "the index is not at the front")
        sidecar = json.loads(media.path.with_suffix(".meta.json").read_text(encoding="utf-8"))
        self.assertEqual({k: sidecar[k] for k in meta}, meta)
        self.assertEqual(sidecar["timeline"]["clips"][0]["duration"], 1.0)
        self.assertNotIn("draft", sidecar)
        self.assertEqual(sorted(p.name for p in self.dir.glob("*render*")), [], "work files were left behind")

    def test_a_draft_is_half_size_and_says_so(self):
        media = self.draw("draft.mp4", [Clip(self.flat("d.png", RED), 0, 0.5)], size=(360, 640), draft=True)
        self.assertEqual((media.video.width, media.video.height), (180, 320))
        self.assertTrue(media.meta["draft"])
        self.assertIsNotNone(media.audio, "a timeline without tracks still gets a silent track")

    def test_a_plan_that_cannot_be_drawn_is_refused_and_the_old_file_is_kept(self):
        out = self.dir / "kept.mp4"
        out.write_bytes(b"earlier")
        good = self.flat("g.png", RED)
        broken = self.dir / "broken.mp4"
        broken.write_bytes(b"not a video")
        for timeline in (Timeline(clips=[]),
                         Timeline(clips=[Clip(good, 0, 1, region=(0.5, 0, 0.8, 1))]),
                         Timeline(clips=[Clip(str(broken), 0, 1)], width=180, height=320),
                         Timeline(clips=[Clip(good, 0, 1)], tracks=[Track(good)], width=180, height=320)):
            with self.assertRaises((ValueError, RuntimeError)):
                render(timeline, out)
            self.assertEqual(out.read_bytes(), b"earlier")
        with self.assertRaises(ValueError):
            render(Timeline(clips=[Clip(good, 0, 1)]), good)
        self.assertEqual(list(self.dir.glob(".render-*")), [])

    def test_meta_that_cannot_be_saved_leaves_both_old_files(self):
        good = self.flat("m.png", RED)
        out, sidecar = self.dir / "both.mp4", self.dir / "both.meta.json"
        out.write_bytes(b"earlier")
        sidecar.write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "meta cannot be written"):
            render(Timeline(clips=[Clip(good, 0, 0.2)], width=180, height=320, fps=10, meta={"x": {(1, 2): 3}}), out)
        self.assertEqual((out.read_bytes(), sidecar.read_text(encoding="utf-8")), (b"earlier", "{}"))

    def test_an_unknown_platform_is_a_value_error_and_none_is_the_default(self):
        clip = Clip(self.flat("m.png", RED), 0, 0.2)
        with self.assertRaisesRegex(ValueError, "unknown platform"):
            self.draw("platform.mp4", [clip], meta={"platform": "nowhere"})
        self.draw("platform.mp4", [clip], meta={"platform": None})


class StillsAndClips(Base):
    def test_cover_keeps_the_focus_contain_letterboxes_and_blur_fills_the_bars(self):
        wide = self.halves("wide.png", RED, GREEN)
        media = self.draw("fit.mp4", [Clip(wide, 0, 0.3, focus=(0.0, 0.5)), Clip(wide, 0.3, 0.3, focus=(1.0, 0.5)),
                                      Clip(wide, 0.6, 0.3, fit="contain"), Clip(wide, 0.9, 0.3, fit="blur")])
        frames = self.frames(media)
        self.assertEqual(len(frames), 12)
        self.assertColor(frames[1][160, 90], RED)
        self.assertColor(frames[4][160, 90], GREEN)
        self.assertColor(frames[7][160, 40], RED)
        self.assertColor(frames[7][160, 140], GREEN)
        self.assertColor(frames[7][20, 90], BLACK)
        self.assertColor(frames[10][160, 40], RED)
        bar = frames[10][20, 20].astype(int)
        self.assertGreater(bar[2], 80, "the bar should show a blurred copy")
        self.assertLess(bar[2], 210, "the blurred copy should be dimmed")

    def test_a_clip_starts_at_source_in_plays_at_speed_and_holds_its_last_picture(self):
        path = self.dir / "colors.mp4"
        parts = [f"color=c={c}:size=180x320:rate=20:duration=1" for c in ("red", "lime", "blue")]
        ffmpeg("-f", "lavfi", "-i", parts[0], "-f", "lavfi", "-i", parts[1], "-f", "lavfi", "-i", parts[2],
               "-filter_complex", "[0][1][2]concat=n=3", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path))
        media = self.draw("speed.mp4", [Clip(str(path), 0, 1.0, source_in=1.0),
                                        Clip(str(path), 1.0, 1.0, speed=2.0),
                                        Clip(str(path), 2.0, 1.0, source_in=2.5)])
        frames = self.frames(media)
        self.assertColor(frames[2][160, 90], GREEN)
        self.assertColor(frames[13][160, 90], RED)         # 0.6 s into the source
        self.assertColor(frames[17][160, 90], GREEN)       # 1.4 s into the source
        self.assertColor(frames[29][160, 90], BLUE)        # past the end: held
        self.assertNotIn("render_warnings", media.meta, "a clean end of the source is not a fault")

    def moving(self, name: str) -> Path:
        path = self.dir / name
        ffmpeg("-f", "lavfi", "-i", "testsrc2=size=180x320:rate=20:duration=6", "-c:v", "libx264",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path))
        return path

    def test_a_truncated_source_is_an_error_not_a_frozen_picture(self):
        path = self.moving("cut.mp4")
        data = path.read_bytes()
        path.write_bytes(data[:len(data) * 2 // 5])
        with self.assertRaisesRegex(RuntimeError, "cut.mp4 is damaged"):
            self.draw("cut-out.mp4", [Clip(str(path), 0, 6.0)])
        self.assertFalse((self.dir / "cut-out.mp4").exists())

    def test_a_source_damaged_in_the_middle_is_reported(self):
        path = self.moving("hole.mp4")
        data = bytearray(path.read_bytes())
        start = len(data) // 2
        data[start:start + len(data) // 50] = bytes(len(data) // 50)
        path.write_bytes(bytes(data))
        media = self.draw("hole-out.mp4", [Clip(str(path), 0, 6.0)])
        self.assertTrue(any("hole.mp4" in warning for warning in media.meta["render_warnings"]))

    def test_source_in_is_exact_in_camera_mpeg_ts(self):
        path = self.dir / "camera.mts"                    # red, then green from 2.5 s; one keyframe in all of it
        ffmpeg("-f", "lavfi", "-i", "color=c=red:size=180x320:rate=20:duration=2.5",
               "-f", "lavfi", "-i", "color=c=lime:size=180x320:rate=20:duration=2.5",
               "-filter_complex", "[0][1]concat=n=2", "-c:v", "libx264", "-pix_fmt", "yuv420p",
               "-g", "200", "-keyint_min", "200", "-sc_threshold", "0", str(path))
        media = self.draw("camera-out.mp4", [Clip(str(path), 0, 1.0, source_in=2.0)])
        frames = self.frames(media)
        self.assertColor(frames[4][160, 90], RED)
        self.assertColor(frames[5][160, 90], GREEN)
        self.assertNotIn("render_warnings", media.meta)

    def test_an_open_gop_source_entered_in_the_middle_is_not_called_damaged(self):
        path = self.dir / "opengop.mp4"
        ffmpeg("-f", "lavfi", "-i", "testsrc2=size=180x320:rate=20:duration=6", "-c:v", "libx264",
               "-pix_fmt", "yuv420p", "-x264-params", "open-gop=1:keyint=20:min-keyint=20:scenecut=0:bframes=3",
               str(path))
        for i, source_in in enumerate((1.0, 2.3, 3.0)):
            media = self.draw(f"opengop-{i}.mp4", [Clip(str(path), 0, 1.0, source_in=source_in)])
            self.assertNotIn("render_warnings", media.meta)

    def test_clips_that_nearly_meet_leave_no_black_frame(self):
        media = self.draw("gap.mp4", [Clip(self.flat("r.png", RED), 0, 1.01),
                                      Clip(self.flat("g.png", GREEN), 1.025, 1.0)], fps=30)
        frames = self.frames(media)
        self.assertColor(frames[29][160, 90], RED)
        self.assertColor(frames[30][160, 90], RED)
        self.assertColor(frames[31][160, 90], GREEN)

    def test_split_screen_regions_are_drawn_over_the_full_frame(self):
        media = self.draw("split.mp4", [
            Clip(self.flat("s1.png", RED), 0, 0.5, region=(0, 0, 1, 0.5)),
            Clip(self.flat("s2.png", GREEN), 0, 0.5, region=(0, 0.5, 1, 0.5)),
            Clip(self.flat("s0.png", BLUE), 0, 0.5)])
        frame = self.frames(media)[2]
        self.assertColor(frame[80, 90], RED)
        self.assertColor(frame[240, 90], GREEN)


class Motion(Base):
    def square(self) -> str:
        picture = np.zeros((640, 360, 3), np.uint8)
        picture[220:420, 80:280] = WHITE
        return self.image("square.png", picture)

    def test_zooms_grow_and_shrink(self):
        media = self.draw("zoom.mp4", [Clip(self.square(), 0, 1.0, motion="zoom_in"),
                                       Clip(self.square(), 1.0, 1.0, motion="zoom_out")])
        lit = [int((f[:, :, 1] > 128).sum()) for f in self.frames(media)]
        self.assertGreater(lit[9], lit[0] * 1.2)
        self.assertLess(lit[19], lit[10] * 0.85)

    def test_pans_move_the_view_the_way_they_are_named(self):
        picture = np.zeros((640, 640, 3), np.uint8)
        picture[280:360, 280:360] = WHITE
        source = self.image("dot.png", picture)
        for motion, axis, sign in (("pan_right", 1, -1), ("pan_left", 1, 1), ("pan_down", 0, -1), ("pan_up", 0, 1)):
            if axis == 0:                       # a tall picture, so there is something to travel over
                tall = np.zeros((1280, 360, 3), np.uint8)
                tall[600:680, 140:220] = WHITE
                source = self.image("tall.png", tall)
            frames = self.frames(self.draw(f"{motion}.mp4", [Clip(source, 0, 1.0, motion=motion)]))
            first, last = (np.argwhere(f[:, :, 1] > 128).mean(axis=0)[axis] for f in (frames[0], frames[-1]))
            self.assertGreater((last - first) * sign, 15, f"{motion}: the dot went from {first} to {last}")


class Transitions(Base):
    def pair(self, transition: str):
        clips = [Clip(self.flat("r.png", RED), 0, 1.0), Clip(self.flat("g.png", GREEN), 1.0, 1.0,
                                                             transition=transition)]
        frames = self.frames(self.draw(f"{transition}.mp4", clips, fps=20))
        self.assertEqual(len(frames), 40, "a transition adds or removes no time")
        self.assertColor(frames[19][160, 90], RED)
        self.assertColor(frames[32][160, 90], GREEN)
        return frames

    def test_cut(self):
        self.assertColor(self.pair("cut")[20][160, 90], GREEN)

    def test_fade_and_zoom_mix_both_pictures(self):
        for transition in ("fade", "zoom"):
            middle = self.pair(transition)[22][160, 90].astype(int)
            self.assertTrue(60 < middle[1] < 220 and 40 < middle[2] < 220, f"{transition}: {middle}")

    def test_flash_whitens_then_clears(self):
        self.assertGreater(int(self.pair("flash")[20][160, 90].min()), 120)

    def test_wipe_and_slide_show_both_side_by_side(self):
        for transition in ("wipe", "slide"):
            frame = self.pair(transition)[22]
            self.assertColor(frame[160, 5], GREEN if transition == "wipe" else RED)
            self.assertColor(frame[160, 175], RED if transition == "wipe" else GREEN)

    def test_the_first_frame_is_never_a_fade_from_black_or_a_flash(self):
        for transition in ("fade", "flash"):
            media = self.draw(f"first-{transition}.mp4",
                              [Clip(self.flat("r.png", RED), 0, 0.5, transition=transition)])
            self.assertColor(self.frames(media)[0][160, 90], RED)


class Overlays(Base):
    def lit(self, frame):
        """Where the picture differs from the flat dark blue behind the text."""
        return np.argwhere(np.abs(frame.astype(int) - np.array((90, 40, 20))).max(axis=2) > 60)

    def over(self, name: str, text, seconds: float = 1.0):
        back = self.flat("back.png", (90, 40, 20), 540, 960)
        return self.frames(self.draw(name, [Clip(back, 0, seconds)], texts=[text], size=(540, 960)))

    def test_every_position_stays_inside_the_safe_zone_only_while_it_is_on(self):
        long = "WAIT FOR IT because this caption is far too long to sit on a single line \U0001F525" * 2
        left, top, right, bottom = 60, 135, 470, 624          # safe_zone.strict at half size
        for position in ("top", "center", "bottom"):
            frames = self.over(f"text-{position}.mp4", Text(long, 0.3, 0.4, role="hook", position=position))
            self.assertEqual(len(self.lit(frames[1])), 0)
            self.assertEqual(len(self.lit(frames[8])), 0)
            ink = self.lit(frames[4])
            self.assertGreater(len(ink), 500)
            (y0, x0), (y1, x1) = ink.min(axis=0), ink.max(axis=0)
            self.assertTrue(left - 2 <= x0 and x1 <= right + 2 and top - 2 <= y0 and y1 <= bottom + 2,
                            f"{position}: {x0},{y0} to {x1},{y1}")

    def test_the_position_picks_the_height(self):
        heights = [float(self.lit(self.over(f"at-{p}.mp4", Text("HI", 0, 0.5, position=p), 0.5)[2])[:, 0].mean())
                   for p in ("top", "upper", "center", "lower", "bottom")]
        self.assertEqual(heights, sorted(heights))
        self.assertGreater(heights[-1] - heights[0], 400)

    def test_the_word_being_said_is_colored(self):
        words = [["ONE", 0.0, 0.5], ["TWO", 0.5, 1.0]]
        frames = self.over("words.mp4", Text("ONE TWO", 0, 1.0, words=words))

        def yellow_at(frame) -> float:
            b, g, r = (frame[:, :, i].astype(int) for i in range(3))
            found = np.argwhere((r > 190) & (g > 170) & (b < 120))
            self.assertGreater(len(found), 20)
            return float(found[:, 1].mean())

        self.assertLess(yellow_at(frames[2]) + 30, yellow_at(frames[7]))

    def test_right_to_left_text_is_refused_not_drawn_backwards(self):
        for words in ("\u05e9\u05dc\u05d5\u05dd \u05e2\u05d5\u05dc\u05dd", "\u0645\u0631\u062d\u0628\u0627"):
            with self.assertRaisesRegex(ValueError, "right-to-left"):
                self.over("rtl.mp4", Text(words, 0, 0.5))

    def test_text_with_nothing_to_draw_is_an_error(self):
        with self.assertRaises(ValueError):
            self.over("emoji.mp4", Text("\U0001F525", 0, 0.5))

    def test_a_character_the_font_has_no_glyph_for_is_an_error_not_a_box(self):
        with self.assertRaisesRegex(ValueError, "no glyph"):
            self.over("tofu.mp4", Text("HI \U000F0000", 0, 0.5))
        self.over("accents.mp4", Text("\u00c9l ni\u00f1o \u2013 \u201cyes\u201d\u2026", 0, 0.5), 0.5)


class Sound(Base):
    def picture(self, seconds: float) -> Clip:
        return Clip(self.flat("p.png", RED), 0, seconds)

    def level(self, samples, start: float, end: float, frequency: int) -> float:
        piece = samples[int(start * 48000):int(end * 48000), 0]
        wave = np.exp(-2j * np.pi * frequency * np.arange(len(piece)) / 48000)
        return float(20 * np.log10(abs(np.dot(piece, wave)) * 2 / len(piece) + 1e-9))

    def test_the_mix_is_mastered_to_the_platform_level(self):
        for name, gain in (("quiet.mp4", -30.0), ("loud.mp4", 20.0)):
            media = self.draw(name, [self.picture(4.0)],
                              tracks=[Track(self.tone("m.wav", 440, 4, volume=4), gain_db=gain)])
            from shorts.checks.loudness import measure

            heard = measure(media)
            self.assertAlmostEqual(heard["lufs"], -14.0, delta=1.0)
            self.assertLessEqual(heard["true_peak"], -1.0)

    def test_a_mix_that_cannot_reach_the_level_says_so(self):
        clicks = np.zeros((48000 * 6, 2), np.float32)
        clicks[::24000] = 0.9
        warnings: list[str] = []
        sound.master(clicks, warnings)
        self.assertEqual(len(warnings), 1)
        self.assertRegex(warnings[0], r"LUFS, not -14: its peaks leave no room")
        media = self.draw("fine.mp4", [self.picture(4.0)], tracks=[Track(self.tone("f.wav", 440, 4))])
        self.assertNotIn("render_warnings", media.meta)

    def test_the_limiter_holds_peaks_between_samples(self):
        rng = np.random.default_rng(1)
        noise = (rng.normal(0, 0.05, (48000 * 2, 2))).astype(np.float32)
        noise[::4000] = 0.9
        out = sound.master(noise)
        self.assertLessEqual(float(sound._true_peak(out).max()), 10 ** (-1.5 / 20) + 1e-3)

    def test_music_ducks_under_the_voice_and_gain_sets_the_balance(self):
        music = self.tone("bed.wav", 300, 6)
        voice = self.tone("voice.wav", 1000, 6, silent_until=2.0, silent_from=4.0)
        fx = self.tone("fx.wav", 3000, 6)
        media = self.draw("duck.mp4", [self.picture(6.0)], tracks=[
            Track(music, duck=True), Track(voice, role="voice"), Track(fx, role="sfx", gain_db=-12)])
        heard = media.samples()
        alone, under = self.level(heard, 0.5, 1.5, 300), self.level(heard, 2.5, 3.5, 300)
        self.assertAlmostEqual(alone - under, 12, delta=2)
        self.assertAlmostEqual(self.level(heard, 5.0, 5.8, 300), alone, delta=1.5)
        self.assertAlmostEqual(alone - self.level(heard, 0.5, 1.5, 3000), 12, delta=2)

    def test_start_duration_and_source_in_place_a_track(self):
        late = self.tone("late.wav", 500, 4, silent_until=2.0)
        media = self.draw("place.mp4", [self.picture(4.0)],
                          tracks=[Track(late, start=1.0, duration=1.0, source_in=2.0)])
        heard = media.samples()
        self.assertGreater(self.level(heard, 1.2, 1.8, 500), -30)
        self.assertLess(self.level(heard, 0.2, 0.8, 500), -60)
        self.assertLess(self.level(heard, 2.3, 3.8, 500), -60)

    def cut(self, name: str, *encode: str) -> str:
        """A 10 s tone with the last 60% of its bytes gone."""
        path = self.dir / name
        ffmpeg("-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=10", *encode, str(path))
        data = path.read_bytes()
        path.write_bytes(data[:len(data) * 2 // 5])
        return str(path)

    def test_a_cut_off_sound_file_is_not_silently_half_silent(self):
        clip = self.picture(8.0)
        with self.assertRaisesRegex(RuntimeError, "cut.m4a is damaged"):
            self.draw("cut-m4a.mp4", [clip], tracks=[Track(self.cut("cut.m4a", "-movflags", "+faststart"))])
        self.assertFalse((self.dir / "cut-m4a.mp4").exists())
        for name in ("cut.mp3", "cut.wav", "cut.ogg"):
            media = self.draw(f"{name}.mp4", [clip], tracks=[Track(self.cut(name), role="voice")])
            self.assertTrue(any(name in w for w in media.meta.get("render_warnings", [])), f"{name}: no warning")

    def test_a_healthy_file_that_ends_early_warns_only_when_more_was_asked_for(self):
        for name in ("short.mp3", "short.m4a", "short.ogg", "short.wav", "short.flac"):
            path = self.tone(name, 440, 2)
            media = self.draw(f"{name}.mp4", [self.picture(4.0)], tracks=[Track(path)])
            self.assertNotIn("render_warnings", media.meta, name)
        media = self.draw("asked.mp4", [self.picture(4.0)], tracks=[Track(path, duration=3.5)])
        self.assertRegex(media.meta["render_warnings"][0], r"only 2\.00s of the 3\.5s asked for")

    def test_a_source_track_without_sound_is_reported_not_hidden(self):
        mute = self.dir / "mute.mp4"
        ffmpeg("-f", "lavfi", "-i", "color=c=red:size=180x320:rate=10:duration=1", "-c:v", "libx264",
               "-pix_fmt", "yuv420p", str(mute))
        media = self.draw("mute-out.mp4", [Clip(str(mute), 0, 1.0)], tracks=[Track(str(mute), role="source")])
        self.assertIn("mute.mp4", media.meta["render_warnings"][0])
        with self.assertRaises(ValueError):
            self.draw("mute-music.mp4", [Clip(str(mute), 0, 1.0)], tracks=[Track(str(mute))])


if __name__ == "__main__":
    unittest.main()

"""End-to-end tests against local mocks. No network, no spend.   python -m unittest discover -s tests -v"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import mock_server as mock

ROOT = Path(__file__).resolve().parent.parent


def ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args], check=True)


class PipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        tmp = Path(cls.tmp.name)
        cls.face = tmp / "face.png"
        ffmpeg("-f", "lavfi", "-i", "testsrc2=size=512x512:rate=1", "-frames:v", "1", str(cls.face))
        video = tmp / "mock.mp4"
        ffmpeg("-f", "lavfi", "-i", "testsrc2=size=720x1280:rate=12", "-f", "lavfi", "-i", "sine=frequency=330",
               "-t", "30", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", str(video))
        cls.video_bytes = video.read_bytes()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        self.server, self.state, self.base = mock.start(self.video_bytes)
        self.runs = Path(self.tmp.name) / f"runs-{id(self)}"
        self.env = {
            **os.environ,
            "VLOG_TEST_MODE": "1",
            "OPENROUTER_API_ORIGIN": self.base,
            "CARTESIA_API_ORIGIN": self.base,
            "OPENROUTER_API_KEY": mock.OR_KEY,
            "CARTESIA_API_KEY": mock.CARTESIA_KEY,
            "VLOG_POLL_INTERVAL": "0.05",
            "VLOG_RUNS_DIR": str(self.runs),
            "ASSETS_DIR": f"{self.runs}-library",
            "VLOG_X264_PRESET": "ultrafast",
            "VLOG_ENV_FILE": str(Path(self.tmp.name) / "tests-never-read-the-real.env"),
        }
        self.env.pop("CARTESIA_VOICE_ID", None)

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def cli(self, *args: str, env: dict | None = None) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, "-X", "utf8", str(ROOT / "vlog.py"), *args],
            cwd=ROOT, env=env or self.env, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=180,
        )

    def latest_run(self) -> Path:
        return sorted(self.runs.glob("*"))[-1]

    # ------------------------------------------------------------------
    def test_full_run_with_claude_trim_probe_and_critique(self):
        out = self.cli("run", "--face", str(self.face), "--probe", "--critique", "--yes")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        run = self.latest_run()

        # Claude was used for exactly the four jobs, in order, and saw the face only when planning.
        self.assertEqual(self.state.chat, ["plan", "trim", "direct", "critique"])
        self.assertTrue(self.state.chat_had_image["plan"])
        self.assertTrue(self.state.chat_had_image["critique"])
        self.assertFalse(self.state.chat_had_image["trim"])

        # Voice: Joe was found by name; one TTS call per line (plus the re-render after the trim).
        self.assertTrue(all(call["voice"] == "voice-joe-123" for call in self.state.tts))
        self.assertTrue(all(call["model_id"] == "sonic-3.6" for call in self.state.tts))

        # Paralinguistics: the voice model gets the one nonverbal tag it can perform and none of the
        # stage directions; the video model gets every cue as a parenthetical it can act out.
        transcripts = [call["transcript"] for call in self.state.tts]
        self.assertTrue(any("[laughter]" in t for t in transcripts))
        self.assertTrue(any(t.startswith("Hmm. ") for t in transcripts))      # [hm], voiced as a sound
        self.assertTrue(any(t.endswith(" Brr.") for t in transcripts))        # [shiver]
        for cue in ("[inhale]", "[exhale]", "[hm]", "[shiver]"):
            self.assertFalse(any(cue in t for t in transcripts), cue)

        # Two Muse jobs: a 4s probe then the 30s render, both with face + voice references.
        probe, full = self.state.video_payloads
        self.assertEqual((probe["duration"], full["duration"]), (4, 30))
        for payload in (probe, full):
            self.assertEqual(payload["model"], "meta/muse-video-2")
            self.assertEqual(payload["aspect_ratio"], "9:16")
            self.assertEqual(payload["resolution"], "720p")
            self.assertEqual([r["type"] for r in payload["input_references"]], ["image_url", "audio_url"])
            self.assertTrue(payload["input_references"][0]["image_url"]["url"].startswith("data:image/jpeg;base64,"))
            self.assertTrue(payload["input_references"][1]["audio_url"]["url"].startswith("data:audio/mpeg;base64,"))
        self.assertIn("MOCK DIRECTED PROMPT", full["prompt"])
        self.assertEqual(probe["prompt"].count("The speaker says"), 1)  # probe covers only the first line
        self.assertNotIn("REVEAL DIRECTION", probe["prompt"])           # and never pays for the reveal
        self.assertIn("(a quick, audible breath in)", probe["prompt"])
        self.assertNotIn("video loops", probe["prompt"])                 # the loop belongs to the full take
        self.assertNotIn("[inhale]", probe["prompt"])
        for label in ("FRAMING:", "LOOK:", "PERFORMANCE:", "VOICE AND SOUND:"):
            self.assertIn(label, probe["prompt"])

        # Timing: speech fits the budget after the trim, and the master track is exactly 30s.
        timings = __import__("json").loads((run / "timings.json").read_text())
        self.assertLessEqual(timings["speech_end"], 29.0)
        voice = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(run / "voice.wav")],
                               capture_output=True, text=True).stdout
        self.assertAlmostEqual(float(voice), 30.0, delta=0.05)

        # Outputs exist, have audio, and the two cuts differ in how the audio was produced.
        for name in ("final_joe.mp4", "final_native.mp4", "probe.mp4", "critique.json", "video_prompt.revised.txt",
                     "captions_native.ass", "captions_joe.ass", "sync_report.json"):
            self.assertTrue((run / name).is_file(), name)

        # Phone masters: 1080x1920 with 48 kHz audio, and text that follows what was actually heard.
        for name in ("final_native.mp4", "final_joe.mp4"):
            shape = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "stream=width,height,sample_rate", "-of", "csv=p=0", str(run / name)],
                capture_output=True, text=True).stdout.split()
            self.assertIn("1080,1920", shape, name)
            self.assertIn("48000", shape, name)
        self.assertEqual(len(self.state.stt), 2)
        self.assertTrue(all(call["multipart"] and call["word_timestamps"] and call["model"] and call["has_wav"]
                            for call in self.state.stt))
        # The Cartesia voice is rebuilt on the video's timing, not just laid over the picture.
        report = __import__("json").loads((run / "sync_report.json").read_text())
        self.assertTrue(report["fitted"])
        self.assertTrue(report["pieces"])
        self.assertEqual(report["voice_source"], "voice.wav")     # same pace as the video: nothing re-recorded
        self.assertTrue((run / "voice_fitted.wav").is_file())
        self.assertIn("moved onto the video's lips, over the video's own sound", out.stdout)
        for name in ("captions_native.ass", "captions_joe.ass"):
            ass = (run / name).read_text(encoding="utf-8")
            self.assertIn("AI-GENERATED", ass)
            self.assertIn("LIGHTS OUT", ass)          # emphasis card
            self.assertIn("in this video", ass)       # spoken-phrase caption
            self.assertIn("INPUT: 1 PHOTO", ass)      # split-screen label
            label = next(line for line in ass.splitlines() if line.endswith("INPUT: 1 PHOTO"))
            self.assertNotIn(",0:00:30.00,", label)   # the split screen ends before the last line
            self.assertNotIn("[laughter]", ass)
            self.assertNotIn("[inhale]", ass)

        # Secrets never land on disk; data URLs are redacted in saved requests.
        for path in run.rglob("*"):
            if path.is_file() and path.suffix in {".json", ".txt", ".ass"}:
                text = path.read_text(encoding="utf-8", errors="replace")
                self.assertNotIn(mock.OR_KEY, text, path.name)
                self.assertNotIn(mock.CARTESIA_KEY, text, path.name)
        saved = (run / "video.request.json").read_text()
        self.assertIn("chars>", saved)
        self.assertLess(len(saved), 5000)
        self.assertEqual(self.state.bad_auth, [])

    def test_refuses_to_spend_without_yes(self):
        self.assertEqual(self.cli("plan", "--face", str(self.face), "--sample").returncode, 0)
        self.assertEqual(self.cli("voice", "--no-claude").returncode, 0)
        self.assertEqual(self.cli("direct", "--no-claude").returncode, 0)
        out = self.cli("video")  # stdin is not a TTY and no --yes
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("Refusing to spend", out.stdout + out.stderr)
        self.assertEqual(self.state.video_payloads, [])

    def test_audio_reference_rejected_stops_before_spending_then_falls_back_on_request(self):
        self.state.reject_audio = True
        for step in (["plan", "--face", str(self.face), "--sample"], ["voice", "--no-claude"], ["direct", "--no-claude"]):
            self.assertEqual(self.cli(*step).returncode, 0)
        out = self.cli("video", "--yes")
        self.assertEqual(out.returncode, 3, out.stdout + out.stderr)
        self.assertIn("--audio-url", out.stdout + out.stderr)
        self.assertEqual(self.state.video_payloads, [])
        self.assertFalse((self.latest_run() / "muse_raw.mp4").exists())

        out = self.cli("video", "--yes", "--allow-native-voice")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        (payload,) = self.state.video_payloads
        self.assertEqual([r["type"] for r in payload["input_references"]], ["image_url"])
        self.assertTrue((self.latest_run() / "muse_raw.mp4").is_file())

    def test_a_submitted_job_is_collected_again_instead_of_bought_twice(self):
        from unittest import mock as umock
        from vlogkit import muse, pipeline as pl
        from vlogkit.config import Settings
        from vlogkit.http import ApiError

        for step in (["plan", "--face", str(self.face), "--sample"], ["voice", "--no-claude"], ["direct", "--no-claude"]):
            self.assertEqual(self.cli(*step).returncode, 0)
        run = self.latest_run()
        # The connection drops while the job is rendering: the job is remembered, nothing is downloaded.
        with umock.patch.dict(os.environ, self.env, clear=True), \
                umock.patch.object(muse, "wait", side_effect=ApiError("OpenRouter (Muse)", 0, "network error")), \
                umock.patch.object(pl, "say"), self.assertRaises(ApiError):
            pl.step_video(Settings.from_env(), pl.Run(run), audio_url=None, allow_native_voice=False, yes=True)
        self.assertTrue((run / "video.job.json").is_file())
        self.assertFalse((run / "muse_raw.mp4").exists())
        self.assertEqual(len(self.state.video_payloads), 1)
        # Running the step again collects that job, without --yes and without a second submission.
        out = self.cli("video")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn("already submitted", out.stdout)
        self.assertEqual(len(self.state.video_payloads), 1)
        self.assertTrue((run / "muse_raw.mp4").is_file())
        self.assertFalse((run / "video.job.json").exists())
        # The paid submission itself is sent exactly once, never retried.
        with umock.patch.dict(os.environ, self.env, clear=True), umock.patch.object(muse.http, "call") as call:
            call.return_value.json.return_value = {"id": "j", "polling_url": "x"}
            muse.submit(Settings.from_env(), {"input_references": []})
        self.assertEqual(call.call_args.kwargs["tries"], 1)

    def test_a_credit_refusal_buys_nothing_and_says_what_to_do(self):
        for step in (["plan", "--face", str(self.face), "--sample"], ["voice", "--no-claude"], ["direct", "--no-claude"]):
            self.assertEqual(self.cli(*step).returncode, 0)
        self.state.refuse_credits = True
        out = self.cli("video", "--yes")
        self.assertEqual(out.returncode, 4, out.stdout + out.stderr)
        self.assertIn("nothing was charged", out.stdout)
        self.assertIn("Add credits", out.stdout)
        run = self.latest_run()
        self.assertEqual(self.state.video_payloads, [])
        self.assertFalse((run / "video.job.json").exists())
        self.assertFalse((run / "muse_raw.mp4").exists())
        # With credits in place the same step goes through.
        self.state.refuse_credits = False
        self.assertEqual(self.cli("video", "--yes").returncode, 0)
        self.assertTrue((run / "muse_raw.mp4").is_file())

    def test_public_audio_url_is_passed_through(self):
        for step in (["plan", "--face", str(self.face), "--sample"], ["voice", "--no-claude"], ["direct", "--no-claude"]):
            self.assertEqual(self.cli(*step).returncode, 0)
        url = "https://files.example.com/unguessable-123.mp3"
        self.assertEqual(self.cli("video", "--yes", "--audio-url", url).returncode, 0)
        ref = self.state.video_payloads[0]["input_references"][1]
        self.assertEqual(ref["audio_url"]["url"], url)

    def test_sample_plan_fits_30_seconds_without_any_claude_call(self):
        out = self.cli("run", "--face", str(self.face), "--sample", "--no-claude", "--yes")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertEqual(self.state.chat, [])
        self.assertTrue((self.latest_run() / "final_joe.mp4").is_file())

    def test_finish_options_can_turn_the_phone_extras_off(self):
        for step in (["plan", "--face", str(self.face), "--sample"], ["voice", "--no-claude"], ["direct", "--no-claude"],
                     ["video", "--yes"]):
            self.assertEqual(self.cli(*step).returncode, 0)
        out = self.cli("finish", "--captions", "punch", "--no-receipt", "--badge-from", "start", "--no-stt", "--no-upscale")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        run = self.latest_run()
        self.assertEqual(self.state.stt, [])
        shape = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                                "-of", "csv=p=0", str(run / "final_native.mp4")], capture_output=True, text=True).stdout.strip()
        self.assertEqual(shape, "720,1280")
        ass = (run / "captions_native.ass").read_text(encoding="utf-8")
        self.assertIn("LIGHTS OUT", ass)
        self.assertNotIn("in this video", ass)
        self.assertNotIn("INPUT: 1 PHOTO", ass)
        badge = next(line for line in ass.splitlines() if line.endswith("AI-GENERATED"))
        self.assertIn(",0:00:00.00,", badge)

    def test_finish_can_work_from_an_edited_copy_and_leaves_the_first_cuts_alone(self):
        for step in (["plan", "--face", str(self.face), "--sample"], ["voice", "--no-claude"], ["direct", "--no-claude"],
                     ["video", "--yes"]):
            self.assertEqual(self.cli(*step).returncode, 0)
        run = self.latest_run()
        first = self.cli("finish", "--no-stt", "--no-upscale")
        self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
        original = (run / "final_native.mp4").read_bytes()
        original_report = (run / "sync_report.json").read_bytes()

        # Without the edited copy the step says which step makes it, and nothing is written.
        missing = self.cli("finish", "--source", "muse_edit.mp4", "--no-stt", "--no-upscale")
        self.assertNotEqual(missing.returncode, 0)
        self.assertIn("retouch", missing.stdout + missing.stderr)
        self.assertFalse((run / "final_native_edit.mp4").exists())

        # A shorter copy, as `retouch` would write it: the tag comes from the file name ("muse_edit.mp4" -> "edit").
        ffmpeg("-i", str(run / "muse_raw.mp4"), "-t", "25", "-c", "copy", str(run / "muse_edit.mp4"))
        out = self.cli("finish", "--source", "muse_edit.mp4", "--no-stt", "--no-upscale")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        for name in ("final_native_edit.mp4", "final_joe_edit.mp4", "captions_native_edit.ass", "captions_joe_edit.ass",
                     "sync_report_edit.json"):
            self.assertTrue((run / name).exists(), name)
        self.assertEqual((run / "final_native.mp4").read_bytes(), original)        # the first cuts are untouched
        self.assertEqual((run / "sync_report.json").read_bytes(), original_report)
        length = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                       str(run / "final_native_edit.mp4")], capture_output=True, text=True).stdout)
        self.assertAlmostEqual(length, 25.0, delta=0.7)                            # it was cut from the shorter source

        # An explicit tag names the outputs, so two edits can sit side by side.
        again = self.cli("finish", "--source", "muse_edit.mp4", "--tag", "alt", "--no-stt", "--no-upscale")
        self.assertEqual(again.returncode, 0, again.stdout + again.stderr)
        self.assertTrue((run / "final_native_alt.mp4").exists())
        self.assertTrue((run / "final_native_edit.mp4").exists())

    def test_lines_are_re_recorded_when_the_video_speaks_at_another_pace(self):
        import json
        from unittest import mock as umock
        from vlogkit import align, pipeline as pl
        from vlogkit.config import Settings

        # A line's pace is read off the speeds its phrases needed, longer phrases counting for more.
        fitted = [{"line_id": 1, "words_s": 1.0, "tempo": 1.25, "guessed": False},
                  {"line_id": 1, "words_s": 1.0, "tempo": 1.0, "guessed": False},
                  {"line_id": 2, "words_s": 0.5, "tempo": 1.4, "guessed": True}]
        self.assertEqual(align.line_pace(fitted), {1: round(2.0 / 1.8, 3)})     # a guessed phrase says nothing
        self.assertAlmostEqual(align.strain(fitted[:2]), __import__("math").log(1.25))
        self.assertFalse(align.pace_is_measurable([-30.0] * 500))            # no silences: word lengths are not trusted
        self.assertTrue(align.pace_is_measurable([-30.0] * 300 + [-70.0] * 200))

        for step in (["plan", "--face", str(self.face), "--sample"], ["voice", "--no-claude"], ["direct", "--no-claude"],
                     ["video", "--yes"]):
            self.assertEqual(self.cli(*step).returncode, 0)
        run, first_takes = self.latest_run(), len(self.state.tts)
        # The video says line 1 30% faster and line 10 20% slower than the voice track.
        with umock.patch.dict(os.environ, self.env, clear=True), \
                umock.patch.object(align, "pace_is_measurable", return_value=True), \
                umock.patch.object(align, "line_pace", return_value={1: 1.3, 2: 1.05, 10: 0.8}), \
                umock.patch.object(align, "strain", side_effect=[0.1, 0.5]), \
                umock.patch.object(pl, "say") as said:      # the new takes needed less stretching (0.1) than the first (0.5)
            pl.step_finish(Settings.from_env(), pl.Run(run), revoice=True)
        self.assertEqual(sorted(call["generation_config"]["speed"] for call in self.state.tts[first_takes:]), [0.8, 1.3])
        self.assertTrue(any("re-recorded line 1, 10" in str(call) for call in said.call_args_list))
        report = json.loads((run / "sync_report.json").read_text())
        self.assertEqual(report["voice_source"], "voice_paced.wav")
        self.assertTrue(report["fitted"])
        self.assertEqual([call["of_video"] for call in self.state.stt], [False, True, False])   # track, video, re-recorded track

        # New takes that need more stretching than the first ones are not used.
        with umock.patch.dict(os.environ, self.env, clear=True), \
                umock.patch.object(align, "pace_is_measurable", return_value=True), \
                umock.patch.object(align, "line_pace", return_value={1: 1.3, 2: 1.05, 10: 0.8}), \
                umock.patch.object(align, "strain", side_effect=[0.5, 0.1]), \
                umock.patch.object(pl, "say") as said:
            pl.step_finish(Settings.from_env(), pl.Run(run), revoice=True)
        self.assertEqual(json.loads((run / "sync_report.json").read_text())["voice_source"], "voice.wav")
        self.assertTrue(any("first takes are used" in str(call) for call in said.call_args_list))

        # Re-recording is opt-in: a plain finish never asks for new takes.
        takes = len(self.state.tts)
        self.assertEqual(self.cli("finish").returncode, 0)
        self.assertEqual(len(self.state.tts), takes)

        # Switched off: the track is laid over the picture as it is, with nothing under it.
        out = self.cli("finish", "--no-fit", "--dry-voice")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertFalse(json.loads((run / "sync_report.json").read_text())["fitted"])
        self.assertIn("not moved", out.stdout)

    def test_cartesia_voice_is_moved_onto_the_videos_timing(self):
        import math, struct, wave
        from vlogkit import align, media

        def tones(name: str, bursts, seconds: float, rate: int = 44100) -> Path:
            samples = [0] * int(seconds * rate)
            for begin, end in bursts:
                for i in range(int(begin * rate), int(end * rate)):
                    samples[i] = int(9000 * math.sin(2 * math.pi * 440 * i / rate))
            path = Path(self.tmp.name) / name
            with wave.open(str(path), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(rate)
                w.writeframes(struct.pack(f"<{len(samples)}h", *samples))
            return path

        def words(times):
            names = ["one", "two", "three", "four", "five", "six"]
            return [{"line_id": 1 if i < 3 else 2, "word": name, "start": a, "end": b, "heard": True}
                    for i, (name, (a, b)) in enumerate(zip(names, times))]

        plan = {"lines": [{"id": 1, "text": "one two three"}, {"id": 2, "text": "four five six"}]}
        spans = [{"id": 1, "start": 0.5, "end": 2.0}, {"id": 2, "start": 3.0, "end": 3.8}]
        track = words([(0.5, 0.75), (0.75, 1.0), (1.4, 2.0), (3.0, 3.25), (3.27, 3.52), (3.55, 3.8)])
        # The video says the same words earlier and faster.
        video = words([(0.2, 0.4), (0.4, 0.6), (1.0, 1.5), (2.0, 2.2), (2.2, 2.4), (2.4, 2.6)])
        voice = tones("fit_voice.wav", [(0.5, 1.0), (1.4, 2.0), (3.0, 3.8)], 4.5)
        track_sound = media.sound_levels(voice)

        pieces, fitted = align.fit_voice(plan, track, video, spans, track_sound, None, 4.0)
        self.assertEqual([piece["text"] for piece in pieces], ["one two", "three", "four five six"])
        for piece, tempo in zip(pieces, (1.25, 1.2, 4 / 3)):
            self.assertAlmostEqual(piece["tempo"], tempo, delta=0.03)
        for word, want in zip(fitted, video):
            self.assertAlmostEqual(word["start"], want["start"], delta=0.03, msg=word["word"])

        out = media.fitted_voice(voice, pieces, Path(self.tmp.name) / "fit_out.wav", duration=4.0)
        self.assertAlmostEqual(media.wav_duration(out), 4.0, delta=0.01)
        heard = align.sound_runs(*media.sound_levels(out), bridge=0.05)
        self.assertEqual(len(heard), 3, heard)
        for (start, end), (want_start, want_end) in zip(heard, [(0.2, 0.6), (1.0, 1.5), (2.0, 2.6)]):
            self.assertAlmostEqual(start, want_start, delta=0.03)       # the sound really is where the video speaks
            self.assertAlmostEqual(end, want_end, delta=0.04)

        # By ear: the transcript stamped the video's words 0.06s early; the video's own sound says where they are.
        video_sound = media.sound_levels(tones("fit_video.wav", [(0.26, 0.66), (1.06, 1.56), (2.06, 2.66)], 4.0))
        pieces, fitted = align.fit_voice(plan, track, video, spans, track_sound, video_sound, 4.0)
        self.assertEqual([piece["lag"] for piece in pieces], [0.06, 0.06, 0.06])
        out = media.fitted_voice(voice, pieces, Path(self.tmp.name) / "fit_out2.wav", duration=4.0)
        for row in align.voice_match(plan, fitted, media.sound_levels(out), video_sound):
            self.assertLessEqual(abs(row["offset"]), 0.01)
            self.assertGreater(row["match"], 0.9)
        # ...and the same check catches a voice that was only laid over the picture.
        raw = [dict(w) for w in track]
        self.assertGreater(abs(align.voice_match(plan, raw, track_sound, video_sound, reach=0.5)[0]["offset"]), 0.2)

    def test_a_laugh_gives_way_when_the_video_left_no_room_for_it(self):
        from vlogkit import align

        hop, levels = 0.01, [-90.0] * 400
        for i in range(50, 190):                 # "one", a laugh, "two three": one unbroken stretch of sound
            levels[i] = -25.0
        plan = {"lines": [{"id": 1, "text": "one [laughter] two three"}]}
        spans = [{"id": 1, "start": 0.5, "end": 1.9}]

        def words(times):
            return [{"line_id": 1, "word": name, "start": a, "end": b, "heard": True}
                    for name, (a, b) in zip(["one", "two", "three"], times)]

        track = words([(0.5, 0.8), (1.3, 1.6), (1.6, 1.9)])
        roomy, _ = align.fit_voice(plan, track, words([(0.2, 0.5), (1.0, 1.3), (1.3, 1.6)]), spans, (hop, levels), None, 4.0)
        self.assertEqual([piece["text"] for piece in roomy], ["one", "two three"])
        self.assertEqual(roomy[0]["cut"], 0.0)                       # the video paused too: the laugh stays
        self.assertAlmostEqual(roomy[0]["src_end"], 1.28, delta=0.01)

        tight, fitted = align.fit_voice(plan, track, words([(0.2, 0.5), (0.52, 0.8), (0.8, 1.1)]), spans, (hop, levels), None, 4.0)
        self.assertGreater(tight[0]["cut"], 0.4)                     # no pause in the video: the laugh is faded out
        self.assertLessEqual(tight[0]["sound_end"], tight[1]["onset"])
        self.assertAlmostEqual(tight[1]["onset"], 0.52, delta=0.01)  # and "two" still starts with the lips
        self.assertAlmostEqual(fitted[1]["start"], 0.52, delta=0.01)

    def test_plan_file_is_used_as_written_without_claude(self):
        import json
        from vlogkit import playbook as pb

        plan = pb.sample_plan()
        plan["title"] = "My Own Script"
        plan["lines"][0]["text"] = "[inhale] Hey. [burp] One thing here is fake."
        path = Path(self.tmp.name) / "my_plan.json"
        path.write_text(json.dumps(plan), encoding="utf-8")
        out = self.cli("plan", "--face", str(self.face), "--plan-file", str(path))
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        saved = json.loads((self.latest_run() / "plan.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["title"], "My Own Script")
        self.assertEqual(saved["lines"][0]["text"], "[inhale] Hey. One thing here is fake.")   # unknown cue dropped
        self.assertIn("dropped unknown cue", out.stdout)
        self.assertEqual(self.state.chat, [])

    def test_script_cues_reach_the_right_machine(self):
        from vlogkit import playbook as pb

        text = "[inhale] That pigeon? [laughter] He's a little suspicious. [hm]"
        self.assertEqual(pb.spoken_text(text), "That pigeon? He's a little suspicious.")
        self.assertEqual(pb.tts_text(text), "That pigeon? [laughter] He's a little suspicious. Hmm.")
        self.assertEqual(pb.tts_text("Let it snow. [shiver]"), "Let it snow. Brr.")
        self.assertEqual(pb.tts_text("[exhale] It's me."), "It's me.")
        self.assertEqual(
            pb.muse_dialogue(text),
            '(a quick, audible breath in) "That pigeon?" (a short, breathy laugh) "He\'s a little suspicious." (a low, amused "hmm")',
        )

    def test_captions_follow_what_was_heard_not_the_plan(self):
        from vlogkit import align, playbook as pb

        plan, _ = pb.validate_plan(pb.sample_plan())
        script = align.script_words(plan)
        # The video said everything 0.7s late, misheard one word and dropped another.
        heard = [{"word": w["word"], "start": 1.0 + i * 0.4, "end": 1.3 + i * 0.4} for i, w in enumerate(script)]
        heard[3]["word"] = "thus"
        del heard[10]
        words, share = align.align(plan, heard)
        self.assertGreater(share, 0.9)
        self.assertEqual(len(words), len(script))
        self.assertTrue(all(a["start"] <= b["start"] for a, b in zip(words, words[1:])))
        self.assertAlmostEqual(words[0]["start"], 1.0)
        self.assertFalse(words[3]["heard"])
        self.assertTrue(heard[2]["end"] <= words[3]["start"] <= heard[4]["start"])

        events = align.caption_events(plan, words, mode="full", duration=30.0)
        self.assertTrue(all(start < end for start, end, _, _ in events))
        self.assertTrue(all(a[1] <= b[0] for a, b in zip(events, events[1:])))          # never two at once
        self.assertTrue(all(len(text) <= 22 for _, _, text, style in events if style == "cap"))
        self.assertEqual([text for _, _, text, style in events if style == "punch"],
                         ["IT'S ME.", "LIGHTS OUT", "LET IT SNOW", "CUT.", "LOOKS REAL?\nLOOK AGAIN."])

        self.assertEqual([text for _, _, text, style in events if style == "cap"][:4],
                         ["Okay, one thing", "in this video", "is fake", "Spot it"])
        cut = next(w["start"] for w in words if w["word"] == "cut.")                     # "CUT." waits for "cut"
        self.assertAlmostEqual(next(start for start, _, text, _ in events if text == "CUT."), cut - 0.05, places=2)

        said = {w["word"]: w["start"] for w in words if w["line_id"] == 10}
        start, end = align.receipt_window(plan, words, 30.0)
        self.assertAlmostEqual(start, said["one"] - 0.1, places=2)                       # cuts in on "one photo"
        self.assertAlmostEqual(end, next(w["start"] for w in words if w["line_id"] == 11) - 0.1, places=2)
        self.assertAlmostEqual(align.badge_time(plan, words, "reveal"),                  # badge from "It's me."
                               next(w["start"] for w in words if w["line_id"] == 5) - 0.1)
        self.assertEqual(align.badge_time(plan, words, "start"), 0.0)
        self.assertEqual(align.caption_events(plan, words, mode="none", duration=30.0), [])

    def test_word_times_are_pulled_onto_the_sound(self):
        from vlogkit import align

        hop, levels = 0.01, [-90.0] * 300
        for begin, end in ((0.50, 0.90), (1.60, 2.00), (2.40, 2.80)):        # three bursts of speech
            for i in range(int(begin / hop), int(end / hop)):
                levels[i] = -20.0
        heard = [  # stamped back to back, the way speech-to-text does it
            {"word": "And", "start": 0.10, "end": 0.80},      # stamped in the silence before the word
            {"word": "cut.", "start": 0.80, "end": 2.30},     # stamped on the tail of the word before
            {"word": "Done.", "start": 2.55, "end": 3.00},    # stamped late
        ]
        snapped = align.snap_to_sound(heard, hop, levels)
        self.assertEqual([round(w["start"], 2) for w in snapped], [0.50, 1.60, 2.40])
        self.assertEqual([round(w["end"], 2) for w in snapped][1:], [2.00, 2.80])
        self.assertEqual(align.snap_to_sound(heard, hop, [-20.0] * 300), heard)   # no silences: left alone

    def test_house_plan_respects_its_own_word_budget(self):
        from vlogkit import playbook as pb

        plan = pb.sample_plan()
        self.assertLessEqual(pb.word_count(plan), pb.word_budget(30))
        _, notes = pb.validate_plan(plan)
        self.assertEqual(notes, [])

    def test_voices_command_finds_joe_and_estimate_reports_live_price(self):
        out = self.cli("voices")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn("voice-joe-123", out.stdout)
        self.assertIn("Joe", out.stdout)
        out = self.cli("estimate", "--duration", "30")
        self.assertIn("$2.40", out.stdout)

    def test_every_subcommand_has_working_help(self):
        for cmd in ("voices", "plan", "voice", "direct", "probe", "video", "retouch", "finish", "critique", "estimate", "run"):
            out = self.cli(cmd, "--help")
            self.assertEqual(out.returncode, 0, f"{cmd}: {out.stderr}")

    # ------------------------------------------------------------------ files and money that must not be lost
    def made(self, *extra: list[str]) -> Path:
        """A sample run voiced and directed for free, plus any further steps. Returns its folder."""
        for step in (["plan", "--face", str(self.face), "--sample"], ["voice", "--no-claude"], ["direct", "--no-claude"],
                     *extra):
            out = self.cli(*step)
            self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        return self.latest_run()

    def in_process(self):
        """For calling pipeline steps directly: the same environment the command line gets."""
        from unittest import mock as umock

        return umock.patch.dict(os.environ, self.env, clear=True)

    def kept_in_library(self, sha: str) -> bool:
        from assetlib import library

        with self.in_process():
            try:
                library.get(sha)
            except KeyError:
                return False
        return True

    def test_finish_keeps_the_old_cuts_before_writing_over_them(self):
        import shutil
        from videotests import cases

        run = self.made(["video", "--yes"], ["finish", "--no-stt", "--no-upscale"])
        old = cases.file_hash(run / "final_native.mp4")
        shutil.rmtree(self.env["ASSETS_DIR"])                  # cuts made before there was a library
        out = self.cli("finish", "--captions", "punch", "--no-stt", "--no-upscale")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertNotEqual(cases.file_hash(run / "final_native.mp4"), old)
        self.assertTrue(self.kept_in_library(old), "the first final_native.mp4 is gone for good")

    def test_old_videos_are_copied_aside_when_the_library_cannot_take_them(self):
        import shutil
        from unittest import mock as umock
        from assetlib import library
        from vlogkit import pipeline as pl
        from vlogkit.config import Settings

        run = self.made(["video", "--yes"], ["finish", "--no-stt", "--no-upscale"])
        old = {name: (run / name).read_bytes() for name in ("final_native.mp4", "final_joe.mp4")}
        shutil.rmtree(self.env["ASSETS_DIR"])                  # cuts the library does not have
        with self.in_process(), umock.patch.object(library, "record_run", side_effect=OSError("disk trouble")), \
                umock.patch.object(pl, "say"):
            pl.step_finish(Settings.from_env(), pl.Run(run), captions="punch", stt=False, upscale=False)
        for name, data in old.items():
            (copy,) = (run / "replaced").glob(f"*-{name}")
            self.assertEqual(copy.read_bytes(), data, name)

    def test_videos_the_library_does_not_hold_are_copied_aside_even_when_it_reports_no_trouble(self):
        import shutil
        import sqlite3
        from videotests import cases

        def copies(folder: Path) -> set[str]:
            return {cases.file_hash(p) for p in (folder / "replaced").glob("*.mp4")}

        def held() -> set[str]:
            db = sqlite3.connect(Path(self.env["ASSETS_DIR"]) / "assets.db")
            try:
                return {sha for (sha,) in db.execute("SELECT sha256 FROM assets")}
            finally:
                db.close()

        run = self.made(["video", "--yes"], ["finish", "--no-stt", "--no-upscale"])
        # a repair under a name of its own is one the library keeps, so it needs no second copy
        (run / "retouch.json").write_text('{"snow": {"start": 0.5, "end": 29.0, "count": 30}}', encoding="utf-8")
        again = ("retouch", "--out", "muse_edit_b.mp4")
        self.assertEqual(self.cli(*again).returncode, 0)
        first = cases.file_hash(run / "muse_edit_b.mp4")
        (run / "retouch.json").write_text('{"snow": {"start": 0.5, "end": 29.0, "count": 90}}', encoding="utf-8")
        out = self.cli(*again)
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn(first, held() | copies(run))
        # a video of the person's own, where a repair is about to be written, is one the library does not know
        (run / "mine.mp4").write_bytes((run / "muse_raw.mp4").read_bytes() + b"edited by hand")
        mine = cases.file_hash(run / "mine.mp4")
        out = self.cli("retouch", "--out", "mine.mp4")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn(mine, copies(run))
        # nor is a run that is not in the runs folder
        other = Path(self.tmp.name) / f"elsewhere-{id(self)}"
        shutil.copytree(run, other)
        shutil.rmtree(other / "replaced")
        shutil.rmtree(self.env["ASSETS_DIR"])
        old = cases.file_hash(other / "final_native.mp4")
        out = self.cli("finish", "--run", str(other), "--captions", "punch", "--no-stt", "--no-upscale")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn(old, copies(other))

    def test_an_interrupted_finish_leaves_no_half_video_and_keeps_the_one_that_was_there(self):
        from unittest import mock as umock
        from vlogkit import media

        folder = Path(self.tmp.name) / f"cut-{id(self)}"
        folder.mkdir()
        ffmpeg("-f", "lavfi", "-i", "testsrc2=size=96x160:rate=12", "-t", "1", "-pix_fmt", "yuv420p", str(folder / "in.mp4"))
        (folder / "final_native.mp4").write_bytes(b"the cut that was there")

        def stopped(args, cwd=None):                           # Ctrl+C while ffmpeg is writing
            (Path(cwd) / args[-1]).write_bytes(b"half a video")
            raise KeyboardInterrupt

        with umock.patch.object(media, "run", stopped), self.assertRaises(KeyboardInterrupt):
            media.finalize(workdir=folder, video="in.mp4", out="final_native.mp4", upscale=False)
        self.assertEqual((folder / "final_native.mp4").read_bytes(), b"the cut that was there")
        self.assertEqual(sorted(p.name for p in folder.iterdir()), ["final_native.mp4", "in.mp4"])

        media.finalize(workdir=folder, video="in.mp4", out="final_native.mp4", upscale=False)     # and a whole one does
        self.assertGreater(media.probe(folder / "final_native.mp4")["duration"], 0.5)
        self.assertEqual(sorted(p.name for p in folder.iterdir()), ["final_native.mp4", "in.mp4"])

    def test_an_interrupted_download_leaves_no_half_render(self):
        from unittest import mock as umock
        from vlogkit import muse
        from vlogkit.config import Settings

        folder = Path(self.tmp.name) / f"download-{id(self)}"
        folder.mkdir()
        whole = Path.write_bytes

        def stopped(path, data):
            whole(path, data[:len(data) // 2])
            raise KeyboardInterrupt

        with self.in_process():
            done = {"unsigned_urls": [f"{self.base}/api/v1/videos/job0/content?index=0"]}
            with umock.patch.object(Path, "write_bytes", stopped), self.assertRaises(KeyboardInterrupt):
                muse.download(Settings.from_env(), done, folder / "muse_raw.mp4")
            self.assertEqual(list(folder.iterdir()), [])
            muse.download(Settings.from_env(), done, folder / "muse_raw.mp4")
        self.assertEqual((folder / "muse_raw.mp4").read_bytes(), self.video_bytes)
        self.assertEqual([p.name for p in folder.iterdir()], ["muse_raw.mp4"])

    def test_a_video_that_a_player_has_open_is_still_replaced(self):
        from unittest import mock as umock
        from vlogkit import media

        folder = Path(self.tmp.name) / f"locked-{id(self)}"
        folder.mkdir()
        dest = folder / "muse_edit.mp4"
        dest.write_bytes(b"old")
        # Windows refuses a rename over an open file, but usually lets it be written.
        with umock.patch.object(media.os, "replace", side_effect=PermissionError(13, "Access is denied")):
            with media.whole_file(dest) as part:
                part.write_bytes(b"new")
            self.assertEqual(dest.read_bytes(), b"new")
            self.assertEqual([p.name for p in folder.iterdir()], ["muse_edit.mp4"])
            # Nothing can be written either: say so, and keep the finished file.
            with umock.patch.object(media.shutil, "copy2", side_effect=PermissionError(13, "Access is denied")), \
                    self.assertRaises(SystemExit) as refused:
                with media.whole_file(dest) as part:
                    part.write_bytes(b"newer")
        self.assertIn(part.name, str(refused.exception))
        self.assertEqual((dest.read_bytes(), part.read_bytes()), (b"new", b"newer"))

    def submitted_but_not_collected(self) -> Path:
        from unittest import mock as umock
        from vlogkit import muse, pipeline as pl
        from vlogkit.config import Settings
        from vlogkit.http import ApiError

        run = self.made()
        with self.in_process(), umock.patch.object(muse, "wait", side_effect=ApiError("OpenRouter (Muse)", 0, "network error")), \
                umock.patch.object(pl, "say"), self.assertRaises(ApiError):
            pl.step_video(Settings.from_env(), pl.Run(run), audio_url=None, allow_native_voice=False, yes=True)
        return run

    def test_an_edit_made_before_a_render_is_collected_stays_newer_than_the_video(self):
        import time

        run = self.submitted_but_not_collected()
        time.sleep(0.05)
        (run / "video_prompt.txt").write_text("A prompt that was never sent.", encoding="utf-8")
        out = self.cli("video")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn("video_prompt.txt changed after this render was submitted", out.stdout)
        self.assertLess((run / "muse_raw.mp4").stat().st_mtime, (run / "video_prompt.txt").stat().st_mtime)

    def test_a_render_collected_without_edits_is_as_new_as_its_download(self):
        import time

        run = self.submitted_but_not_collected()
        time.sleep(0.05)
        (run / "final_native.mp4").write_bytes(b"cut from the render before this one")
        time.sleep(0.05)
        out = self.cli("video")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertNotIn("changed after", out.stdout)
        self.assertGreater((run / "muse_raw.mp4").stat().st_mtime, (run / "final_native.mp4").stat().st_mtime)

    def test_a_cut_made_while_a_render_waited_does_not_pass_for_a_cut_of_it(self):
        import time

        run = self.submitted_but_not_collected()
        time.sleep(0.05)
        (run / "final_native.mp4").write_bytes(b"cut from the render before this one")
        time.sleep(1.2)
        (run / "video_prompt.txt").write_text("A prompt that was never sent.", encoding="utf-8")
        out = self.cli("video")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        made = (run / "muse_raw.mp4").stat().st_mtime
        self.assertLess((run / "final_native.mp4").stat().st_mtime, made)
        self.assertLess(made, (run / "video_prompt.txt").stat().st_mtime)

    def made(self, *extra: list) -> Path:
        for step in (["plan", "--face", str(self.face), "--sample"], ["voice", "--no-claude"], ["direct", "--no-claude"],
                     *extra):
            self.assertEqual(self.cli(*step).returncode, 0)
        return self.latest_run()

    def test_a_submit_that_got_no_answer_is_warned_about_before_paying_again(self):
        self.made()
        self.state.lose_reply = True
        out = self.cli("video", "--yes")
        self.assertEqual(out.returncode, 1, out.stdout + out.stderr)
        self.assertIn("may have been accepted and billed", out.stdout)
        self.state.lose_reply = False
        self.state.refuse_credits = True                              # turned away: says nothing about the first
        self.assertEqual(self.cli("video", "--yes").returncode, 4)
        self.state.refuse_credits = False
        refused = self.cli("video")                                   # asks, with nobody there to answer
        self.assertIn("may have been accepted and billed", refused.stdout + refused.stderr)
        self.assertEqual(len(self.state.video_payloads), 1)
        self.assertEqual(self.cli("video", "--yes").returncode, 0)
        self.assertNotIn("accepted and billed", self.cli("video").stderr)      # answered since: no warning left

    def test_an_accepted_job_is_offered_for_collection_instead_of_a_new_episode(self):
        self.state.video_for = lambda seconds: b"<html>bad gateway</html>"    # done, but what comes is no video
        out = self.cli("run", "--face", str(self.face), "--sample", "--no-claude", "--yes")
        self.assertEqual(out.returncode, 1, out.stdout + out.stderr)
        self.assertIn("accepted and is not lost", out.stdout)
        run = self.latest_run()
        self.assertTrue((run / "video.job.json").is_file())
        self.assertFalse((run / "muse_raw.mp4").exists())
        again = self.cli("run", "--face", str(self.face), "--sample", "--no-claude", "--yes")
        self.assertNotEqual(again.returncode, 0)
        self.assertIn("waiting to be collected", again.stderr)
        self.assertEqual((len(self.state.video_payloads), len(list(self.runs.glob("*")))), (1, 1))
        self.state.video_for = None
        self.assertEqual(self.cli("video").returncode, 0)
        self.assertEqual((len(self.state.video_payloads), (run / "muse_raw.mp4").read_bytes()), (1, self.video_bytes))

    def test_a_submit_that_never_left_this_computer_is_not_called_possibly_billed(self):
        from vlogkit import http

        with self.assertRaises(http.ApiError) as caught:
            http.call("Nowhere", "POST", "http://127.0.0.1:9/api/v1/videos", headers={}, tries=1, json={})
        self.assertTrue(caught.exception.never_sent)

    def test_a_render_another_window_is_waiting_for_is_mentioned_and_a_killed_window_is_not_believed(self):
        import vlog
        from vlogkit import config

        job = self.runs / "20261224-000000-busy" / "video.job.json"
        job.parent.mkdir(parents=True)
        job.write_text("{}", encoding="utf-8")
        before, config.RUNS_DIR = config.RUNS_DIR, self.runs
        self.addCleanup(setattr, config, "RUNS_DIR", before)
        self.assertIn("waiting to be collected", vlog.waiting_render())
        self.assertEqual(vlog.unsettled_elsewhere(), "")
        busy = job.with_name("video.collecting")
        window = subprocess.Popen(                                     # another window, waiting for the job
            [sys.executable, "-c", "import sys, time; from pathlib import Path; from vlogkit import muse; "
             "lock = muse.hold(Path(sys.argv[1])); print('held', flush=True); time.sleep(120)", str(busy)],
            cwd=ROOT, stdout=subprocess.PIPE, text=True,
        )
        self.addCleanup(window.stdout.close)
        self.addCleanup(window.wait)
        self.addCleanup(window.kill)
        self.assertEqual(window.stdout.readline().strip(), "held")
        self.assertEqual(vlog.waiting_render(), "")
        self.assertIn("Another window is still waiting", vlog.unsettled_elsewhere())
        window.kill()                                                  # closed, with no chance to tidy up
        window.wait()
        self.assertTrue(busy.is_file())
        self.assertIn("waiting to be collected", vlog.waiting_render())

    def test_an_unanswered_probe_is_mentioned_before_a_new_episode_is_bought(self):
        import vlog
        from vlogkit import config

        folder = self.runs / "20261224-000000-lost"
        folder.mkdir(parents=True)
        (folder / "probe.unanswered.json").write_text("{}", encoding="utf-8")
        before, config.RUNS_DIR = config.RUNS_DIR, self.runs
        self.addCleanup(setattr, config, "RUNS_DIR", before)
        self.assertIn("20261224-000000-lost got no answer", vlog.unsettled_elsewhere())

    def test_the_terminal_warns_of_an_old_prompt_before_buying_it(self):
        run = self.made()
        plan = json.loads((run / "plan.json").read_text(encoding="utf-8"))
        plan["lines"][0]["text"] = "Entirely new opening words for this one."
        (run / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
        out = self.cli("video")
        self.assertIn("Note: The voice was recorded before the script changed", out.stdout + out.stderr)
        self.assertEqual(self.state.video_payloads, [])

    def test_a_script_edited_while_a_render_waited_is_still_recorded_for_it(self):
        run = self.submitted_but_not_collected()
        sent = json.loads((run / "plan.json").read_text(encoding="utf-8"))
        time.sleep(0.05)
        (run / "plan.json").write_text(json.dumps({**sent, "title": "Edited afterwards"}), encoding="utf-8")
        self.assertEqual(self.cli("video").returncode, 0)
        with self.in_process():
            from assetlib import library

            sha = hashlib.sha256((run / "muse_raw.mp4").read_bytes()).hexdigest()
            kept = library.get(sha)
            self.assertEqual(kept["recipe"]["plan"], sent)
            self.assertEqual(library.can_start_from(kept), (True, True))

    def test_collecting_a_render_keeps_the_one_it_replaces(self):
        run = self.submitted_but_not_collected()
        (run / "muse_raw.mp4").write_bytes(b"the render before, never kept by any library")
        out = self.cli("video")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertEqual((run / "muse_raw.mp4").read_bytes(), self.video_bytes)
        kept = [p.read_bytes() for p in (run / "replaced").glob("*-muse_raw.mp4")]
        self.assertEqual(kept, [b"the render before, never kept by any library"])

    def test_a_script_with_other_lines_than_the_voice_track_is_not_directed_or_probed(self):
        import json

        run = self.made()
        plan = json.loads((run / "plan.json").read_text(encoding="utf-8"))
        prompt = (run / "video_prompt.txt").read_bytes()
        for what, lines in (("one removed", plan["lines"][1:]),
                            ("one added", plan["lines"] + [{"id": 99, "text": "One more thing."}]),
                            ("two swapped", [plan["lines"][1], plan["lines"][0], *plan["lines"][2:]])):
            (run / "plan.json").write_text(json.dumps({**plan, "lines": lines}), encoding="utf-8")
            for step in (["direct", "--no-claude"], ["probe", "--yes"]):
                out = self.cli(*step)
                self.assertNotEqual(out.returncode, 0, f"{what}: {step} {out.stdout}")
                self.assertIn("Run the `voice` step again", out.stderr, f"{what}: {step}")
                self.assertNotIn("Traceback", out.stderr, f"{what}: {step}\n{out.stderr}")
        self.assertEqual(self.state.video_payloads, [])
        self.assertEqual((run / "video_prompt.txt").read_bytes(), prompt)
        for step in (["voice", "--no-claude"], ["direct", "--no-claude"]):
            self.assertEqual(self.cli(*step).returncode, 0)

    def test_two_runs_made_within_one_second_get_folders_of_their_own(self):
        from datetime import datetime
        from unittest import mock as umock
        from vlogkit import pipeline as pl

        root = Path(self.tmp.name) / f"same-second-{id(self)}"
        with umock.patch.object(pl, "datetime") as clock:
            clock.now.return_value = datetime(2026, 1, 2, 3, 4, 5)
            made = [pl.Run.create("custom", root).dir for _ in range(3)]
        self.assertEqual([p.name for p in made],
                         ["20260102-030405-custom", "20260102-030405-custom-2", "20260102-030405-custom-3"])
        self.assertTrue(all((p / "lines").is_dir() for p in made))

    def test_a_render_that_was_to_be_collected_is_never_bought_again_unasked(self):
        from unittest import mock as umock
        from vlogkit import pipeline as pl
        from vlogkit.config import Settings

        run = self.submitted_but_not_collected()
        generate = pl._generate

        def collected_elsewhere(*args, **kwargs):              # between the look and the step
            (run / "video.job.json").unlink()
            return generate(*args, **kwargs)

        with self.in_process(), umock.patch.object(pl, "_generate", collected_elsewhere), \
                umock.patch.object(pl, "say"), self.assertRaises(SystemExit) as stopped:
            pl.step_video(Settings.from_env(), pl.Run(run), audio_url=None, allow_native_voice=False, yes=True)
        self.assertIn("Nothing new was bought", str(stopped.exception))
        self.assertEqual(len(self.state.video_payloads), 1)

    def test_a_price_above_the_one_agreed_to_is_refused_before_submitting(self):
        run = self.made()
        self.state.price = "0.20"                              # it was $0.08 when the price was shown
        for step, agreed, now in (("probe", "0.32", "$0.80"), ("video", "2.40", "$6.00")):
            out = self.cli(step, "--yes", "--max-usd", agreed)
            self.assertNotEqual(out.returncode, 0, out.stdout)
            self.assertIn(now, out.stdout + out.stderr)
            self.assertIn("nothing was submitted", out.stderr)
        self.assertEqual(self.state.video_payloads, [])
        self.assertFalse((run / "video.job.json").exists())
        for text in ("nan", "-1", "lots"):
            self.assertEqual(self.cli("video", "--yes", "--max-usd", text).returncode, 2, text)
        out = self.cli("video", "--yes", "--max-usd", "6.00")          # exactly the price is allowed
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn("billed $6.0", out.stdout)                        # the stand-in bills what it quotes
        self.assertEqual(len(self.state.video_payloads), 1)

    def test_a_missing_or_odd_plan_gets_a_plain_message_and_buys_nothing(self):
        import json

        run = self.made(["video", "--yes"])
        plan = json.loads((run / "plan.json").read_text(encoding="utf-8"))
        odd = {
            "missing": None,
            "not JSON": "{ lines:",
            "a list": "[]",
            "lines as strings": json.dumps({**plan, "lines": ["Look at the snow."]}),
            "a line without text": json.dumps({**plan, "lines": [{"id": 1}]}),
            "a pause that is a word": json.dumps({**plan, "lines": [{**plan["lines"][0], "pause_after": "long"}]}),
            "a caption that is a string": json.dumps({**plan, "captions": ["CUT."]}),
            "a pause that is not a number": json.dumps(
                {**plan, "lines": [{**plan["lines"][0], "pause_after": float("nan")}]}),
        }
        steps = (["voice", "--no-claude"], ["direct", "--no-claude"], ["probe", "--yes"], ["video", "--yes"],
                 ["finish", "--no-stt"], ["critique"])
        chats = len(self.state.chat)
        for what, text in odd.items():
            if text is None:
                (run / "plan.json").unlink()
            else:
                (run / "plan.json").write_text(text, encoding="utf-8")
            for step in (steps if what == "missing" else steps[:1] + steps[3:4]):
                out = self.cli(*step)
                self.assertNotEqual(out.returncode, 0, f"{what}: {step} {out.stdout}")
                self.assertIn("plan.json", out.stderr, f"{what}: {step}")
                self.assertNotIn("Traceback", out.stderr, f"{what}: {step}\n{out.stderr}")
        self.assertEqual(len(self.state.video_payloads), 1)
        self.assertEqual(len(self.state.chat), chats)

        # A plan the steps can read is used as written, with what is optional filled in.
        bare = {key: plan[key] for key in ("title", "cast_lock", "setting", "sfx")}
        bare["lines"] = [{"id": line["id"], "text": line["text"]} for line in plan["lines"]]
        (run / "plan.json").write_bytes(b"\xef\xbb\xbf" + json.dumps(bare).encode())      # as Notepad saves it
        for step in (["voice", "--no-claude"], ["direct", "--no-claude"], ["finish", "--no-stt", "--no-upscale"]):
            out = self.cli(*step)
            self.assertEqual(out.returncode, 0, out.stdout + out.stderr)

    def test_a_plan_file_of_the_wrong_shape_is_refused_at_the_start(self):
        import json
        from vlogkit import playbook as pb

        path = Path(self.tmp.name) / f"odd-{id(self)}.json"
        no_setting = pb.sample_plan()
        del no_setting["setting"]
        for plan, said in (({"lines": ["one"]}, "line 1"), (no_setting, "setting")):
            path.write_text(json.dumps(plan), encoding="utf-8")
            out = self.cli("plan", "--face", str(self.face), "--plan-file", str(path))
            self.assertNotEqual(out.returncode, 0)
            self.assertIn(said, out.stderr)
            self.assertNotIn("Traceback", out.stderr)

    def test_step_messages_read_well_on_the_page_too(self):
        self.made()
        probe = self.cli("probe", "--yes")
        video = self.cli("video", "--yes")
        finish = self.cli("finish", "--no-stt", "--no-upscale")
        for out in (probe, video, finish):
            self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        said = probe.stdout + video.stdout + finish.stdout
        for noise in ("[--yes]", "`video` step", "Listening for word timing"):
            self.assertNotIn(noise, said)
        self.assertIn("billed $0.32", probe.stdout)
        self.assertIn("billed $2.4", video.stdout)

    def test_keys_are_only_sent_to_allowed_origins(self):
        env = {**self.env, "OPENROUTER_API_ORIGIN": "https://openrouter.evil.example.com"}
        out = self.cli("estimate", env=env)
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("not an allowed origin", out.stdout + out.stderr)


if __name__ == "__main__":
    unittest.main()

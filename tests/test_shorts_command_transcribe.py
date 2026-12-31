"""`shorts.py transcribe`, with a stand-in for faster-whisper and generated tones for sound: no model is downloaded
and no real voice is used."""
from __future__ import annotations

import contextlib
import hashlib
import http.client
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from shorts import models
from shorts.cli import main
from shorts.speech import stt
from shorts_media import ffmpeg, make_video

try:
    import numpy  # noqa: F401  (imported here: patching sys.modules would drop a first import made inside a test)
    HAVE = shutil.which("ffmpeg") is not None
except ImportError:
    HAVE = False


class Whisper:
    """Stands in for faster_whisper.WhisperModel: "hears" `words`, and keeps what it was asked."""

    def __init__(self, *words, fails: Exception | None = None):
        self.words, self.fails = words, fails
        self.loaded, self.asked = [], []

    def __call__(self, path, **options):
        self.loaded.append((path, options))
        return self

    def transcribe(self, sound, **options):
        self.asked.append((len(sound), options))

        def segments():
            if self.fails:
                raise self.fails
            yield SimpleNamespace(words=[SimpleNamespace(word=w, start=a, end=b, probability=p)
                                         for w, a, b, p in self.words])
        return segments(), None


HELLO = ((" Hello", 0.2, 0.5, 0.9), (" there,", 0.5, 0.9, 0.95), (" big", 1.0, 1.3, 0.9),
         (" world.", 1.3, 1.8, 0.9))


@unittest.skipUnless(HAVE, "needs ffmpeg and numpy")
class Transcribe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.folder = Path(cls.tmp.name).resolve()
        cls.video = make_video(cls.folder / "talk.mp4", size="270x480", seconds=2, fps=10)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def whisper(self, *words, **kwargs) -> Whisper:
        fake = Whisper(*(words or HELLO), **kwargs)
        for patch in (mock.patch.dict(sys.modules, {"faster_whisper": SimpleNamespace(WhisperModel=fake)}),
                      mock.patch.object(models, "fetch_folder", lambda name: self.folder / name)):
            patch.start()
            self.addCleanup(patch.stop)
        return fake

    def run_cli(self, *args) -> tuple[int, str]:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = main(["transcribe", *map(str, args)])
        return code, out.getvalue()

    def script(self, text: str) -> Path:
        path = self.folder / f"{self.id().rsplit('.', 1)[-1]}.txt"
        path.write_text(text, encoding="utf-8")
        return path

    def test_words_with_times(self):
        fake = self.whisper()
        heard = stt.transcribe(self.video)
        self.assertEqual([(w.text, w.start, w.end) for w in heard.words],
                         [("Hello", 0.2, 0.5), ("there,", 0.5, 0.9), ("big", 1.0, 1.3), ("world.", 1.3, 1.8)])
        self.assertEqual(heard.warnings, ())
        self.assertAlmostEqual(heard.duration, 2.0, delta=0.1)
        self.assertEqual(fake.loaded[0][0], str(self.folder / "whisper-tiny.en"))
        samples, options = fake.asked[0]
        self.assertAlmostEqual(samples, 32000, delta=1600)      # 2 s at 16 kHz
        self.assertEqual((options["language"], options["word_timestamps"], options["vad_filter"]), ("en", True, True))

    def test_command_writes_json(self):
        fake = self.whisper()
        target = self.folder / "out" / "words.json"
        code, said = self.run_cli(self.video, "-o", target, "--model", "base.en")
        self.assertEqual(code, 0, said)
        self.assertIn("4 words, read as English by faster-whisper base.en", said)
        written = json.loads(target.read_text(encoding="utf-8"))
        self.assertEqual(written["status"], "ok")
        self.assertIsNone(written["matched"])
        self.assertEqual(written["words"][0], {"word": "Hello", "start": 0.2, "end": 0.5, "probability": 0.9})
        self.assertTrue(fake.loaded[0][0].endswith("whisper-base.en"))

    def test_times_are_kept_inside_the_sound(self):
        self.whisper((" late", 1.9, 9.0, 0.9))
        word = stt.transcribe(self.video).words[0]
        self.assertLessEqual(word.end, 2.1)

    def test_unsure_words_warn(self):
        self.whisper((" mumble", 0.1, 0.5, 0.2))
        code, said = self.run_cli(self.video, "--json")
        self.assertEqual(code, 0, said)
        self.assertEqual(json.loads(said)["status"], "warn")
        self.assertIn("unsure", json.loads(said)["warnings"][0])

    def test_nothing_heard_is_not_a_success(self):
        fake = self.whisper((" ", 0.1, 0.2, 0.9))
        target = self.folder / "none.json"
        code, said = self.run_cli(self.video, "-o", target)
        self.assertEqual(code, 1, said)
        self.assertIn("no_speech", said)
        self.assertFalse(target.exists())
        self.assertEqual(len(fake.asked), 1)

    def test_a_silent_file_is_not_given_to_the_model(self):
        fake = self.whisper()
        quiet = make_video(self.folder / "quiet.mp4", size="270x480", seconds=1, fps=10, sound="anullsrc=r=48000")
        code, said = self.run_cli(quiet)
        self.assertEqual(code, 1, said)
        self.assertIn("no words were heard", said)
        self.assertEqual(fake.asked, [])

    def test_without_the_package_it_is_skipped(self):
        target = self.folder / "skipped.json"
        with mock.patch.dict(sys.modules, {"faster_whisper": None}):
            code, said = self.run_cli(self.video, "-o", target)
        self.assertEqual(code, 1, said)
        self.assertTrue(said.startswith("skipped: speech to text needs faster-whisper"), said)
        self.assertFalse(target.exists())

    def test_without_the_model_it_is_skipped(self):
        fake = Whisper(*HELLO)
        with mock.patch.dict(sys.modules, {"faster_whisper": SimpleNamespace(WhisperModel=fake)}), \
                mock.patch.dict(os.environ, {"SHORTS_MODELS": str(self.folder / "empty"), "SHORTS_OFFLINE": "1"}):
            code, said = self.run_cli(self.video, "--json")
        self.assertEqual(code, 1, said)
        self.assertEqual(json.loads(said)["status"], "skipped")
        self.assertIn("not downloaded", json.loads(said)["reason"])
        self.assertEqual(fake.loaded, [])

    def test_a_model_that_cannot_run_is_skipped(self):
        self.whisper(fails=MemoryError("too big"))
        code, said = self.run_cli(self.video)
        self.assertEqual(code, 1, said)
        self.assertIn("skipped: faster-whisper cannot run", said)

    def test_bad_inputs_are_errors(self):
        fake = self.whisper()
        junk = self.folder / "junk.mp4"
        junk.write_bytes(b"not a video")
        empty = self.folder / "empty.wav"
        empty.write_bytes(b"")
        mute = make_video(self.folder / "mute.mp4", size="270x480", seconds=1, fps=10, sound=None)
        for path in (junk, empty, mute, self.folder / "missing.mp4"):
            code, said = self.run_cli(path)
            self.assertEqual(code, 2, f"{path.name}: {said}")
            self.assertTrue(said.startswith("error:"), said)
        self.assertEqual(fake.asked, [])

    def test_times_count_from_the_start_of_the_file(self):
        fake = self.whisper()
        late = self.folder / "late.mp4"
        ffmpeg("-f", "lavfi", "-i", "color=c=gray:size=270x480:rate=10:duration=3", "-itsoffset", "1", "-f", "lavfi",
               "-i", "sine=frequency=440:duration=2", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt",
               "yuv420p", "-c:a", "aac", str(late))
        heard = stt.transcribe(late)
        self.assertAlmostEqual(heard.duration, 3.0, delta=0.15)       # 1 s before the sound starts, then 2 s of it
        self.assertAlmostEqual(fake.asked[0][0], 48000, delta=2400)
        self.assertEqual(heard.warnings, ())

    def test_a_cut_off_file_warns(self):
        self.whisper()
        whole = self.folder / "whole.m4a"
        ffmpeg("-f", "lavfi", "-i", "sine=frequency=440:duration=4", "-c:a", "aac", "-movflags", "+faststart",
               str(whole))
        cut = self.folder / "cut.m4a"
        cut.write_bytes(whole.read_bytes()[:whole.stat().st_size // 2])
        heard = stt.transcribe(cut)
        self.assertTrue(heard.warnings)
        self.assertRegex(" ".join(heard.warnings), "decoding errors|could be read")

    def test_the_output_never_overwrites_an_input(self):
        self.whisper()
        script = self.script("Hello there, big world.")
        before = self.video.read_bytes()
        for target in (self.video, script):
            code, said = self.run_cli(self.video, "--script", script, "-o", target)
            self.assertEqual(code, 2, said)
        self.assertEqual(self.video.read_bytes(), before)
        self.assertEqual(script.read_text(encoding="utf-8"), "Hello there, big world.")

    def test_every_failure_prints_the_same_fields(self):
        def failure(expected, *args):
            code, said = self.run_cli(*args, "--json")
            result = json.loads(said)
            self.assertEqual((code, result["status"]), expected, said)
            self.assertEqual(sorted(result), ["reason", "source", "status", "words"])
            self.assertEqual(result["words"], [])

        self.whisper()
        failure((1, "mismatch"), self.video, "--script", self.script("Subscribe for more cooking tips every day"))
        failure((2, "error"), self.folder / "missing.mp4")
        with mock.patch.dict(sys.modules, {"faster_whisper": None}):
            failure((1, "skipped"), self.video)
        self.whisper((" ", 0.1, 0.2, 0.9))
        failure((1, "no_speech"), self.video)

    def test_script_words_take_the_times_heard(self):
        self.whisper((" hello", 0.2, 0.5, 0.9), (" bear", 0.5, 0.9, 0.9), (" big", 1.0, 1.3, 0.9),
                     (" world", 1.3, 1.8, 0.9))
        script = self.script("[laughs] Hello THERE,\nbig world!\n")
        code, said = self.run_cli(self.video, "--script", script, "--json")
        self.assertEqual(code, 0, said)
        result = json.loads(said)
        self.assertEqual([w["word"] for w in result["words"]], ["Hello", "THERE,", "big", "world!"])
        self.assertEqual([w["heard"] for w in result["words"]], [True, False, True, True])
        self.assertEqual((result["words"][1]["start"], result["words"][1]["end"]), (0.5, 1.0))
        self.assertEqual(result["matched"], 0.75)
        self.assertEqual(result["status"], "warn")
        self.assertIn("1 of 4 script words were not matched", " ".join(result["warnings"]))
        self.assertIn("not matched to the script", " ".join(result["warnings"]))
        code, said = self.run_cli(self.video, "--script", script)
        self.assertIn("THERE,   (not matched: time guessed)", said)
        self.assertIn("75% of the script matched", said)

    def test_the_wrong_script_gets_no_times(self):
        self.whisper()
        target = self.folder / "wrong.json"
        code, said = self.run_cli(self.video, "--script", self.script("Subscribe for more cooking tips every day"),
                                  "-o", target)
        self.assertEqual(code, 1, said)
        self.assertIn("mismatch: only 0%", said)
        self.assertFalse(target.exists())

    def test_a_short_script_is_not_found_in_long_unrelated_speech(self):
        said = ("so the other day I was at the store and this guy is like the worst and you know it is one of "
                "those things").split()
        heard = stt.Transcript(tuple(stt.Word(w, i * 0.5, i * 0.5 + 0.4) for i, w in enumerate(said)), 20.0, "tiny.en")
        lined = stt.align(heard, "This is the best one")
        self.assertEqual(lined.words, ())
        self.assertGreaterEqual(lined.matched, stt.MIN_MATCH)
        self.assertIn("scattered", lined.mismatch)
        self.whisper(*((f" {w}", i * 0.08, i * 0.08 + 0.05, 0.9) for i, w in enumerate(said)))
        target = self.folder / "scattered.json"
        code, printed = self.run_cli(self.video, "--script", self.script("This is the best one"), "-o", target)
        self.assertEqual(code, 1, printed)
        self.assertIn("scattered", printed)
        self.assertFalse(target.exists())

    def test_a_script_inside_a_longer_recording_is_still_found(self):
        said = "um okay here we go hello there big world thanks for watching see you".split()
        heard = stt.Transcript(tuple(stt.Word(w, i * 0.5, i * 0.5 + 0.4) for i, w in enumerate(said)), 10.0, "tiny.en")
        self.assertEqual([w.start for w in stt.align(heard, "Hello there, big world.").words], [2.5, 3.0, 3.5, 4.0])

    def test_hyphenated_words_match_however_they_are_split(self):
        def heard(*texts):
            return stt.Transcript(tuple(stt.Word(t, float(i), i + 0.8) for i, t in enumerate(texts)), 10.0, "tiny.en")

        for script, texts in (("A well-known trick.", ("A", "well", "-known", "trick.")),
                              ("A well-known trick.", ("A", "well", "known", "trick.")),
                              ("A well-known trick.", ("A", "wellknown", "trick.")),
                              ("A well known trick.", ("A", "well", "-known", "trick.")),
                              ("A well known trick.", ("A", "well-known", "trick.")),
                              ("A wellknown trick.", ("A", "well", "-known", "trick.")),
                              ("A well\u2014known trick.", ("A", "well", "known", "trick."))):
            with self.subTest(script=script, texts=texts):
                lined = stt.align(heard(*texts), script)
                self.assertEqual([w.text for w in lined.words], script.split())
                self.assertTrue(all(w.heard for w in lined.words))
                self.assertEqual((lined.matched, lined.warnings), (1.0, ()))
        word = stt.align(heard("A", "well", "-known", "trick."), "A well-known trick.").words[1]
        self.assertEqual((word.start, word.end), (1.0, 2.8))

    def test_a_cue_in_brackets_is_never_a_word(self):
        heard = stt.Transcript(tuple(stt.Word(t, float(i), i + 0.8)
                                     for i, t in enumerate(("hello", "there", "my", "friend"))), 10.0, "tiny.en")
        for cue in ("[off-screen]", "[sotto-voce]", "[off-screen voice]", "[beat 2]", "[a very long stage direction]",
                    "[", "]"):
            with self.subTest(cue=cue):
                lined = stt.align(heard, f"Hello there {cue} my friend")
                self.assertEqual([w.text for w in lined.words], ["Hello", "there", "my", "friend"])
                self.assertEqual((lined.matched, lined.warnings), (1.0, ()))

    def test_a_piece_heard_with_a_hyphen_keeps_its_own_time(self):
        heard = stt.Transcript((stt.Word("went", 1.0, 1.3), stt.Word("-and", 4.0, 4.3),
                                stt.Word("stopped", 4.3, 4.8)), 10.0, "tiny.en")
        lined = stt.align(heard, "went and stopped")
        self.assertEqual([(w.start, w.end) for w in lined.words], [(1.0, 1.3), (4.0, 4.3), (4.3, 4.8)])

    def test_script_words_that_cannot_be_matched_are_named(self):
        self.whisper()
        lined = stt.align(stt.transcribe(self.video), "Hello there, big world \u043f\u0440\u0438\u0432\u0435\u0442 -")
        self.assertEqual(len(lined.words), 4)
        self.assertIn("\u043f\u0440\u0438\u0432\u0435\u0442", " ".join(lined.warnings))

    def test_a_script_without_words_is_an_error(self):
        self.whisper()
        code, said = self.run_cli(self.video, "--script", self.script("[sighs]\n"))
        self.assertEqual(code, 2, said)


class Pins(unittest.TestCase):
    """The model folders in shorts/models.py."""

    def test_pinned_and_free_to_use(self):
        self.assertEqual(sorted(models.FOLDERS), sorted(f"whisper-{size}" for size in stt.SIZES))
        for name, model in models.FOLDERS.items():
            self.assertRegex(model.revision, "^[0-9a-f]{40}$", name)
            self.assertEqual(model.license, "MIT")
            self.assertEqual([f for f, _, _ in model.files],
                             ["model.bin", "config.json", "tokenizer.json", "vocabulary.txt"])
            self.assertRegex(model.files[0][1], "^[0-9a-f]{64}$", name)

    def test_only_the_pinned_files_are_used(self):
        big, small = b"weights", b"{}\n"
        blob = hashlib.sha1(b"blob %d\0" % len(small) + small).hexdigest()
        pinned = models.Folder("tiny-test", "someone/tiny", "a" * 40,
                               (("model.bin", hashlib.sha256(big).hexdigest(), len(big)),
                                ("config.json", blob, len(small))), "MIT", "a test")
        asked = []

        def urlopen(request, timeout):
            asked.append(request.full_url)
            return io.BytesIO(served[request.full_url.rsplit("/", 1)[-1]])

        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(models.FOLDERS, {"tiny-test": pinned}), \
                mock.patch.dict(os.environ, {"SHORTS_MODELS": tmp}), \
                mock.patch("urllib.request.urlopen", urlopen), mock.patch("time.sleep"):
            os.environ.pop("SHORTS_OFFLINE", None)
            served = {"model.bin": big, "config.json": b"changed"}
            with self.assertRaises(models.ModelUnavailable):
                models.fetch_folder("tiny-test")
            self.assertFalse(models.have_folder("tiny-test"))
            self.assertEqual(sorted(os.listdir(Path(tmp) / "tiny-test")), ["model.bin"])
            served["config.json"] = small
            folder = models.fetch_folder("tiny-test")
            self.assertEqual((folder / "config.json").read_bytes(), small)
            self.assertTrue(models.have_folder("tiny-test"))
            self.assertEqual(asked[-1], f"https://huggingface.co/someone/tiny/resolve/{'a' * 40}/config.json")
            count = len(asked)
            models.fetch_folder("tiny-test")
            self.assertEqual(len(asked), count)
            (folder / "model.bin").write_bytes(b"swapped")
            os.environ["SHORTS_OFFLINE"] = "1"
            with self.assertRaises(models.ModelUnavailable):
                models.fetch_folder("tiny-test")

    def test_a_download_cut_short_is_tried_again(self):
        whole = b"weights"
        pinned = models.Folder("tiny-test", "someone/tiny", "a" * 40,
                               (("model.bin", hashlib.sha256(whole).hexdigest(), len(whole)),), "MIT", "a test")

        class Broken(io.BytesIO):
            def read(self, *_):
                raise http.client.IncompleteRead(b"wei")

        for first in (lambda: io.BytesIO(whole[:3]), Broken):
            answers = [first(), io.BytesIO(whole)]
            with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(models.FOLDERS, {"tiny-test": pinned}), \
                    mock.patch.dict(os.environ, {"SHORTS_MODELS": tmp}), mock.patch("time.sleep"), \
                    mock.patch("urllib.request.urlopen", lambda request, timeout: answers.pop(0)):
                os.environ.pop("SHORTS_OFFLINE", None)
                self.assertEqual((models.fetch_folder("tiny-test") / "model.bin").read_bytes(), whole)
                self.assertEqual(answers, [])
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(models.FOLDERS, {"tiny-test": pinned}), \
                mock.patch.dict(os.environ, {"SHORTS_MODELS": tmp}), mock.patch("time.sleep"), \
                mock.patch("urllib.request.urlopen", lambda request, timeout: Broken()):
            os.environ.pop("SHORTS_OFFLINE", None)
            with self.assertRaisesRegex(models.ModelUnavailable, "could not download"):
                models.fetch_folder("tiny-test", tries=2)
            self.assertEqual(os.listdir(Path(tmp) / "tiny-test"), [])

    def test_the_models_command_lists_them(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(main(["models"]), 0)
        for name in models.FOLDERS:
            self.assertIn(name, out.getvalue())


if __name__ == "__main__":
    unittest.main()

"""`shorts.py say` and shorts/speech/tts.py. Offline: the tone stand-in, and a stand-in for the ptts package."""
import contextlib
import io
import json
import os
import sys
import tempfile
import types
import unittest
import wave
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from shorts import cli
from shorts.commands.make import load_assets
from shorts.media import Media
from shorts.speech import tts
from shorts.timeline import Clip, Timeline


def run(*args: str) -> tuple[int, str]:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = cli.main(["say", *args])
    return code, out.getvalue()


def seconds(path: Path) -> float:
    with wave.open(str(path)) as sound:
        return sound.getnframes() / sound.getframerate()


def fake_ptts(synth=None, voices=("default", "second"), broken: str = ""):
    """A module with the parts of ptts 0.10 that are used, and what was asked of it."""
    module, asked = types.ModuleType("ptts"), {"loads": [], "said": []}

    class TTS:
        sample_rate = 24000

        def __init__(self, model=None, *, lang):
            asked["loads"].append((model, lang, os.environ.get("HF_HUB_OFFLINE")))
            if broken:
                raise RuntimeError(broken)
            self.voices = list(voices)

        def synth(self, text, *, voice=None):
            asked["said"].append((text, voice))
            if synth:
                return synth(text)
            return np.full(12000 * len(text.split()), 0.5, np.float32)      # half a second a word

    module.TTS = TTS
    return module, asked


class Folder(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.tmp = Path(temporary.name).resolve()
        self.out = self.tmp / "narration"

    def manifest(self) -> dict:
        return json.loads((self.out / "lines.json").read_text(encoding="utf-8"))

    def files(self) -> list[str]:
        return sorted(path.name for path in self.out.iterdir()) if self.out.is_dir() else []

    def ptts(self, **options) -> dict:
        module, asked = fake_ptts(**options)
        patch = mock.patch.dict(sys.modules, {"ptts": module})
        patch.start()
        self.addCleanup(patch.stop)
        return asked


class ToneTest(Folder):
    def test_each_line_is_a_file_with_its_measured_length_and_start(self):
        code, printed = run("One two.", "Three four five six.", "--engine", "tone", "--gap", "0.5", "-o", str(self.out))
        self.assertEqual(code, 0, printed)
        self.assertIn("not speech", printed)
        record = self.manifest()
        self.assertFalse(record["speech"])
        self.assertFalse(record["ai_generated"])
        self.assertIsNone(record["model"])
        first, second = record["lines"]
        for line in (first, second):
            self.assertAlmostEqual(Media(self.out / line["file"]).duration, line["duration"], places=2)
        self.assertAlmostEqual(first["duration"], 0.6, places=3)
        self.assertAlmostEqual(second["duration"], 1.2, places=3)
        self.assertEqual(first["start"], 0.0)
        self.assertAlmostEqual(second["start"], 1.1, places=3)
        self.assertAlmostEqual(record["duration"], 2.3, places=3)

    def test_the_lines_go_on_a_timeline_as_voice_tracks(self):
        spoken = tts.speak(["One two.", "Three."], self.out, tts.backend("tone"))
        picture = self.tmp / "picture.png"
        picture.write_bytes(b"x")
        timeline = Timeline([Clip(str(picture), 0.0, 3.0)])
        spoken.add_to(timeline, at=1.0)
        self.assertEqual(timeline.validate(), [])
        self.assertEqual([(t.role, t.start, t.duration) for t in timeline.tracks],
                         [("voice", 1.0, 0.6), ("voice", 1.85, 0.3)])
        self.assertNotIn("ai_generated", timeline.meta)        # beeps say nothing about the rest

    def test_an_ai_voice_marks_the_timeline_ai_made(self):
        self.ptts()
        spoken = tts.speak(["Hello."], self.out, tts.backend("phonon"))
        for meta in ({}, {"ai_generated": False}):
            timeline = Timeline([], meta=meta)
            spoken.add_to(timeline)
            self.assertIs(timeline.meta["ai_generated"], True, meta)

    def test_a_file_of_lines_leaves_out_the_empty_ones(self):
        script = self.tmp / "script.txt"
        script.write_text("\ufeffOne.\n\n   \nTwo   three.\n", encoding="utf-8")
        code, printed = run("--file", str(script), "--engine", "tone", "-o", str(self.out))
        self.assertEqual(code, 0, printed)
        self.assertEqual([line["text"] for line in self.manifest()["lines"]], ["One.", "Two three."])

    def test_a_request_with_nothing_to_say_is_refused_and_writes_nothing(self):
        empty, binary = self.tmp / "empty.txt", self.tmp / "binary.txt"
        empty.write_text("\n \n", encoding="utf-8")
        binary.write_bytes(b"\xff\xfe\x00\x81")
        for args in ([], [""], ["Fine.", "..."], ["--file", str(empty)], ["--file", str(binary)],
                     ["--file", str(self.tmp / "missing.txt")], ["One.", "--file", str(empty)],
                     ["One.", "--gap", "-1"], ["One.", "--gap", "nan"], ["One.", "--voice", "second"]):
            code, printed = run(*args, "--engine", "tone", "-o", str(self.out))
            self.assertEqual(code, 2, f"{args}: {printed}")
            self.assertEqual(self.files(), [], args)

    def test_a_shorter_script_takes_the_earlier_lines_away_and_nothing_else(self):
        self.assertEqual(run("One.", "Two.", "Three.", "--engine", "tone", "-o", str(self.out))[0], 0)
        (self.out / "mine.txt").write_text("kept", encoding="utf-8")
        self.assertEqual(run("Only.", "--engine", "tone", "-o", str(self.out))[0], 0)
        self.assertEqual(self.files(), ["line-001.meta.json", "line-001.wav", "lines.json", "mine.txt"])

    def test_a_file_that_is_not_ours_is_never_overwritten(self):
        self.out.mkdir()
        listed = '[{"file": "line-001.wav"}]'
        foreign = ("[1, 2]", '{"engine": "tone", "lines": [{"file": "../script.txt"}]}',
                   '{"lines": [], "title": "mine"}', '{"engine": "tone", "lines": []}',
                   '{"engine": "tone", "lines": {}}', '{"incomplete": true, "lines": ""}',
                   '{"lines": %s}' % listed, '{"incomplete": false, "lines": %s}' % listed)
        for name, content in (("line-001.wav", "a recording"), ("line-001.meta.json", '{"credit": "me"}'),
                              *(("lines.json", content) for content in foreign)):
            path = self.out / name
            path.write_text(content, encoding="utf-8")
            code, printed = run("One.", "--engine", "tone", "-o", str(self.out))
            self.assertEqual(code, 2, printed)
            self.assertEqual(self.files(), [name])
            self.assertEqual(path.read_text(encoding="utf-8"), content)
            path.unlink()

    def test_a_line_that_would_share_its_meta_with_another_media_file_is_refused(self):
        self.out.mkdir()
        for name in ("line-001.mp3", "line-001.mp4", "line-001.PNG", "LINE-001.flac"):      # sound, video, picture
            (self.out / name).write_bytes(b"theirs")
            for engine in ("tone", "phonon"):
                asked = self.ptts()
                code, printed = run("One.", "--engine", engine, "-o", str(self.out))
                self.assertEqual(code, 2, printed)
                self.assertIn(name, printed)
                self.assertEqual(asked["loads"], [])
            self.assertEqual(self.files(), [name])
            (self.out / name).unlink()

    def test_the_meta_a_copy_of_an_earlier_line_goes_by_is_neither_replaced_nor_removed(self):
        self.ptts()
        self.assertEqual(run("One.", "Two.", "-o", str(self.out))[0], 0)
        for copy, script in (("line-001.mp3", ["New."]), ("line-002.mp3", ["New."])):      # rewritten, removed
            (self.out / copy).write_bytes(b"a copy")
            before = {name: (self.out / name).read_bytes() for name in self.files()}
            code, printed = run(*script, "--engine", "tone", "-o", str(self.out))
            self.assertEqual(code, 2, printed)
            self.assertIn(copy, printed)
            self.assertEqual({name: (self.out / name).read_bytes() for name in self.files()}, before)
            (self.out / copy).unlink()

    def test_other_files_beside_the_lines_do_not_stop_a_run(self):
        self.out.mkdir()
        for name in ("line-001.txt", "line-002.mp3", "line-001.take2.mp3"):
            (self.out / name).write_bytes(b"theirs")
        code, printed = run("One.", "--engine", "tone", "-o", str(self.out))
        self.assertEqual(code, 0, printed)

    def test_a_link_called_lines_json_that_leads_nowhere_is_kept(self):
        self.out.mkdir()
        (self.out / "lines.json").symlink_to(self.tmp / "not-there.json")
        code, printed = run("One.", "--engine", "tone", "-o", str(self.out))
        self.assertEqual(code, 2, printed)
        self.assertEqual(self.files(), ["lines.json"])
        self.assertTrue((self.out / "lines.json").is_symlink())


class StoppedWriteTest(Folder):
    """A write or a move that stops partway, by a full disk or Ctrl-C."""

    def say(self, *lines: str) -> tuple[int, str]:
        return run(*lines, "--engine", "tone", "-o", str(self.out))

    def contents(self) -> dict:
        return {name: (self.out / name).read_bytes() for name in self.files()}

    def stop_at(self, target, name: str, matches, error: BaseException):
        real = getattr(target, name)

        def stopping(*args, **options):
            if matches(*args):
                raise error
            return real(*args, **options)

        return mock.patch.object(target, name, stopping)

    def test_a_sound_that_cannot_be_written_leaves_the_folder_as_it_was(self):
        for before in ([], ["Old one.", "Old two."]):
            if before:
                self.assertEqual(self.say(*before)[0], 0)
            kept = self.contents()
            with self.stop_at(tts.wave, "open", lambda path, *_: path.endswith("line-002.wav"),
                              OSError("disk full")):
                code, printed = self.say("One.", "Two.", "Three.")
            self.assertEqual(code, 1, printed)
            self.assertIn("nothing was written", printed)
            self.assertIn("disk full", printed)
            self.assertEqual(self.contents(), kept)

    def test_a_move_that_stops_leaves_a_folder_the_next_run_takes_over(self):
        targets = ("lines.json", "line-001.meta.json", "line-001.wav", "line-002.meta.json", "line-003.wav")
        for error in (OSError("disk full"), KeyboardInterrupt()):
            for target in targets:
                with self.subTest(target=target, error=type(error).__name__):
                    self.out = self.tmp / f"{type(error).__name__}-{target}"
                    self.assertEqual(self.say("Old one.", "Old two.")[0], 0)
                    seen = []

                    def last(source, destination, target=target):
                        if Path(destination).name != target:
                            return False
                        seen.append(destination)          # lines.json is moved twice: stop at the final one
                        return target != "lines.json" or len(seen) == 2

                    with self.stop_at(tts.os, "replace", last, error):
                        if isinstance(error, OSError):
                            code, printed = self.say("One.", "Two.", "Three.")
                            self.assertEqual(code, 1, printed)
                            self.assertIn("incomplete", printed)
                        else:
                            with self.assertRaises(KeyboardInterrupt):
                                self.say("One.", "Two.", "Three.")
                    self.assertTrue(self.manifest()["incomplete"])
                    for sound in self.out.glob("*.wav"):
                        self.assertTrue(sound.with_suffix(".meta.json").is_file(), sound.name)
                    code, printed = self.say("Again.")
                    self.assertEqual(code, 0, printed)
                    self.assertEqual(self.files(), ["line-001.meta.json", "line-001.wav", "lines.json"])

    def test_a_stopped_run_never_leaves_an_ai_voice_marked_as_not_ai(self):
        self.ptts()
        self.assertEqual(run("Spoken.", "-o", str(self.out))[0], 0)
        with self.stop_at(tts.os, "replace", lambda source, path: path.name == "line-001.wav", OSError("stop")):
            self.assertEqual(self.say("Beep.")[0], 1)
        self.assertEqual(self.files(), ["line-001.meta.json", "lines.json"])


class PhononTest(Folder):
    def test_it_speaks_with_the_31m_model_and_marks_the_files_as_ai(self):
        asked = self.ptts()
        code, printed = run("Hello there.", "One more line.", "--voice", "second", "-o", str(self.out))
        self.assertEqual(code, 0, printed)
        self.assertIn("AI label", printed)
        (model, lang, _), = asked["loads"]
        self.assertRegex(model, r"^hf://gradium/phonon-31m-en@[0-9a-f]{40}$")
        self.assertEqual(lang, "en")
        self.assertEqual(asked["said"], [("Hello there.", "second"), ("One more line.", "second")])
        record = self.manifest()
        self.assertEqual((record["engine"], record["model"], record["voice"]), ("phonon", model, "second"))
        self.assertEqual([line["duration"] for line in record["lines"]], [1.0, 1.5])
        self.assertEqual(seconds(self.out / "line-002.wav"), 1.5)
        self.assertEqual(record["warnings"], [])
        assets = load_assets([self.out / "line-001.wav", self.out / "line-002.wav"], library=None)
        self.assertEqual([asset.ai_generated for asset in assets], [True, True])

    def test_loud_sound_is_turned_down_not_wrapped_around(self):
        self.ptts(synth=lambda text: np.linspace(-2.0, 2.0, 24000, dtype=np.float32))
        self.assertEqual(run("Loud.", "-o", str(self.out))[0], 0)
        with wave.open(str(self.out / "line-001.wav")) as sound:
            pcm = np.frombuffer(sound.readframes(sound.getnframes()), "<i2")
        self.assertTrue((np.diff(pcm) >= 0).all())

    def test_without_the_package_or_the_model_it_is_skipped(self):
        with mock.patch.dict(sys.modules, {"ptts": None}):
            code, printed = run("Hello.", "-o", str(self.out))
        self.assertEqual(code, 1)
        self.assertIn("skipped", printed)
        self.assertIn("pip install ptts", printed)
        self.ptts(broken="no network")
        code, printed = run("Hello.", "-o", str(self.out))
        self.assertEqual(code, 1)
        self.assertIn("skipped", printed)
        self.assertIn("no network", printed)
        self.assertEqual(self.files(), [])

    def test_shorts_offline_keeps_the_download_off_while_loading(self):
        asked = self.ptts()
        with mock.patch.dict(os.environ, {"SHORTS_OFFLINE": "1"}):
            os.environ.pop("HF_HUB_OFFLINE", None)
            self.assertEqual(run("Hello.", "-o", str(self.out))[0], 0)
            self.assertNotIn("HF_HUB_OFFLINE", os.environ)
        self.assertEqual(asked["loads"][0][2], "1")

    def test_a_voice_the_model_does_not_have_is_never_asked_for(self):
        asked = self.ptts()
        code, printed = run("Hello.", "--voice", "somebody", "-o", str(self.out))
        self.assertEqual(code, 2)
        self.assertIn("default, second", printed)
        self.assertEqual(asked["said"], [])
        self.assertEqual(self.files(), [])

    def test_letters_an_english_voice_cannot_read_are_refused(self):
        asked = self.ptts()
        code, printed = run("Café is fine.", "Привет there.", "-o", str(self.out))
        self.assertEqual(code, 2)
        self.assertIn("line 2", printed)
        self.assertEqual(asked, {"loads": [], "said": []})

    def test_a_line_without_usable_sound_fails_the_run_and_keeps_the_earlier_one(self):
        def fail(text):
            raise RuntimeError("the engine broke")

        self.assertEqual(run("Earlier.", "--engine", "tone", "-o", str(self.out))[0], 0)
        kept = {name: (self.out / name).read_bytes() for name in self.files()}
        good = np.full(2400, 0.5, np.float32)
        for bad in (np.zeros(0, np.float32), np.zeros(2400, np.float32), np.full(2400, np.nan, np.float32),
                    np.zeros((2, 2400), np.float32), fail):
            sound = bad if callable(bad) else (lambda text, bad=bad: bad)
            self.ptts(synth=lambda text, sound=sound: good if text == "Good." else sound(text))
            code, printed = run("Good.", "Bad.", "-o", str(self.out))
            self.assertEqual(code, 1, printed)
            self.assertIn("line 2", printed)
            self.assertEqual({name: (self.out / name).read_bytes() for name in self.files()}, kept)

    def test_a_line_too_short_for_its_words_is_warned_about(self):
        self.ptts(synth=lambda text: np.full(12000, 0.5, np.float32))          # half a second, whatever the words
        code, printed = run("Far too many words for half a second.", "Short one.", "-o", str(self.out))
        self.assertEqual(code, 0, printed)
        warning, = self.manifest()["warnings"]
        self.assertIn("line 1", warning)
        self.assertIn("warning: line 1", printed)


if __name__ == "__main__":
    unittest.main()

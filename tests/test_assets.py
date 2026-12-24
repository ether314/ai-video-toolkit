"""The asset library: what is kept, how it is found, and how it is used again. No network."""
from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from assetlib import library  # noqa: E402
from videotests import cases, synth  # noqa: E402
from vlogkit import config  # noqa: E402


class LibraryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.good = synth.make("good", Path(cls.tmp.name)).read_bytes()
        cls.quiet = synth.make("quiet", Path(cls.tmp.name)).read_bytes()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.work = Path(work.name)
        old, old_runs = dict(os.environ), config.RUNS_DIR
        self.addCleanup(lambda: (os.environ.clear(), os.environ.update(old), setattr(config, "RUNS_DIR", old_runs)))
        config.RUNS_DIR = self.work / "runs"
        os.environ.update(VLOG_RUNS_DIR=str(self.work / "runs"), ASSETS_DIR=str(self.work / "library"),
                          VTEST_INBOX_DIR=str(self.work / "inbox"), VTEST_REPORTS_DIR=str(self.work / "reports"),
                          VTEST_CASES_DIR=str(self.work / "cases"), VLOG_ENV_FILE=str(self.work / "no.env"))   # not your .env
        self.run = self.work / "runs" / "20261223-100000-snow"
        self.run.mkdir(parents=True)
        self.clock = 1_700_000_000

    def put(self, name: str, content: bytes | str | dict | list) -> Path:
        """Write a file in the run folder, each one a second after the one before."""
        path = self.run / name
        path.parent.mkdir(exist_ok=True)
        if isinstance(content, (dict, list)):
            content = json.dumps(content)
        path.write_bytes(content.encode() if isinstance(content, str) else content)
        self.clock += 1
        os.utime(path, (self.clock, self.clock))
        return path

    def vlog(self):
        self.put("run.json", {"duration": 6, "aspect": "9:16", "theme": {"id": "t", "name": "First snow"}})
        self.put("face.jpg", b"not really a picture")
        self.put("plan.json", {"title": "Snow day", "lines": [{"text": "Look at the snow."}]})
        self.put("timings.json", {"spans": []})
        self.put("voice.wav", b"wav bytes")
        self.put("voice.mp3", b"mp3 bytes")
        self.put("video_prompt.txt", "A person in falling snow.")
        self.put("muse_raw.mp4", self.good)

    def test_a_render_is_kept_with_what_made_it_and_survives_the_next_one(self):
        self.vlog()
        library.record_run(self.run)
        first = library.search("snow")[0]
        self.assertEqual((first["role"], first["title"], first["theme"], first["script"], first["prompt"]),
                         ("render", "Snow day", "First snow", "Look at the snow.", "A person in falling snow."))
        self.assertTrue(library.thumb_of(first).is_file())

        self.put("video_prompt.txt", "Something else entirely.")     # edited, then rendered again over the old file
        self.put("muse_raw.mp4", self.quiet)
        library.record_run(self.run)
        kept = {a["sha256"]: a for a in library.search(role="render")}
        self.assertEqual(len(kept), 2)
        old = kept[first["sha256"]]
        self.assertEqual(library.file_of(old).read_bytes(), self.good)
        self.assertEqual(old["prompt"], "A person in falling snow.")
        self.assertEqual(library.count(), 5)                          # face, two voices, two renders: nothing twice

    def test_what_was_changed_after_a_render_is_not_credited_to_it(self):
        self.vlog()
        self.put("plan.json", {"title": "New words", "lines": [{"text": "Different."}]})
        self.put("voice.mp3", b"a later take")
        library.record_run(self.run)
        render = library.search(role="render")[0]
        recipe = library.get(render["sha256"])["recipe"]
        self.assertEqual((render["script"], recipe["plan"]), ("", None))
        self.assertNotIn("voice_mp3", recipe)
        self.assertIn("voice_wav", recipe)

    def test_search_tags_and_test_results(self):
        self.vlog()
        library.record_run(self.run)
        sha = library.search()[0]["sha256"]
        self.assertEqual(library.update(sha[:8], tags="#best, winter winter", note="use for 100% of intros")["tags"],
                         "best winter")
        for words, found in (("winter falling", 1), ("100%", 1), ("10_%", 0), ("summer", 0)):
            self.assertEqual(len(library.search(words)), found, words)
        self.assertIsNone(library.search()[0]["verdict"])
        cases.run_tests(library.file_of(library.get(sha)), synth.spec("good"))   # results follow the file
        self.assertIsNotNone(library.search()[0]["verdict"])
        self.assertEqual(library.search(verdict="fail"), [])
        tested = library.search()[0]
        self.assertEqual(library.search(format_verdict=tested["format_verdict"]), [tested])
        other = "pass" if tested["format_verdict"] != "pass" else "fail"
        self.assertEqual(library.search(format_verdict=other), [])

    def test_making_it_again_and_starting_from_its_footage(self):
        self.vlog()
        library.record_run(self.run)
        sha = library.search()[0]["sha256"]
        again = library.reuse(sha[:8])
        self.assertEqual((again / "video_prompt.txt").read_text(), "A person in falling snow.")
        self.assertEqual((again / "voice.mp3").read_bytes(), b"mp3 bytes")
        self.assertEqual(json.loads((again / "plan.json").read_text())["title"], "Snow day")
        self.assertFalse((again / "muse_raw.mp4").exists())
        other = library.reuse(sha, footage=True)
        self.assertNotEqual(other, again)
        self.assertEqual({again.parent, other.parent}, {self.work / "runs"})     # never your real runs folder
        self.assertEqual((other / "muse_raw.mp4").read_bytes(), self.good)
        self.assertEqual(sorted(u["how"] for u in library.get(sha)["uses"]), ["footage", "recipe"])

    def test_footage_that_was_trimmed_is_expected_at_its_new_length(self):
        self.vlog()
        self.put("muse_edit.mp4", self.quiet)
        self.put("manifest.json", json.dumps([{"step": "retouch", "source": "muse_raw.mp4", "out": "muse_edit.mp4",
                                               "cut": [48, 72], "frames_out": 120, "fps": 24.0, "zones": 0}]))
        library.record_run(self.run)
        repaired = library.search(role="retouched")[0]
        again = library.reuse(repaired["sha256"], footage=True)
        spec = cases.spec_for(again / "muse_raw.mp4")
        self.assertEqual(spec["duration"], 5.0)
        self.assertIn([1.6, 2.4], spec["change_windows"])            # where the piece was taken out
        (again / "final_native.mp4").write_bytes(self.quiet)
        self.assertEqual(cases.spec_for(again / "final_native.mp4")["duration"], 5.0)

        (again / "muse_raw.mp4").write_bytes(self.good)              # rendered again: the request counts again
        self.assertEqual(cases.spec_for(again / "muse_raw.mp4")["duration"], 6)

    def test_index_keeps_your_own_videos_and_skips_the_downloaded_samples(self):
        self.vlog()
        inbox = self.work / "inbox"
        inbox.mkdir()
        (inbox / "mine.mp4").write_bytes(self.quiet)
        (inbox / "broken.mp4").write_bytes(b"<html>429</html>")
        said: list[str] = []
        self.assertEqual(library.index(say=said.append), 5)
        self.assertEqual(library.index(say=said.append), 0)
        self.assertTrue(any("broken.mp4" in line for line in said))
        imported = library.search(role="imported")[0]
        with self.assertRaisesRegex(ValueError, "imported"):
            library.reuse(imported["sha256"])

    def test_bad_ids_are_refused_and_export_never_overwrites(self):
        self.vlog()
        library.record_run(self.run)
        sha = library.search()[0]["sha256"]
        for bad in ("", "abc", "../../../etc", "%%%%%%%%"):
            with self.assertRaises(ValueError):
                library.get(bad)
        with self.assertRaises(KeyError):
            library.get("0" * 12)
        out = library.export(sha, self.work)
        self.assertEqual(out.read_bytes(), self.good)
        with self.assertRaisesRegex(ValueError, "already there"):
            library.export(sha, self.work)

    def test_the_command_line(self):
        self.vlog()

        def cli(*args):
            return subprocess.run([sys.executable, str(ROOT / "assets.py"), *args], cwd=ROOT, capture_output=True,
                                  text=True, timeout=180)

        self.assertIn("4 new file(s)", cli("index").stdout)
        listed = cli("list", "snow")
        self.assertIn("Snow day", listed.stdout)
        self.assertEqual(cli("show", "deadbeef").returncode, 1)

    # ------------------------------------------------------------- what the recipe can vouch for
    def video(self, tag: str) -> bytes:
        """A playable video with its own checksum: the good clip with a "free" box after it, which players skip."""
        return self.good + struct.pack(">I4s", 8 + len(tag), b"free") + tag.encode()

    def script(self, *texts: str) -> dict:
        return {"title": "Snow day", "lines": [{"id": i, "beat": "hook", "text": t} for i, t in enumerate(texts, 1)]}

    def voiced(self, *texts: str) -> None:
        """The voice step, writing its files in the order vlog.py does."""
        self.put("voice.wav", " ".join(texts) + " wav")
        self.put("voice.mp3", " ".join(texts) + " mp3")
        self.put("timings.json", {"spans": self.script(*texts)["lines"]})

    def rendered(self, words: str = "Old words.") -> None:
        """A run up to its render: plan, voice, direct, video."""
        self.put("run.json", {"duration": 6, "aspect": "9:16"})
        self.put("face.jpg", b"not really a picture")
        self.put("plan.json", self.script(words))
        self.voiced(words)
        self.put("video_prompt.txt", f"Says: {words}")
        self.put("muse_raw.mp4", self.good)

    def finished(self, name: str, source: str, log: list) -> None:
        self.put(name, self.video(name))
        log.append({"step": "finish", "source": source, "outputs": [name]})
        self.put("manifest.json", log)

    def asset(self, name: str) -> dict:
        return library.get(cases.file_hash(self.run / name))

    def text(self, folder: Path, name: str) -> str:
        return (folder / name).read_text(encoding="utf-8")

    def spoken(self, folder: Path) -> list:
        return [line["text"] for line in json.loads(self.text(folder, "plan.json"))["lines"]]

    def test_a_cut_captioned_after_a_script_edit_keeps_the_recipe_of_its_render(self):
        self.rendered("Look at teh snow.")
        library.record_run(self.run)
        self.put("plan.json", self.script("Look at the snow."))             # a typo fixed, then `finish` (free)
        self.finished("final_native.mp4", "muse_raw.mp4", [])
        library.record_run(self.run)
        cut = self.asset("final_native.mp4")
        self.assertEqual(library.can_start_from(cut), (True, True))
        for footage in (False, True):
            again = library.reuse(cut["sha256"], footage=footage)
            self.assertEqual(self.spoken(again), ["Look at teh snow."])
            self.assertEqual(self.text(again, "video_prompt.txt"), "Says: Look at teh snow.")

    def test_a_cut_with_a_voice_recorded_again_is_filed_under_the_new_words(self):
        self.rendered()
        library.record_run(self.run)
        self.put("plan.json", self.script("Watch the blizzard tonight."))
        self.voiced("Watch the blizzard tonight.")
        self.finished("final_joe.mp4", "muse_raw.mp4", [])
        library.record_run(self.run)
        cut = self.asset("final_joe.mp4")
        self.assertEqual(cut["script"], "Watch the blizzard tonight.")
        again = library.reuse(cut["sha256"])
        self.assertEqual(self.spoken(again), ["Watch the blizzard tonight."])
        self.assertEqual(self.text(again, "voice.mp3"), "Watch the blizzard tonight. mp3")
        self.assertFalse((again / "video_prompt.txt").exists())            # the render's prompt says the old words

        # Footage keeps the prompt that made it, and a second render from it is warned about until it is rewritten.
        from webui import actions

        footage = library.reuse(cut["sha256"], footage=True)
        self.assertTrue((footage / "video_prompt.txt").is_file())
        self.assertTrue(actions._written_for_another_take(footage))
        (footage / "video_prompt.txt").write_text("Says: Watch the blizzard tonight.", encoding="utf-8")
        self.assertFalse(actions._written_for_another_take(footage))

    def test_footage_that_cannot_be_copied_leaves_no_new_run(self):
        self.vlog()
        library.record_run(self.run)
        sha = library.search()[0]["sha256"]
        with mock.patch.object(library, "_copy", side_effect=OSError("disk full")), self.assertRaises(OSError):
            library.reuse(sha, footage=True)
        self.assertEqual([p.name for p in (self.work / "runs").iterdir()], [self.run.name])

    def test_a_copy_set_aside_when_the_library_was_away_is_picked_up_later(self):
        self.vlog()
        self.put("replaced/0a1b2c3d-muse_raw.mp4", self.video("rescued"))
        self.put("replaced/.0a1b2c3d-muse_raw.mp4.partial.mp4", b"half a copy")
        library.record_run(self.run)
        self.assertEqual(len(library.search(role="render")), 2)
        self.assertEqual(self.asset("replaced/0a1b2c3d-muse_raw.mp4")["role"], "render")

    def test_without_a_script_no_half_run_is_made(self):
        self.rendered()
        (self.run / "previous").mkdir()
        self.put("previous/20261223-090000-muse_raw.mp4", self.video("set aside"))
        self.put("plan.json", self.script("Words written after the render."))   # the library sees it all only now
        library.record_run(self.run)
        for name in ("muse_raw.mp4", "previous/20261223-090000-muse_raw.mp4"):
            asset = self.asset(name)
            self.assertEqual(library.can_start_from(asset), (False, False), name)
            for footage in (False, True):
                with self.assertRaisesRegex(ValueError, "script was not recorded"):
                    library.reuse(asset["sha256"], footage=footage)
        self.assertEqual(sorted(p.name for p in (self.work / "runs").iterdir()), [self.run.name])
        self.finished("final_native.mp4", "muse_raw.mp4", [])                   # captioned from the new script
        library.record_run(self.run)
        again = library.reuse(self.asset("final_native.mp4")["sha256"])
        self.assertEqual(self.spoken(again), ["Words written after the render."])
        self.assertFalse((again / "voice.mp3").exists())                        # which nothing has said yet
        self.assertFalse((again / "video_prompt.txt").exists())

    def test_a_probe_does_not_pass_its_short_prompt_on_to_the_full_render(self):
        self.rendered()
        (self.run / "muse_raw.mp4").unlink()
        self.put("probe.request.json", {"prompt": "FORMAT: 4-second test."})
        self.put("probe.mp4", self.video("probe"))
        library.record_run(self.run)
        probe = self.asset("probe.mp4")
        self.assertEqual(probe["prompt"], "FORMAT: 4-second test.")            # what made it
        again = library.reuse(probe["sha256"])
        self.assertEqual(self.text(again, "video_prompt.txt"), "Says: Old words.")     # what a full render needs
        recipe = {k: v for k, v in probe["recipe"].items() if k != "full_prompt"}
        recipe["prompt"] = "FORMAT: 4-second test."                            # as an earlier version recorded it
        with library._db() as db:
            db.execute("UPDATE assets SET recipe=? WHERE sha256=?", (json.dumps(recipe), probe["sha256"]))
        self.assertFalse((library.reuse(probe["sha256"]) / "video_prompt.txt").exists())

    def test_one_unreadable_video_does_not_stop_the_rest(self):
        self.rendered()
        self.put("muse_edit.mp4", bytes(48))                                   # a repair killed while writing
        self.finished("final_native.mp4", "muse_raw.mp4", [])
        (self.run / "previous").mkdir()
        self.put("previous/20261223-090000-muse_raw.mp4", self.video("set aside"))
        said: list[str] = []
        library.record_run(self.run, say=said.append)
        self.assertEqual(sorted(a["role"] for a in library.search()), ["final", "render", "render"])
        self.assertTrue(any("muse_edit.mp4" in line for line in said), said)

    def test_a_repaired_copy_is_credited_with_what_made_its_render(self):
        self.rendered()
        library.record_run(self.run)
        self.put("plan.json", self.script("New words."))
        self.voiced("New words.")                                              # the next take, not yet rendered
        self.put("muse_edit.mp4", self.video("repair"))
        self.finished("final_native_edit.mp4", "muse_edit.mp4", [{"step": "retouch", "source": "muse_raw.mp4",
                                                                  "out": "muse_edit.mp4"}])
        library.record_run(self.run)
        for name in ("muse_edit.mp4", "final_native_edit.mp4"):
            asset = self.asset(name)
            self.assertEqual((asset["script"], asset["prompt"]), ("Old words.", "Says: Old words."), name)
            again = library.reuse(asset["sha256"])
            self.assertEqual(self.spoken(again), ["Old words."], name)
            self.assertEqual(self.text(again, "voice.mp3"), "Old words. mp3", name)

    def test_the_script_is_what_was_voiced_not_what_was_typed_since(self):
        self.rendered()
        (self.run / "muse_raw.mp4").unlink()
        self.put("plan.json", self.script("New words."))                        # edited, then `video`
        self.put("muse_raw.mp4", self.good)
        library.record_run(self.run)
        render = self.asset("muse_raw.mp4")
        self.assertEqual((render["script"], self.asset("voice.mp3")["script"]), ("Old words.", "Old words."))
        again = library.reuse(render["sha256"])
        self.assertEqual(self.spoken(again), ["New words."])
        for stale in ("timings.json", "voice.mp3", "video_prompt.txt"):
            self.assertFalse((again / stale).exists(), stale)
        footage = library.reuse(render["sha256"], footage=True)                 # the picture says the old ones
        self.assertEqual(self.spoken(footage), ["Old words."])
        self.assertEqual(self.text(footage, "voice.mp3"), "Old words. mp3")

    def test_the_footage_is_what_the_cut_was_made_from_whatever_it_is_called(self):
        self.rendered()
        log = [{"step": "retouch", "source": "muse_raw.mp4", "out": "muse_edit.mp4"},
               {"step": "retouch", "source": "muse_raw.mp4", "out": "muse_edit_b.mp4"},
               {"step": "retouch", "source": "muse_edit.mp4", "out": "smooth.mp4"}]
        for name in ("muse_edit.mp4", "muse_edit_b.mp4", "smooth.mp4"):
            self.put(name, self.video(name))
        self.finished("final_native_v2.mp4", "muse_edit.mp4", log)
        self.finished("final_native_edit_b.mp4", "muse_edit_b.mp4", log)
        library.record_run(self.run)
        self.assertEqual(sorted(a["name"] for a in library.search(role="retouched")),
                         ["muse_edit.mp4", "muse_edit_b.mp4", "smooth.mp4"])
        for cut, source in (("final_native_v2.mp4", "muse_edit.mp4"), ("final_native_edit_b.mp4", "muse_edit_b.mp4")):
            again = library.reuse(self.asset(cut)["sha256"], footage=True)
            self.assertEqual((again / "muse_raw.mp4").read_bytes(), self.video(source), cut)

    def test_a_set_aside_render_is_not_given_a_later_voice(self):
        self.rendered()
        self.voiced("New words.")
        (self.run / "previous").mkdir()
        self.put("previous/20261223-110000-muse_raw.mp4", self.video("set aside"))    # copied, so it looks new
        library.record_run(self.run)
        recipe = self.asset("previous/20261223-110000-muse_raw.mp4")["recipe"]
        self.assertEqual(sorted(recipe), ["meta"])

    def test_a_render_muse_voiced_itself_is_not_credited_with_the_recorded_voice(self):
        self.rendered()
        self.put("manifest.json", [{"step": "video", "voice_reference": "none", "file": "muse_raw.mp4"}])
        library.record_run(self.run)
        recipe = self.asset("muse_raw.mp4")["recipe"]
        self.assertFalse({"voice_mp3", "voice_wav"} & set(recipe))
        again = library.reuse(self.asset("muse_raw.mp4")["sha256"], footage=True)
        self.assertEqual(self.text(again, "voice.mp3"), "Old words. mp3")      # `finish` needs it; not bought twice
        library.record_run(again)                                              # the same picture, seen again
        self.assertNotIn("voice_mp3", self.asset("muse_raw.mp4")["recipe"])

    def test_a_voice_recorded_again_after_the_render_leaves_no_prompt_to_pay_for(self):
        self.rendered()
        self.voiced("Old words.")                                              # the same words, another take
        library.record_run(self.run)
        again = library.reuse(self.asset("muse_raw.mp4")["sha256"])
        self.assertEqual(self.spoken(again), ["Old words."])
        for missing in ("voice.mp3", "timings.json", "video_prompt.txt"):       # `voice`, then `direct`
            self.assertFalse((again / missing).exists(), missing)

    def test_a_second_repair_keeps_the_length_the_first_one_cut_it_to(self):
        self.rendered()
        cut = {"step": "retouch", "source": "muse_raw.mp4", "out": "muse_edit.mp4", "cut": [48, 72],
               "frames_out": 120, "fps": 24.0}
        teeth = {"step": "retouch", "source": "muse_edit.mp4", "out": "muse_edit_b.mp4", "cut": None,
                 "frames_out": 120, "fps": 24.0}
        self.put("muse_edit.mp4", self.video("cut"))
        self.put("muse_edit_b.mp4", self.video("teeth"))
        self.put("manifest.json", [cut, teeth])
        library.record_run(self.run)
        again = library.reuse(self.asset("muse_edit_b.mp4")["sha256"], footage=True)
        self.assertEqual(cases.spec_for(again / "muse_raw.mp4")["duration"], 5.0)
        (again / "muse_edit.mp4").write_bytes(self.video("snow"))                # repaired once more over there
        (again / "manifest.json").write_text(json.dumps([{**teeth, "source": "muse_raw.mp4", "out": "muse_edit.mp4"}]),
                                             encoding="utf-8")
        library.record_run(again)
        third = library.reuse(cases.file_hash(again / "muse_edit.mp4"), footage=True)
        self.assertEqual(cases.spec_for(third / "muse_raw.mp4")["duration"], 5.0)

    # ------------------------------------------------------------- the files themselves
    def test_a_file_rewritten_while_it_is_kept_is_not_stored_under_the_old_id(self):
        path = self.put("muse_raw.mp4", self.good)
        real = shutil.copyfile
        with mock.patch.object(library.shutil, "copyfile", lambda source, target: Path(target).write_bytes(b"")):
            with self.assertRaisesRegex(OSError, "changed while"):
                library.add(path, "render")
        self.assertEqual((library.count(), list(library.root().rglob("*.part"))), (0, []))
        sha = library.add(path, "render")
        kept = library.file_of(library.get(sha))
        real(self.run / "muse_raw.mp4", kept)
        kept.write_bytes(b"")                                                   # damaged by an earlier version
        library.add(path, "render")
        self.assertEqual(kept.read_bytes(), self.good)

    def test_an_oddly_shaped_file_does_not_stop_the_index(self):
        self.vlog()
        self.put("plan.json", {"title": "Snow day", "lines": ["just a string"]})
        self.put("run.json", {"duration": 6, "theme": "snow"})
        self.put("manifest.json", ["nonsense", {"step": "finish", "outputs": None}])
        other = self.work / "runs" / "20261224-100000-more"
        other.mkdir()
        (other / "run.json").write_text('["not an object"]', encoding="utf-8")
        said: list[str] = []
        self.assertEqual(library.index(say=said.append), 4)
        self.assertFalse(library.can_start_from(self.asset("muse_raw.mp4"))[0])

    def test_leftover_uploads_are_not_indexed(self):
        inbox = self.work / "inbox"
        inbox.mkdir()
        (inbox / ".upload-0123abcd.mp4").write_bytes(self.quiet)
        self.assertEqual(library.index(), 0)

    @unittest.skipUnless(sys.platform == "linux", "other systems refuse such a name")
    def test_a_file_name_that_is_not_utf8_is_still_kept_whole(self):
        path = self.work / os.fsdecode(b"caf\xe9.mp4")
        path.write_bytes(self.good)
        sha = library.add(path, "imported", title=path.stem)
        self.assertEqual(library.get(sha)["title"], "caf?")
        self.assertTrue(library.file_of(library.get(sha)).is_file())

    def test_export_makes_the_folder_it_is_given(self):
        self.vlog()
        library.record_run(self.run)
        sha = library.search()[0]["sha256"]
        for dest in (self.work / "somewhere", f"{self.work / 'else.where'}/"):
            out = library.export(sha, dest)
            self.assertEqual((out.parent, out.suffix), (Path(dest), ".mp4"))
        self.assertEqual(library.export(sha, self.work / "new" / "named.mp4"), self.work / "new" / "named.mp4")

    def test_a_render_added_by_hand_first_is_still_recognized(self):
        self.rendered()
        library.add(self.run / "muse_raw.mp4", "imported", title="muse_raw")
        library.record_run(self.run)
        render = self.asset("muse_raw.mp4")
        self.assertEqual((render["role"], render["title"]), ("render", "Snow day"))
        self.assertEqual(library.can_start_from(render), (True, True))
        with self.assertRaisesRegex(ValueError, "voice track"):
            library.reuse(self.asset("voice.mp3")["sha256"])

    def test_tags_and_searches_ignore_the_hash_sign_and_case(self):
        self.vlog()
        library.record_run(self.run)
        sha = library.search()[0]["sha256"]
        self.assertEqual(library.update(sha, tags="#Hook, best winter,, # ,BEST")["tags"], "best Hook winter")
        for words in ("#hook", "#HOOK #best", "#"):
            self.assertEqual(len(library.search(words)), 1, words)

    def test_a_reused_clip_is_not_sent_to_finish(self):
        self.put("run.json", {"kind": "clip", "name": "Snow", "duration": 6, "theme": {"name": "Snow"}})
        self.put("video_prompt.txt", "Falling snow.")
        self.put("clip.mp4", self.good)
        library.record_run(self.run)
        sha = library.search()[0]["sha256"]
        said = subprocess.run([sys.executable, str(ROOT / "assets.py"), "reuse", sha, "--footage"], cwd=ROOT,
                              capture_output=True, text=True, timeout=180).stdout
        self.assertIn("vtest.py check", said)
        self.assertNotIn("finish`", said)

    def test_the_command_line_reads_the_folders_from_the_env_file(self):
        self.vlog()
        library.record_run(self.run)
        settings = self.work / "settings.env"
        settings.write_text(f"ASSETS_DIR={self.work / 'library'}\nVLOG_RUNS_DIR={self.work / 'elsewhere'}\n",
                            encoding="utf-8")
        env = {k: v for k, v in os.environ.items() if k not in ("ASSETS_DIR", "VLOG_RUNS_DIR")}
        listed = subprocess.run([sys.executable, str(ROOT / "assets.py"), "list", "snow"], cwd=ROOT, timeout=180,
                                env={**env, "VLOG_ENV_FILE": str(settings)}, capture_output=True, text=True)
        self.assertIn("Snow day", listed.stdout)
        os.environ["VLOG_RUNS_DIR"] = str(self.work / "elsewhere")              # as .env sets it, after the fact
        self.assertEqual(library.runs_dir(), config.RUNS_DIR)                  # where vlog.py really writes


if __name__ == "__main__":
    unittest.main()

"""The asset library: what is kept, how it is found, and how it is used again. No network."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from assetlib import library  # noqa: E402
from videotests import cases, synth  # noqa: E402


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
        old = dict(os.environ)
        self.addCleanup(lambda: (os.environ.clear(), os.environ.update(old)))
        os.environ.update(VLOG_RUNS_DIR=str(self.work / "runs"), ASSETS_DIR=str(self.work / "library"),
                          VTEST_INBOX_DIR=str(self.work / "inbox"), VTEST_REPORTS_DIR=str(self.work / "reports"),
                          VTEST_CASES_DIR=str(self.work / "cases"))
        self.run = self.work / "runs" / "20261223-100000-snow"
        self.run.mkdir(parents=True)
        self.clock = 1_700_000_000

    def put(self, name: str, content: bytes | str | dict) -> Path:
        """Write a file in the run folder, each one a second after the one before."""
        path = self.run / name
        path.parent.mkdir(exist_ok=True)
        if isinstance(content, dict):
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


if __name__ == "__main__":
    unittest.main()

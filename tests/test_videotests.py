"""The test cases for videos: every free check against a planted defect, and the case corpus.
Clips are made with ffmpeg; nothing goes online."""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from videotests import cases, checks, looks, measure, synth  # noqa: E402
from vlogkit import media  # noqa: E402


class PlantedDefectsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_each_defect_is_caught_and_the_clean_clip_passes(self):
        for name, (_, _, target) in synth.DEFECTS.items():
            with self.subTest(name):
                clip = synth.make(name, Path(self.tmp.name))
                found = {r["id"]: r["status"] for r in checks.run_free(measure.measure(clip), synth.spec(name))}
                flagged = sorted(k for k, v in found.items() if v in ("warn", "fail"))
                if target is None:
                    self.assertEqual(flagged, [])
                else:
                    self.assertIn(target, flagged)

    def test_captions_from_the_finisher_pass_and_low_ones_do_not(self):
        ass = Path(self.tmp.name) / "captions.ass"
        media.write_ass(ass, events=[(0.5, 2.0, "Cap", "Hello there")], badge="AI-GENERATED", duration=6,
                        width=1080, height=1920)
        self.assertEqual(checks.check_captions({}, {"captions_ass": str(ass)})["status"], "pass")
        low = ass.read_text(encoding="utf-8")
        cap = next(line for line in low.splitlines() if line.startswith("Style: Cap,"))
        fields = cap.split(",")
        fields[20], fields[21] = "10", "40"                        # MarginR, MarginV
        ass.write_text(low.replace(cap, ",".join(fields)), encoding="utf-8")
        result = checks.check_captions({}, {"captions_ass": str(ass)})
        self.assertEqual(result["status"], "warn")
        self.assertIn("caption area", result["detail"])
        self.assertIn("right-hand buttons", result["detail"])

    def test_a_playlist_named_like_a_video_is_refused(self):
        trap = Path(self.tmp.name) / "trap.mp4"
        trap.write_text("#EXTM3U\n#EXT-X-TARGETDURATION:1\n#EXTINF:1,\nhttp://127.0.0.1:1/x.ts\n#EXT-X-ENDLIST\n")
        with self.assertRaises(measure.MeasureError):
            measure.info(trap)


class CasesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        old = dict(os.environ)
        os.environ.update(VTEST_CASES_DIR=str(root / "cases"), VTEST_REPORTS_DIR=str(root / "reports"),
                          VTEST_INBOX_DIR=str(root / "inbox"))
        self.addCleanup(lambda: (os.environ.clear(), os.environ.update(old)))
        self.runs = root / "runs"
        (self.runs / "r1").mkdir(parents=True)
        self.clip = synth.make("quiet", self.runs / "r1")
        self.clip = self.clip.rename(self.clip.with_name("muse_raw.mp4"))

    def test_review_changes_what_a_rerun_expects(self):
        report = cases.run_tests(self.clip, synth.spec("quiet"))
        self.assertIn("looks", report["unchecked"])                # never counted as passed
        said = {r["id"]: r["status"] for r in report["results"]}
        self.assertEqual(said["loudness"], "warn")
        case = cases.save_case(report)
        self.assertEqual(cases.rerun_case(case)["state"], "ok")

        case = cases.review(report, "loudness", "pass", "this level is what I wanted")
        outcome = cases.rerun_case(case)
        self.assertEqual(outcome["state"], "changed")
        self.assertEqual(outcome["mismatches"], [("loudness", "pass", "warn")])
        self.assertEqual(cases.score(), [{"check": "loudness", "reviewed": 1, "agreed": 0,
                                          "false_alarms": 1, "missed": 0}])
        self.assertEqual(len(cases.load_cases()), 1)
        self.clip.write_bytes(b"changed")
        self.assertEqual(cases.rerun_case(case)["state"], "missing")

    def test_bad_ids_and_answers_are_refused(self):
        report = cases.run_tests(self.clip, synth.spec("quiet"))
        for check, answer in (("loudness", "maybe"), ("../x", "pass"), ("nosuchcheck", "pass")):
            with self.assertRaises(ValueError):
                cases.review(report, check, answer)
        with self.assertRaises(ValueError):
            cases.case_file("../../etc/passwd")

    def test_sweep_keeps_each_new_video_once(self):
        (cases.inbox_dir()).mkdir(parents=True)
        shutil.copy(self.clip, cases.inbox_dir() / "same-file.mp4")
        (cases.inbox_dir() / "broken.mp4").write_bytes(b"not a video")
        said = []
        self.assertEqual(len(cases.sweep(self.runs, say=said.append)), 1)
        self.assertEqual(len(cases.sweep(self.runs, say=said.append)), 0)
        self.assertTrue(any("broken.mp4" in line for line in said))

    def test_what_is_expected_comes_from_the_run_folder(self):
        folder = self.clip.parent
        (folder / "run.json").write_text(json.dumps({"duration": 30, "aspect": "9:16", "reveal": "director"}))
        (folder / "plan.json").write_text(json.dumps({"reveal": "director", "lines": [
            {"beat": "hook", "text": "Hello [laughter] there", "pause_after": 0.5},
            {"beat": "command", "text": "Stop.", "pause_after": 0}]}))
        (folder / "timings.json").write_text(json.dumps({"spans": [{"start": 0.4, "end": 2.0},
                                                                  {"start": 10.0, "end": 11.0}]}))
        spec = cases.spec_for(self.clip)
        self.assertEqual((spec["duration"], spec["single_take"], spec["loop"]), (30, True, True))
        self.assertEqual(spec["script"], "Hello there Stop.")
        self.assertEqual(spec["change_windows"], [[9.5, 11.8]])


class LooksTest(unittest.TestCase):
    def test_findings_become_one_result_per_kind(self):
        reply = {"findings": [{"defect": "teeth", "severity": "major", "frame": 2, "what": "merged"},
                              {"defect": "hands", "severity": "minor", "frame": 99, "what": "odd"}]}
        found = {r["id"]: r for r in looks.to_results(reply, [0.5, 1.5, 2.5])}
        self.assertEqual(len(found), len(looks.DEFECTS))
        self.assertEqual((found["looks_teeth"]["status"], found["looks_teeth"]["times"]), ("fail", [[1.3, 1.7]]))
        self.assertEqual((found["looks_hands"]["status"], found["looks_hands"]["times"]), ("warn", []))
        self.assertEqual(found["looks_text"]["status"], "pass")
        self.assertLess(looks.estimate_usd(30), 0.2)


if __name__ == "__main__":
    unittest.main()

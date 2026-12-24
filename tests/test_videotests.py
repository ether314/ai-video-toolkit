"""The test cases for videos: every free check against a planted defect, and the case corpus.
Clips are made with ffmpeg; nothing goes online."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from videotests import cases, checks, looks, measure, samples, synth  # noqa: E402
from vlogkit import media  # noqa: E402


class PlantedDefectsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_each_defect_is_caught_and_the_clean_clip_passes(self):
        for name in synth.NAMES:
            target = synth.target(name)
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

    def test_a_saved_web_page_is_named_as_one(self):
        page = Path(self.tmp.name) / "page.webm"
        page.write_text("<!DOCTYPE html>\n<title>429 Too many requests</title>")
        with self.assertRaisesRegex(measure.MeasureError, "web page"):
            measure.info(page)

    def test_a_dark_edge_is_a_warning_and_padding_is_a_failure(self):
        def bars(y, height):
            last = {"crop_w": 720, "crop_h": height, "crop_x": 0, "crop_y": y}
            return checks.check_bars({"info": {"width": 720, "height": 1280}, "frames": [last]}, {})["status"]

        self.assertEqual(bars(0, 1280), "pass")
        self.assertEqual(bars(280, 1000), "warn")            # a night sky across the top
        self.assertEqual(bars(140, 1000), "fail")            # bars above and below

    def test_the_size_models_render_at_passes(self):
        for (width, height), expected in (((1280, 704), "pass"), ((720, 1280), "pass"), ((512, 512), "fail")):
            info = {"info": {"width": width, "height": height, "fps": 24.0}}
            self.assertEqual(checks.check_format(info, {})["status"], expected, (width, height))

    def test_wrong_format_is_not_called_broken(self):
        def row(check_id, category, status):
            return checks.result(check_id, category, check_id, status, "")

        shape, frozen = row("format", "format", "fail"), row("frozen", "technical", "fail")
        fine, weak = row("blank", "technical", "pass"), row("opening_motion", "hold", "warn")
        self.assertEqual(checks.judged([shape, fine]),
                         {"verdict": "pass", "format_verdict": "fail", "hook_verdict": "pass"})
        self.assertEqual(checks.judged([frozen, fine]),
                         {"verdict": "fail", "format_verdict": "pass", "hook_verdict": "pass"})
        self.assertEqual(checks.judged([weak, fine])["verdict"], "pass")
        self.assertEqual(checks.summary(checks.judged([shape, frozen, weak])),
                         "BROKEN, WRONG FORMAT, may lose viewers")
        info = {"info": {"width": 512, "height": 512, "fps": 24.0, "duration": 8.0}}
        self.assertEqual(checks.check_format(info, {})["category"], "format")
        self.assertEqual(checks.check_length(info, {})["category"], "format")

    def test_a_silent_render_is_broken_but_a_silent_clip_from_elsewhere_only_needs_sound(self):
        silent = {"audio": None}
        ours = checks.check_audio(silent, {"from_run": True})
        theirs = checks.check_audio(silent, {})
        self.assertEqual((ours["status"], ours["category"]), ("fail", "technical"))
        self.assertEqual((theirs["status"], theirs["category"]), ("fail", "format"))

    def test_a_silent_sound_track_from_elsewhere_is_not_broken_either(self):
        mute = {"audio": {"lufs": None, "silences": [(0.0, 6.0)]}}
        for check in (checks.check_dead_air, checks.check_opening_sound):
            self.assertEqual(check(mute, {})["status"], "skip")
            self.assertEqual(check(mute, {"from_run": True})["status"], "fail")
        probe = checks.check_length({"info": {"duration": 4.0}}, {"probe": True})
        self.assertEqual(probe["status"], "skip")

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

    def test_what_you_saw_can_be_marked_without_a_paid_look(self):
        report = cases.run_tests(self.clip, synth.spec("quiet"))
        self.assertEqual(checks.summary(report).split(",")[0], "passes free checks")
        case = cases.review(report, "looks_body", "fail", "four arms")
        self.assertEqual(cases.report_for(report["sha256"])["verdict"], "fail")       # what you saw counts
        self.assertIn("looks", report["unchecked"])                  # one mark is not a look
        self.assertEqual(cases.rerun_case(case)["state"], "ok")    # nothing has looked, so nothing disagrees
        self.assertEqual(cases.score(), [])

        report = cases.add_looks(report, looks.to_results({"findings": []}, [0.5, 1.5]), "clean")
        case = cases.save_case(report)                             # once it has looked, it is held to what was seen
        self.assertEqual(cases.rerun_case(case)["mismatches"], [("looks_body", "fail", "pass")])
        self.assertEqual(cases.score()[0]["missed"], 1)

    def test_a_report_saved_before_the_split_is_read_the_new_way(self):
        def row(check_id, status):
            return {"id": check_id, "category": "technical", "title": check_id, "status": status,
                    "detail": "", "times": []}

        old = {"video": "inbox/x.mp4", "sha256": "ab" * 32, "verdict": "fail",
               "results": [row("format", "fail"), row("audio", "fail"), row("frozen", "pass")]}
        cases.report_path(old["sha256"]).parent.mkdir(parents=True, exist_ok=True)
        cases.report_path(old["sha256"]).write_text(json.dumps(old), encoding="utf-8")
        read = cases.report_for(old["sha256"])
        self.assertEqual((read["verdict"], read["format_verdict"]), ("pass", "fail"))

    def test_your_marks_count_everywhere_including_a_flaw_of_your_own(self):
        report = cases.run_tests(self.clip, synth.spec("quiet"))
        sha = report["sha256"]
        for row in [r for r in report["results"] if r["category"] == "looks"]:
            cases.review(report, row["id"], "pass")
        cases.review(report, "loudness", "pass")
        seen = cases.report_for(sha)
        self.assertNotIn("looks", seen["unchecked"])                 # you answered everything Claude would be asked
        self.assertEqual((seen["verdict"], seen["format_verdict"], seen["flagged"]), ("pass", "pass", []))
        self.assertEqual({r["id"]: r["status"] for r in seen["results"]}["loudness"], "warn")   # the check's own answer

        cases.review(report, "other", "fail", "an extra arm at 2s")
        seen = cases.report_for(sha)
        self.assertEqual(seen["verdict"], "fail")
        self.assertEqual([(f["id"], f["title"], f["by_you"]) for f in seen["flagged"]],
                         [("other", "an extra arm at 2s", True)])

    def test_a_copy_of_a_render_keeps_what_was_expected_of_it(self):
        folder = self.runs / "r2"
        folder.mkdir()
        (folder / "run.json").write_text(json.dumps({"kind": "clip", "duration": 30}))
        shutil.copy(self.clip, folder / "clip.mp4")
        ours = cases.run_tests(folder / "clip.mp4")
        self.assertIn("duration", [f["id"] for f in ours["flagged"]])
        copy = Path(self.tmp.name) / "copy.mp4"
        shutil.copy(self.clip, copy)
        again = cases.run_tests(copy)
        self.assertEqual((again["spec"]["from_run"], again["spec"]["duration"]), (True, 30))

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

    def test_a_transcript_of_an_earlier_render_is_not_used(self):
        folder = self.clip.parent
        (folder / "run.json").write_text(json.dumps({"duration": 6, "aspect": "9:16"}))
        (folder / "plan.json").write_text(json.dumps({"lines": [{"beat": "hook", "text": "Hi", "pause_after": 0}]}))
        sound = media.extract_audio(self.clip, folder / "stt_video.wav").read_bytes()
        words = [{"word": "Hi", "start": 0.1, "end": 0.4}]
        (folder / f"heard_video_{hashlib.sha1(sound).hexdigest()[:10]}.json").write_text(json.dumps(words))
        self.assertEqual(cases.spec_for(self.clip).get("heard"), words)
        other = synth.make("good", folder)                      # a new render with different sound
        other.replace(self.clip)
        self.assertNotIn("heard", cases.spec_for(self.clip))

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


class SamplesTest(unittest.TestCase):
    """The committed list of sample videos and their cases. Nothing is downloaded here."""

    def test_every_sample_is_pinned_licensed_and_has_a_case(self):
        kept = [json.loads(p.read_text(encoding="utf-8")) for p in (cases.ROOT / "testcases").glob("*.json")]
        by_hash = {case["sha256"]: case for case in kept}
        listed = samples.listing()
        self.assertGreaterEqual(len(listed), 6)
        for item in listed:
            with self.subTest(item["file"]):
                self.assertRegex(item["sha256"], r"^[0-9a-f]{64}$")
                self.assertTrue(item["url"].startswith("https://"))
                self.assertTrue(item["license"] and item["credit"] and item["page"])
                self.assertEqual(by_hash[item["sha256"]]["video"], f"inbox/{item['file']}")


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

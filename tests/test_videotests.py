"""The test cases for videos: every free check against a planted defect, and the case corpus.
Clips are made with ffmpeg; nothing goes online."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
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

    def test_a_small_subject_is_not_a_blank_picture(self):
        def blank(luma, low, high, darkest, brightest):
            frames = [{"t": i / 8, "luma": luma, "low": low, "high": high, "min": darkest, "max": brightest}
                      for i in range(8)]
            return checks.check_blank({"frames": frames}, {})["status"]

        self.assertEqual(blank(228, 235, 235, 16, 235), "pass")     # a figure on a white wall
        self.assertEqual(blank(35, 34, 36, 16, 150), "pass")        # a face in a dim room
        self.assertEqual(blank(25, 16, 16, 16, 235), "fail")        # black with captions still on it
        self.assertEqual(blank(22, 17, 26, 1, 204), "fail")         # a near-black dropout under a watermark
        self.assertEqual(blank(31, 25, 25, 16, 245), "pass")        # a title card on near-black
        self.assertEqual(blank(235, 234, 235, 224, 236), "fail")    # plain white

        def colored(darkest, brightest, blue, red):                 # spread of each color plane
            frames = [{"t": i / 8, "luma": 58, "low": 46, "high": 71, "min": darkest, "max": brightest,
                       "umin": 128 - blue // 2, "umax": 128 + blue // 2, "vmin": 128, "vmax": 128 + red}
                      for i in range(8)]
            return checks.check_blank({"frames": frames}, {})["status"]

        self.assertEqual(colored(38, 70, 18, 47), "pass")           # a dim red scene
        self.assertEqual(colored(110, 110, 70, 115), "pass")        # drawn in color alone
        self.assertEqual(colored(38, 70, 30, 30), "fail")           # flat, with noise

    def test_one_color_under_a_caption_is_a_warning_not_a_broken_picture(self):
        def frame(i, low, high):
            return {"t": i / 8, "luma": (low + high) / 2, "low": low, "high": high, "min": 16, "max": 235}

        frames = [frame(i, 235, 235) if 8 <= i < 16 else frame(i, 40, 200) for i in range(24)]
        row = checks.check_blank({"frames": frames}, {})          # a dropout with a caption, or a title card
        self.assertEqual(row["status"], "warn")
        self.assertIn("one color", row["detail"])

    def test_a_dark_edge_is_a_warning_and_padding_is_a_failure(self):
        def bars(y, height):
            last = {"crop_w": 720, "crop_h": height, "crop_x": 0, "crop_y": y}
            return checks.check_bars({"info": {"width": 720, "height": 1280}, "frames": [last]}, {})["status"]

        self.assertEqual(bars(0, 1280), "pass")
        self.assertEqual(bars(280, 1000), "warn")            # a night sky across the top
        self.assertEqual(bars(140, 1000), "fail")            # bars above and below

        def framed(width, x, y, height, high=200):
            last = {"crop_w": width, "crop_h": height, "crop_x": x, "crop_y": y, "high": high}
            return checks.check_bars({"info": {"width": 720, "height": 1280}, "frames": [last]}, {})

        self.assertEqual(framed(702, 9, 384, 896)["status"], "warn")   # dark sky plus thin dark columns
        both = framed(720, 0, 140, 1000)
        self.assertIn("top and bottom", both["detail"])
        self.assertEqual(framed(720, 0, 140, 1000, high=30)["status"], "skip")     # too dark to tell
        self.assertEqual(framed(720, 0, 140, 1000, high=37)["status"], "fail")     # dim, but padded

    def clip(self, name: str, *args: str) -> dict:
        """What the free checks say about a clip ffmpeg makes from `args`."""
        out = Path(self.tmp.name) / f"{name}.mkv"            # a container that keeps a variable frame rate
        media.run([*args, "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", str(out)])
        spec = {"loop": True, "aspect": "9:16", "single_take": True}
        return {r["id"]: r for r in checks.run_free(measure.measure(out), spec)}

    def test_a_picture_held_by_its_timestamps_is_frozen(self):
        moving = ("-f", "lavfi", "-i", "testsrc2=size=360x640:rate=30:duration=6", "-vf")
        held = self.clip("held", *moving, "select='not(between(t,2,3.5))'")     # one frame stays up 1.5 s
        self.assertEqual(held["frozen"]["status"], "fail", held["frozen"])
        uneven = self.clip("uneven", *moving, "select='not(between(t,2,4)*mod(n,2))'")      # half the rate
        self.assertEqual(uneven["frozen"]["status"], "pass", uneven["frozen"])

    def test_one_caption_does_not_make_a_still_opening_move(self):
        still = "trim=end_frame=1,loop=loop=95:size=1,setpts=N/24/TB"
        word = self.clip("word", "-f", "lavfi", "-i", "testsrc2=size=360x640:rate=24", "-vf",
                         f"{still},drawbox=x=80:y=400:w=200:h=60:color=white:t=fill:enable='gte(t,0.5)'")
        self.assertEqual(word["opening_motion"]["status"], "fail", word["opening_motion"])

    def test_a_change_of_color_alone_is_seen(self):
        picture = ("-f", "lavfi", "-i", "color=0xc06020:size=360x640:rate=24:duration=3", "-vf")
        shapes = ("drawbox=x=40:y=100:w=120:h=200:color=0x104080:t=fill,"
                  "drawbox=x=200:y=400:w=100:h=90:color=white:t=fill")
        steady = self.clip("steady", *picture, shapes)
        self.assertEqual((steady["loop"]["status"], steady["color"]["status"]), ("pass", "pass"))
        turned = self.clip("turned", *picture, f"{shapes},hue=h=90:enable='gt(t,1.5)'")     # same brightness
        self.assertEqual((turned["loop"]["status"], turned["color"]["status"]), ("fail", "warn"))
        splash = self.clip("splash", *picture,          # something of another color comes into view
                           f"{shapes},drawbox=x=0:y=480:w=200:h=160:color=0x20a0c0:t=fill:enable='gt(t,1.5)'")
        self.assertEqual(splash["color"]["status"], "pass", splash["color"])

    def test_a_very_slow_drift_is_a_warning_not_a_failure(self):
        def frozen(step, half_second):
            moments = [(0.0, [step] + [half_second] * 11) for _ in range(144)]
            m = {"info": {"duration": 6.0}, "rate": 24.0, "start": 0.0, "moments": moments,
                 "first": bytes(36 * 64 * 3), "last": bytes([moved]) * (36 * 64 * 3)}
            return checks.check_frozen(m, {})["status"]

        moved = 20
        self.assertEqual(frozen(0.2, 1.5), "warn")           # creeping: more has changed the longer you wait
        self.assertEqual(frozen(0.05, 0.05), "fail")         # one picture held
        moved = 1                                            # keyframes pumping in a held picture: it ends as it began
        self.assertEqual(frozen(0.2, 1.5), "fail")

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
        case = cases.review(report, "loudness", "")                 # a mark can be taken back
        self.assertEqual((case["reviews"], cases.rerun_case(case)["state"], cases.score()), ({}, "ok", []))
        self.assertEqual(cases.report_for(report["sha256"])["unchecked"], report["unchecked"])
        self.clip.write_bytes(b"changed")
        self.assertEqual(cases.rerun_case(case)["state"], "missing")

    def test_marking_a_case_keeps_what_was_asked_of_its_video(self):
        clip = Path(self.tmp.name) / "inbox" / "clip.mp4"                  # not in a run folder
        clip.parent.mkdir()
        shutil.copy(self.clip, clip)
        cases.save_case(cases.run_tests(clip, {"single_take": True}))
        report = cases.run_tests(clip)                                      # tested again, with nothing said
        self.assertTrue(report["spec"]["single_take"])
        case = cases.review(report, "looks_text", "fail", "garbled")
        self.assertTrue(case["spec"]["single_take"])
        self.assertEqual(cases.rerun_case(case)["state"], "ok")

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

    def test_a_fitted_cut_is_judged_by_where_its_words_were_put(self):
        folder = self.clip.parent
        (folder / "run.json").write_text(json.dumps({"duration": 6, "aspect": "9:16"}))
        (folder / "plan.json").write_text(json.dumps({"lines": [{"beat": "hook", "text": "Hi there",
                                                                "pause_after": 0}]}))
        final = folder / "final_joe.mp4"
        shutil.copy(self.clip, final)
        voice = media.extract_audio(self.clip, folder / "voice.wav", rate=44100)
        sound = media.extract_audio(voice, folder / "stt_track.wav").read_bytes()
        words = [{"word": "Hi", "start": 1.0, "end": 1.4}, {"word": "there", "start": 2.0, "end": 2.6},
                 {"word": "gone", "start": 4.0, "end": 4.2}]                 # in no piece: left out of the cut
        (folder / f"heard_track_{hashlib.sha1(sound).hexdigest()[:10]}.json").write_text(json.dumps(words))
        before = time.time() - 60
        for path in (voice, self.clip):
            os.utime(path, (before, before))
        os.utime(final, (before + 10, before + 10))
        pieces = [{"src_start": 0.9, "src_end": 1.5, "at": 0.2, "tempo": 1.0},
                  {"src_start": 1.9, "src_end": 2.7, "at": 3.0, "tempo": 2.0}]
        report = folder / "sync_report.json"
        report.write_text(json.dumps({"fitted": True, "pieces": pieces, "voice_source": "voice.wav"}))
        spec = cases.spec_for(final)
        self.assertEqual([(w["word"], w["start"], w["end"]) for w in spec["heard"]],
                         [("Hi", 0.3, 0.7), ("there", 3.05, 3.35)])
        self.assertTrue(spec["heard_placed"])
        os.utime(report, (before, before))              # the record of an earlier cut: not the voice as it was
        self.assertNotIn("heard", cases.spec_for(final))
        report.write_text(json.dumps({"fitted": False, "pieces": []}))       # an unfitted cut plays the track
        self.assertEqual([w["start"] for w in cases.spec_for(final)["heard"]], [1.0, 2.0, 4.0])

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

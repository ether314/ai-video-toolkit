"""The web page's server: who may use it, what costs money, and a whole flow through it.
Runs against the local mock of the paid services. No network, no spend."""
from __future__ import annotations

import http.client
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import mock_server as mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
HAVE_CV = all(importlib.util.find_spec(name) for name in ("cv2", "numpy"))
from videotests import synth  # noqa: E402
from vlogkit import config  # noqa: E402
from webui import flow  # noqa: E402
from webui.server import App, serve  # noqa: E402


def ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args], check=True)


class StudioTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        tmp = Path(cls.tmp.name)
        ffmpeg("-f", "lavfi", "-i", "testsrc2=size=512x512:rate=1", "-frames:v", "1", str(tmp / "face.png"))
        ffmpeg("-f", "lavfi", "-i", "testsrc2=size=720x1280:rate=12", "-f", "lavfi", "-i", "sine=frequency=330",
               "-t", "30", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac",
               str(tmp / "mock.mp4"))
        cls.face = (tmp / "face.png").read_bytes()
        cls.video = (tmp / "mock.mp4").read_bytes()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.work = Path(work.name)
        old_env, old_runs = dict(os.environ), config.RUNS_DIR
        self.addCleanup(lambda: (os.environ.clear(), os.environ.update(old_env), setattr(config, "RUNS_DIR", old_runs)))
        self.mock, self.state, base = mock.start(self.video)
        self.addCleanup(lambda: (self.mock.shutdown(), self.mock.server_close()))
        os.environ.update(
            VLOG_TEST_MODE="1", OPENROUTER_API_ORIGIN=base, CARTESIA_API_ORIGIN=base,
            OPENROUTER_API_KEY=mock.OR_KEY, CARTESIA_API_KEY=mock.CARTESIA_KEY, VLOG_POLL_INTERVAL="0.05",
            VLOG_X264_PRESET="ultrafast", VLOG_ENV_FILE=str(self.work / "no.env"),
            VLOG_RUNS_DIR=str(self.work / "runs"), TRENDS_DATA_DIR=str(self.work / "trends"),
            VTEST_CASES_DIR=str(self.work / "cases"), VTEST_REPORTS_DIR=str(self.work / "reports"),
            VTEST_INBOX_DIR=str(self.work / "inbox"), STUDIO_UPLOADS_DIR=str(self.work / "uploads"),
            STUDIO_LOGS_DIR=str(self.work / "logs"),
            ASSETS_DIR=str(self.work / "library"),
        )
        os.environ.pop("CARTESIA_VOICE_ID", None)
        config.RUNS_DIR = self.work / "runs"
        self.app = App()
        self.server = serve(self.app, 0)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(lambda: (self.server.shutdown(), self.server.server_close()))

    # ----------------------------------------------------------------- helpers
    def request(self, method, path, body=None, headers=None, token=True):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=120)
        sent = {"Host": f"127.0.0.1:{self.port}", **(headers or {})}
        if method == "POST" and token:
            sent.setdefault("X-Studio-Token", self.app.token)
        if isinstance(body, dict):
            body = json.dumps(body).encode()
        connection.request(method, path, body=body, headers=sent)
        reply = connection.getresponse()
        data = reply.read()
        connection.close()
        return reply.status, dict(reply.getheaders()), data

    def get(self, path):
        status, _, data = self.request("GET", path)
        self.assertEqual(status, 200, data)
        return json.loads(data)

    def post(self, path, body, expect=200):
        status, _, data = self.request("POST", path, body)
        self.assertEqual(status, expect, data)
        return json.loads(data)

    def finish_job(self, job):
        deadline = time.monotonic() + 600          # captioning 30 seconds of video takes minutes on a busy machine
        while time.monotonic() < deadline:
            job = self.get(f"/api/job?id={job['id']}")
            if job["state"] != "running":
                return job
            time.sleep(0.1)
        self.fail("job did not finish")

    def step(self, name, run=None, **options):
        request = {"step": name, "run": run, "options": options}
        quote = self.post("/api/quote", request)
        job = self.finish_job(self.post("/api/start", {**request, "quote_id": quote.get("quote_id")}))
        self.assertEqual(job["state"], "done", "\n".join(job["lines"]))
        return quote, job

    def new_run(self):
        status, _, data = self.request("POST", "/api/upload?kind=face&name=me.png", self.face)
        self.assertEqual(status, 200, data)
        _, job = self.step("plan", face=json.loads(data)["face"], mode="sample")
        return job["result"]["run"]

    # ----------------------------------------------------------------- tests
    def test_only_its_own_page_may_use_it(self):
        self.assertEqual(self.request("GET", "/api/status", headers={"Host": "evil.example"})[0], 403)
        body = {"text": "#x"}
        self.assertEqual(self.request("POST", "/api/trends/paste", body, token=False)[0], 403)
        self.assertEqual(self.request("POST", "/api/trends/paste", body, {"X-Studio-Token": "wrong"})[0], 403)
        self.assertEqual(self.request("POST", "/api/trends/paste", body, {"Origin": "https://evil.example"})[0], 403)
        self.assertFalse((self.work / "trends").exists())
        status, headers, page = self.request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn(self.app.token.encode(), page)
        self.assertIn("default-src 'self'", headers["Content-Security-Policy"])
        self.assertNotIn(mock.OR_KEY.encode(), self.request("GET", "/api/status")[2])

    def test_files_cannot_be_reached_outside_their_folders(self):
        run = self.new_run()
        (self.work / "runs" / run / ".env").write_text("SECRET=1")
        (self.work / "secret.txt").write_text("SECRET=1")
        for path in (f"/files/runs/{run}/../../secret.txt", f"/files/runs/{run}/..%2F..%2Fsecret.txt",
                     "/files/runs/..%2F/secret.txt", "/files/inbox/..%2Fsecret.txt", f"/files/runs/{run}/.env",
                     "/static/../server.py", "/static/..%2Fserver.py"):
            status, _, data = self.request("GET", path)
            self.assertEqual(status, 404, path)
            self.assertNotIn(b"SECRET", data)
        link = self.work / "runs" / run / "link.txt"
        try:
            link.symlink_to(self.work / "secret.txt")
        except OSError:
            return                                      # no symlinks on this system
        self.assertEqual(self.request("GET", f"/files/runs/{run}/link.txt")[0], 404)

    def test_paid_steps_need_the_quote_that_was_shown(self):
        run = self.new_run()
        self.post("/api/start", {"step": "voice", "run": run, "options": {}}, expect=402)
        quote = self.post("/api/quote", {"step": "voice", "run": run, "options": {}})
        self.assertTrue(quote["paid"])
        # a quote for one thing does not buy another
        self.post("/api/start", {"step": "critique", "run": run, "options": {}, "quote_id": quote["quote_id"]}, expect=402)
        self.assertEqual((self.state.tts, self.state.video_payloads, self.state.chat), ([], [], []))

    def test_a_whole_vlog_through_the_page(self):
        run = self.new_run()
        state = lambda: {s["id"]: s["state"] for s in self.get(f"/api/run?id={run}")["stages"]}  # noqa: E731
        self.assertEqual((state()["plan"], state()["voice"], state()["video"]), ("done", "ready", "blocked"))

        quote, _ = self.step("voice", run)
        self.post("/api/start", {"step": "voice", "run": run, "options": {}, "quote_id": quote["quote_id"]}, expect=402)
        free, _ = self.step("direct", run, claude=False)
        self.assertFalse(free["paid"])
        quote, job = self.step("video", run)
        self.assertEqual((quote["usd"], len(self.state.video_payloads)), (2.4, 1))
        self.assertTrue(any("Testing muse_raw.mp4" in line for line in job["lines"]), job["lines"])
        self.step("finish", run, stt=False)

        self.assertEqual({state()[k] for k in ("plan", "voice", "direct", "video", "finish", "tests")}, {"done"})
        tests = self.get("/api/tests")
        self.assertEqual(len(tests["cases"]), 3)                   # the render and both finished cuts

        # A video can be played with seeking.
        status, headers, data = self.request("GET", f"/files/runs/{run}/muse_raw.mp4", headers={"Range": "bytes=4-11"})
        self.assertEqual((status, data), (206, self.video[4:12]))
        self.assertEqual(headers["Content-Range"], f"bytes 4-11/{len(self.video)}")

        # A review is kept, and editing the script marks everything made from it as out of date.
        ref = f"runs/{run}/muse_raw.mp4"
        self.post("/api/tests/review", {"video": ref, "check": "loop", "should_be": "pass", "note": "fine"})
        self.assertEqual(self.get(f"/api/report?video={ref}")["case"]["reviews"]["loop"]["should_be"], "pass")
        time.sleep(0.02)
        plan = json.loads(self.get(f"/api/text?id={run}&name=plan.json")["text"])
        plan["lines"][0]["text"] = "A new first line."
        self.assertTrue(self.post("/api/save", {"run": run, "name": "plan.json", "text": json.dumps(plan)})["saved"])
        after = state()
        self.assertEqual({after[k] for k in ("voice", "direct", "video", "finish")}, {"stale"})

        # Paying for a new render never throws the old one away.
        self.step("video", run)
        kept = list((self.work / "runs" / run / "previous").glob("*-muse_raw.mp4"))
        self.assertEqual(len(kept), 1)

    def test_what_the_page_sends_is_checked(self):
        run = self.new_run()
        for body in ({"run": run, "name": "run.json", "text": "{}"}, {"run": run, "name": "plan.json", "text": "{}"},
                     {"run": "../x", "name": "plan.json", "text": "{}"},
                     {"run": run, "name": "../../x.json", "text": "{}"}):
            self.post("/api/save", body, expect=400)
        for request in ({"step": "rm", "run": run}, {"step": "finish", "run": run, "options": {"source": "/etc/passwd"}},
                        {"step": "video", "run": run, "options": {"audio_url": "file:///etc/passwd"}},
                        {"step": "plan", "options": {"face": "../../face.png"}},
                        {"step": "looks", "video": "inbox/../../x.mp4"}):
            status, _, data = self.request("POST", "/api/quote", request)
            self.assertIn(status, (400, 404), (request, data))
        for kind, body in (("face", b"#EXTM3U\nfile:///etc/passwd\n"), ("video", b"#EXTM3U\nfile:///etc/passwd\n")):
            status, _, _ = self.request("POST", f"/api/upload?kind={kind}&name=x.{'png' if kind == 'face' else 'mp4'}", body)
            self.assertEqual(status, 400, kind)
        self.assertEqual(list((self.work / "inbox").glob("*")), [])
        status, _, data = self.request("POST", "/api/upload?kind=video&name=..%2F..%2Fclip.mp4", self.video)
        self.assertEqual(status, 200, data)
        self.assertRegex(json.loads(data)["video"], r"^inbox/clip-[0-9a-f]{8}\.mp4$")

    def test_a_review_that_fails_is_not_reported_as_done(self):
        status, _, data = self.request("POST", "/api/upload?kind=video&name=clip.mp4", self.video)
        self.assertEqual(status, 200, data)
        ref = json.loads(data)["video"]
        request = {"step": "looks", "video": ref}
        os.environ["OPENROUTER_API_KEY"] = "not-the-key"
        quote = self.post("/api/quote", request)
        job = self.finish_job(self.post("/api/start", {**request, "quote_id": quote["quote_id"]}))
        self.assertEqual(job["state"], "failed", job["lines"])
        os.environ["OPENROUTER_API_KEY"] = mock.OR_KEY
        self.step_video("looks", ref)                              # a review that ran is done, whatever it found

    def step_video(self, name, ref):
        request = {"step": name, "video": ref}
        quote = self.post("/api/quote", request)
        job = self.finish_job(self.post("/api/start", {**request, "quote_id": quote["quote_id"]}))
        self.assertEqual(job["state"], "done", "\n".join(job["lines"]))

    def test_a_wrong_shape_is_told_apart_from_a_broken_video(self):
        wide = synth.make("good", self.work)
        landscape = wide.with_name("wide.mp4")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(wide), "-vf", "scale=1280:720", "-c:a", "copy",
                        str(landscape)], check=True)
        status, _, data = self.request("POST", "/api/upload?kind=video&name=wide.mp4", landscape.read_bytes())
        self.assertEqual(status, 200, data)
        ref = json.loads(data)["video"]
        self.post("/api/tests/run", {"video": ref})
        row = next(v for v in self.get("/api/tests")["videos"] if v["video"] == ref)
        self.assertEqual((row["verdict"], row["format_verdict"]), ("pass", "fail"), row)
        self.assertEqual((row["problems"], row["format_problems"]), ([], ["Size and shape"]))
        kept = self.get("/api/assets?format=fail")["assets"]
        self.assertEqual((len(kept), kept[0]["problems"], kept[0]["format_problems"]), (1, [], ["Size and shape"]))
        self.assertEqual(self.get("/api/assets?verdict=fail")["assets"], [])

    def test_a_video_with_a_hashtag_in_its_name_plays(self):
        (self.work / "inbox").mkdir()
        (self.work / "inbox" / "cat dance #fyp.mp4").write_bytes(self.video)
        url = self.get("/api/report?video=inbox%2Fcat%20dance%20%23fyp.mp4")["url"]
        self.assertEqual(self.request("GET", url, headers={"Range": "bytes=0-3"})[0], 206)

    def test_a_clip_that_would_send_a_photo_says_so(self):
        _, _, data = self.request("POST", "/api/upload?kind=face&name=me.png", self.face)
        theme = self.get("/api/trends")["themes"][0]["id"]
        for face, sends in (("", False), (json.loads(data)["face"], True)):
            _, job = self.step("clip", theme=theme, face=face, duration=5)
            price = self.post("/api/quote", {"step": "video", "run": job["result"]["run"], "options": {}})["price"]
            self.assertEqual("face photo" in price, sends, price)
            time.sleep(1.1)                                        # run folders are named by the second

    def test_a_step_that_rewrites_the_prompt_keeps_what_was_there(self):
        run = self.new_run()
        self.step("voice", run)
        self.step("direct", run, claude=False)
        self.post("/api/save", {"run": run, "name": "video_prompt.txt", "text": "my own words"})
        self.step("direct", run, claude=False)
        folder = self.work / "runs" / run
        self.assertNotEqual((folder / "video_prompt.txt").read_text(encoding="utf-8"), "my own words")
        kept = [p.read_text(encoding="utf-8") for p in (folder / "previous").glob("*-video_prompt.txt")]
        self.assertIn("my own words", kept)
        price = self.post("/api/quote", {"step": "video", "run": run, "options": {"allow_native_voice": True}})
        self.assertIn("Claude rewrites the prompt", price["price"])

    def test_finish_is_judged_by_the_newest_cuts(self):
        run = self.new_run()
        folder = self.work / "runs" / run
        now = time.time()

        def made(name, age):
            (folder / name).write_bytes(b"x")
            os.utime(folder / name, (now - age, now - age))

        for name, age in (("plan.json", None), ("voice.wav", 500), ("muse_raw.mp4", 400), ("final_native.mp4", 300),
                          ("retouch.json", 250), ("muse_edit.mp4", 200), ("final_native_edit.mp4", 100)):
            if age is None:
                os.utime(folder / name, (now - 600, now - 600))
            else:
                made(name, age)
        finish = lambda: next(s for s in flow.describe(run)["stages"] if s["id"] == "finish")["state"]  # noqa: E731
        self.assertNotEqual(finish(), "stale")          # the older plain cut does not matter any more
        made("muse_edit.mp4", 50)                       # repaired again after the cuts were made
        self.assertEqual(finish(), "stale")

    @unittest.skipUnless(HAVE_CV, "numpy and opencv-python are optional")
    def test_retouching_from_the_page_and_finishing_the_repaired_copy(self):
        run = self.new_run()
        self.step("voice", run)
        self.step("direct", run, claude=False)
        self.step("video", run)
        state = lambda: {s["id"]: s["state"] for s in self.get(f"/api/run?id={run}")["stages"]}  # noqa: E731
        example = self.get(f"/api/text?id={run}&name=retouch.json")
        self.assertFalse(example["saved"])
        self.post("/api/save", {"run": run, "name": "retouch.json", "text": json.dumps({"cut": {"from": 60, "to": 72}})})
        self.assertTrue(self.get(f"/api/text?id={run}&name=retouch.json")["saved"])
        quote, _ = self.step("retouch", run)
        self.assertFalse(quote["paid"])
        self.assertEqual(state()["retouch"], "done")
        self.step("finish", run, stt=False, source="muse_edit.mp4")
        folder = self.work / "runs" / run
        self.assertEqual(sorted(p.name for p in folder.glob("final_*.mp4")),
                         ["final_joe_edit.mp4", "final_native_edit.mp4"])
        self.assertEqual(state()["finish"], "done")

    def test_a_trend_clip_with_no_face(self):
        themes = self.get("/api/trends")["themes"]
        _, job = self.step("clip", theme=themes[0]["id"], duration=5)
        run = job["result"]["run"]
        self.step("video", run)
        payload = self.state.video_payloads[-1]
        self.assertNotIn("input_references", payload)
        self.assertEqual(payload["duration"], 5)
        self.assertEqual({s["id"]: s["state"] for s in self.get(f"/api/run?id={run}")["stages"]}["video"], "done")


if __name__ == "__main__":
    unittest.main()

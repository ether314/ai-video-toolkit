"""The web page's server: who may use it, what costs money, and a whole flow through it.
Runs against the local mock of the paid services. No network, no spend."""
from __future__ import annotations

import http.client
import importlib.util
import json
import os
import shutil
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
from assetlib import library  # noqa: E402
from trends.records import Signal  # noqa: E402
from videotests import cases, synth  # noqa: E402
from vlogkit import config  # noqa: E402
from webui import actions, flow, uploads  # noqa: E402
from webui.jobs import Jobs  # noqa: E402
from webui.server import App, plain_line, serve  # noqa: E402


def ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args], check=True)


# What only a browser can show: run by node, it prints what the page did, as JSON.
PAGE_WALK = """
const { chromium } = require("playwright");
const [base, run] = process.argv.slice(1);
(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage({ colorScheme: "dark", viewport: { width: 390, height: 844 } });
  const seen = { errors: [] };
  page.on("pageerror", (e) => seen.errors.push(String(e)));
  const go = async (hash) => { await page.goto(`${base}/${hash}`); await page.waitForTimeout(1500); };
  const toast = () => page.locator("#toast:not([hidden])").textContent();
  const button = (name) => page.getByRole("button", { name, exact: true });
  const line = () => page.locator("table textarea").first();

  await go("#/flow");
  await page.locator(".list .item").first().click(); await page.waitForTimeout(1500);
  seen.titleTop = await page.evaluate(() => document.querySelector("h1").getBoundingClientRect().top);

  await go(`#/flow/${run}/plan`);
  await line().fill("Typed and not saved.");
  await go(`#/flow/${run}/voice`);
  await button("Record again").click();
  seen.refused = await toast();
  await go(`#/flow/${run}/plan`);
  seen.draft = await line().inputValue();
  await button("Discard").click(); await page.waitForTimeout(1500);

  await go(`#/flow/${run}/video`);
  await button("Render").click();
  await page.locator("#confirm[open]").waitFor();
  seen.warning = await page.locator("#confirm-warning").textContent();
  seen.yes = await page.locator("#confirm-yes").textContent();
  seen.contrast = await page.locator("#confirm-yes").evaluate((el) => {
    const light = (c) => c.match(/[0-9.]+/g).slice(0, 3).map((v) => v / 255)
      .map((v) => (v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4))
      .reduce((sum, v, i) => sum + v * [0.2126, 0.7152, 0.0722][i], 0);
    const style = getComputedStyle(el), a = light(style.color), b = light(style.backgroundColor);
    return (Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05);
  });
  await page.goBack(); await page.waitForTimeout(800);
  seen.dialogAfterBack = await page.locator("#confirm[open]").count();

  await go(`#/flow/${run}/finish`);
  await page.getByLabel("Show the input photo at the end").uncheck();
  await go("#/tests");
  await page.locator("input[type=file]").setInputFiles([]);
  await page.evaluate(() => { document.getElementById("toast").hidden = true; });
  await page.locator("input[type=file]").dispatchEvent("change"); await page.waitForTimeout(500);
  seen.emptyPicker = await page.locator("#toast:not([hidden])").count();
  await go(`#/flow/${run}/finish`);
  seen.receipt = await page.getByLabel("Show the input photo at the end").isChecked();

  await go("#/trends");
  seen.themeListed = await page.getByText("Saved long ago").count();
  seen.widths = [await page.evaluate(() => document.documentElement.scrollWidth)];
  console.log(JSON.stringify(seen));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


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
        self.assertEqual((row["problems"], row["format_problems"]), ([], ["Size, shape or frame rate is off"]))
        kept = self.get("/api/assets?format=fail")["assets"]
        self.assertEqual((len(kept), kept[0]["problems"], kept[0]["format_problems"]), (1, [], ["Size, shape or frame rate is off"]))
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


    # ----------------------------------------------------------------- helpers for the tests below
    def stages(self, run):
        return {s["id"]: s for s in self.get(f"/api/run?id={run}")["stages"]}

    def states(self, run, *ids):
        found = self.stages(run)
        return [found[i]["state"] for i in ids]

    def written_run(self):
        """A run with its voice recorded and its prompt written, which is free apart from the stand-in's voice."""
        run = self.new_run()
        self.step("voice", run)
        self.step("direct", run, claude=False)
        return run

    def text_of(self, run, name):
        return self.get(f"/api/text?id={run}&name={name}")["text"]

    def edit_plan(self, run, change):
        time.sleep(0.02)
        plan = json.loads(self.text_of(run, "plan.json"))
        change(plan)
        return self.post("/api/save", {"run": run, "name": "plan.json", "text": json.dumps(plan)})

    def quoted(self, step, run, **options):
        return self.post("/api/quote", {"step": step, "run": run, "options": options})

    def pretend(self, run, name, data=b"x"):
        """A file a paid or slow step would have made, where the test does not need it to play."""
        time.sleep(0.02)
        (self.work / "runs" / run / name).write_bytes(data)

    # ----------------------------------------------------------------- paid clicks and out-of-date inputs
    def test_a_paid_render_says_when_it_would_buy_the_old_script(self):
        run = self.written_run()
        before = self.quoted("video", run)
        self.assertEqual(before["warning"], "")
        self.edit_plan(run, lambda plan: plan["lines"][0].update(text="A new first line."))
        for step in ("video", "probe", "direct"):
            self.assertIn("OLD", self.quoted(step, run)["warning"], step)
        # a price shown before the edit does not buy after it
        self.post("/api/start", {"step": "video", "run": run, "options": {}, "quote_id": before["quote_id"]}, expect=402)
        self.assertEqual(self.state.video_payloads, [])
        render = self.stages(run)["video"]                     # never rendered: still not silent about it
        self.assertEqual(render["state"], "ready")
        self.assertIn("Voice", render["why"])
        self.step("voice", run)
        self.assertIn("OLD prompt", self.quoted("video", run)["warning"])
        self.step("direct", run, claude=False)
        self.assertEqual(self.quoted("video", run)["warning"], "")

    def test_a_theme_is_never_written_over(self):
        self.post("/api/trends/theme", {"name": "Mine", "description": "first"})
        refused = self.post("/api/trends/theme", {"name": "  mine ", "description": "second"}, expect=400)
        self.assertIn("already", refused["error"])
        kept = [t for t in self.get("/api/trends")["themes"] if t["name"] == "Mine"]
        self.assertEqual([t["description"] for t in kept], ["first"])

    def test_the_voice_price_names_claude_only_when_it_will_be_asked(self):
        run = self.new_run()
        self.assertIn("Claude", self.quoted("voice", run)["price"])
        self.assertNotIn("Claude", self.quoted("voice", run, trim=False)["price"])

    def test_a_price_that_rose_after_it_was_shown_buys_nothing(self):
        run = self.written_run()
        shown = self.quoted("video", run)
        self.assertEqual(shown["usd"], 2.4)
        self.state.price = "0.20"
        job = self.finish_job(self.post("/api/start", {"step": "video", "run": run, "options": {},
                                                 "quote_id": shown["quote_id"]}))
        self.assertEqual((job["state"], self.state.video_payloads), ("failed", []), job["lines"])
        self.assertTrue(any("--max-usd" in line for line in job["lines"]), job["lines"])
        self.assertEqual(self.stages(run)["video"]["state"], "failed")
        again = self.quoted("video", run)                        # the next price shown is the new one
        self.assertEqual(again["usd"], 6.0)
        self.finish_job(self.post("/api/start", {"step": "video", "run": run, "options": {}, "quote_id": again["quote_id"]}))
        self.assertEqual(len(self.state.video_payloads), 1)

    def test_a_failed_job_shows_until_its_stage_is_made_again(self):
        run = self.written_run()
        self.pretend(run, "muse_raw.mp4")
        ended = lambda: [{"id": "x", "step": "video", "state": "failed", "ended": time.time(), "exit": 1}]  # noqa: E731
        time.sleep(0.02)
        failed = ended()
        shown = lambda: {s["id"]: s["state"] for s in flow.describe(run, failed)["stages"]}["video"]  # noqa: E731
        self.assertEqual(shown(), "failed")                      # the old render is still there
        self.pretend(run, "muse_raw.mp4", b"y")                  # made again, say from a terminal
        self.assertEqual(shown(), "done")

    def test_a_collect_that_finds_nothing_to_collect_buys_nothing(self):
        run = self.written_run()
        self.pretend(run, "video.job.json", b"{}")
        job = actions.build("video", run, None, {})
        self.assertEqual((job["paid"], job["price"][:5]), (False, "free:"))
        (self.work / "runs" / run / "video.job.json").unlink()          # collected meanwhile, from a terminal
        ran = subprocess.run([sys.executable, str(ROOT / job["script"]), *job["args"]], cwd=ROOT, timeout=300,
                             stdin=subprocess.DEVNULL, capture_output=True, text=True)
        self.assertNotEqual(ran.returncode, 0, ran.stdout)
        self.assertIn("Refusing to spend", ran.stderr)
        self.assertEqual(self.state.video_payloads, [])

    def test_a_render_that_is_set_aside_keeps_its_time(self):
        run = self.written_run()
        self.pretend(run, "muse_raw.mp4")
        os.utime(self.work / "runs" / run / "muse_raw.mp4", (1_700_000_000, 1_700_000_000))
        actions.keep_previous({"args": ["video"], "paid": True}, run)
        kept = list((self.work / "runs" / run / "previous").glob("*-muse_raw.mp4"))
        self.assertEqual([int(p.stat().st_mtime) for p in kept], [1_700_000_000])

    def test_finishing_a_repair_older_than_the_render_says_so(self):
        run = self.written_run()
        self.pretend(run, "muse_edit.mp4")
        self.pretend(run, "muse_raw.mp4")
        self.assertIn("OLD picture", self.quoted("finish", run, source="muse_edit.mp4")["warning"])
        self.assertEqual(self.quoted("finish", run, source="muse_raw.mp4")["warning"], "")

    def test_a_prompt_without_the_new_line_is_flagged_even_when_it_was_edited_last(self):
        run = self.written_run()
        self.edit_plan(run, lambda plan: plan["lines"][0].update(text="A new first line."))
        self.step("voice", run)
        time.sleep(0.02)
        old = self.text_of(run, "video_prompt.txt")
        self.post("/api/save", {"run": run, "name": "video_prompt.txt", "text": old + "\nKeep the light warm."})
        self.assertIn("line 1", self.quoted("video", run)["warning"])

    def test_a_caption_card_does_not_put_the_paid_steps_out_of_date(self):
        run = self.written_run()
        self.pretend(run, "muse_raw.mp4")
        self.pretend(run, "final_native.mp4")
        steps = ("voice", "direct", "video", "finish")
        self.assertEqual(self.states(run, *steps), ["done"] * 4)
        self.edit_plan(run, lambda plan: plan["captions"][0].update(text="NEW CARD"))
        self.assertEqual(self.states(run, *steps), ["done", "done", "done", "stale"])
        self.assertEqual(self.quoted("video", run)["warning"], "")
        self.assertEqual(self.quoted("finish", run)["warning"], "")
        self.edit_plan(run, lambda plan: plan["lines"][0].update(pause_after=1.5))
        self.assertEqual(self.states(run, *steps), ["stale"] * 4)
        self.assertIn("Voice", self.stages(run)["video"]["why"])

    def test_a_script_changed_outside_the_page_counts_whole(self):
        run = self.written_run()
        self.edit_plan(run, lambda plan: plan["captions"][0].update(text="NEW CARD"))
        path = self.work / "runs" / run / "plan.json"
        time.sleep(0.02)
        path.write_text(path.read_text(encoding="utf-8").replace("NEW CARD", "BY HAND"), encoding="utf-8")
        self.assertEqual(self.states(run, "voice", "direct"), ["stale", "stale"])

    def test_saving_an_unchanged_prompt_keeps_it_as_checked(self):
        run = self.written_run()
        self.pretend(run, "muse_raw.mp4")
        self.edit_plan(run, lambda plan: plan["lines"][0].update(visual="They wave."))
        self.assertEqual(self.states(run, "voice", "direct", "video"), ["done", "stale", "stale"])
        prompt = self.text_of(run, "video_prompt.txt")
        answer = self.post("/api/save", {"run": run, "name": "video_prompt.txt", "text": prompt})
        self.assertIn("checked", " ".join(answer["notes"]))
        self.assertEqual(self.states(run, "direct", "video"), ["done", "done"])
        self.edit_plan(run, lambda plan: plan["lines"][0].update(visual="They nod."))
        self.assertEqual(self.states(run, "direct"), ["stale"])
        # a voice recorded again with the lines where they were changes nothing in the prompt
        time.sleep(0.02)
        self.step("voice", run)
        self.assertEqual(self.states(run, "direct"), ["stale"])
        answer = self.post("/api/save", {"run": run, "name": "video_prompt.txt", "text": prompt})
        self.assertIn("checked", " ".join(answer["notes"]))
        self.assertEqual(self.states(run, "direct"), ["done"])
        # one whose lines now start elsewhere leaves the prompt's times wrong, however often it is saved
        self.edit_plan(run, lambda plan: plan["lines"][0].update(pause_after=1.5))
        self.step("voice", run)
        answer = self.post("/api/save", {"run": run, "name": "video_prompt.txt", "text": prompt})
        self.assertIn("other times", " ".join(answer["notes"]))
        self.assertEqual(self.states(run, "direct"), ["stale"])
        self.assertIn("OLD prompt", self.quoted("video", run)["warning"])
        # not once the words have changed: that prompt says the old line
        self.edit_plan(run, lambda plan: plan["lines"][0].update(text="A new first line."))
        self.step("voice", run)
        answer = self.post("/api/save", {"run": run, "name": "video_prompt.txt", "text": prompt})
        self.assertIn("line 1", " ".join(answer["notes"]))
        self.assertEqual(self.states(run, "direct"), ["stale"])
        # a byte-order mark, as Notepad adds, does not turn an unchanged save into a rewrite
        path = self.work / "runs" / run / "video_prompt.txt"
        path.write_text(prompt, encoding="utf-8-sig")
        self.assertEqual(self.post("/api/save", {"run": run, "name": "video_prompt.txt", "text": prompt})["saved"], False)

    def test_a_script_of_the_wrong_shape_does_not_take_the_page_down(self):
        run = self.new_run()
        (self.work / "runs" / run / "plan.json").write_text('[{"text": "just the lines"}]', encoding="utf-8")
        self.assertEqual([r["id"] for r in self.get("/api/runs")["runs"]], [run])
        self.assertIn("plan", self.stages(run))

    def test_claudes_review_of_the_keyframes_is_shown_on_the_render(self):
        run = self.written_run()
        self.pretend(run, "muse_raw.mp4", self.video)
        _, job = self.step("critique", run)
        render = self.stages(run)["video"]
        self.assertEqual((render["state"], render["job"]), ("done", job["id"]))
        self.assertEqual((render["critique"]["problems"], render["critique"]["revised"], render["critique"]["old"]),
                         (["reveal a bit slow"], "REVISED MOCK PROMPT", False))
        self.assertLessEqual({"critique.json", "video_prompt.revised.txt"}, {f["name"] for f in render["files"]})
        # once the prompt has been written again, the revised one belongs to the prompt before it
        self.assertFalse(render["critique"]["overtaken"])
        time.sleep(0.02)
        self.post("/api/save", {"run": run, "name": "video_prompt.txt",
                                "text": self.text_of(run, "video_prompt.txt") + "\nKeep the light warm."})
        self.assertTrue(self.stages(run)["video"]["critique"]["overtaken"])

    # ----------------------------------------------------------------- what the page shows meanwhile
    def test_a_running_render_is_not_an_interrupted_one_and_half_written_videos_are_left_out(self):
        run = self.written_run()
        self.pretend(run, "muse_raw.mp4")
        self.pretend(run, "video.job.json", b"{}")
        job = {"id": "j", "step": "video", "state": "running", "started": time.time()}
        self.assertEqual(flow.describe(run)["pending"]["video"], True)          # nothing running: collect it
        self.assertEqual(flow.describe(run, [job])["pending"]["video"], False)
        job = dict(job, step="retouch")
        self.pretend(run, "muse_edit.mp4")

        def listed(job):
            stages = {s["id"]: s for s in flow.describe(run, [job])["stages"]}
            return ([f["name"] for f in stages["retouch"]["files"]], [v["name"] for v in stages["tests"]["videos"]])

        self.assertEqual(listed(job), ([], ["muse_raw.mp4"]))
        self.assertEqual(listed(dict(job, written=True)), (["muse_edit.mp4"], ["muse_edit.mp4", "muse_raw.mp4"]))

    def test_pages_answer_while_a_video_is_being_tested(self):
        run = self.new_run()
        status, _, data = self.request("POST", "/api/upload?kind=video&name=clip.mp4", self.video)
        self.assertEqual(status, 200, data)
        ref = json.loads(data)["video"]
        entered, release = threading.Event(), threading.Event()
        real = cases.run_tests

        def slow(*args, **kwargs):
            entered.set()
            release.wait(120)
            return real(*args, **kwargs)

        cases.run_tests = slow
        self.addCleanup(setattr, cases, "run_tests", real)
        tester = threading.Thread(target=self.post, args=("/api/tests/run", {"video": ref}))
        tester.start()
        self.addCleanup(tester.join, 120)
        self.addCleanup(release.set)
        self.assertTrue(entered.wait(60))
        answered = []
        paths = ("/api/tests", "/api/assets", f"/api/run?id={run}", "/api/progress")
        reader = threading.Thread(target=lambda: answered.append([self.get(p) for p in paths]), daemon=True)
        reader.start()
        reader.join(60)
        self.assertTrue(answered, "a page waited for the test to finish")

    def test_a_command_that_cannot_start_does_not_stay_running(self):
        jobs = Jobs()
        job = jobs.start(key="new", step="plan", script="vlog.py", args=["plan", "--name=a\0b"],
                         log_dir=self.work / "logs")
        self.assertEqual((job["state"], jobs.running()), ("failed", []), job["lines"])

    def test_a_jpeg_in_the_library_is_served(self):
        self.assertEqual(set(library.KINDS) - set(uploads.SERVED), set())
        photo = self.work / "photo.jpeg"
        ffmpeg("-f", "lavfi", "-i", "testsrc2=size=64x64:rate=1", "-frames:v", "1", "-f", "mjpeg", str(photo))
        sha = library.add(photo, "imported")
        status, headers, _ = self.request("GET", f"/files/library/{sha}.jpeg")
        self.assertEqual((status, headers["Content-Type"]), (200, "image/jpeg"))

    def test_a_theme_link_the_browser_cannot_read_is_refused(self):
        for url in ("https://example.com:80a/clip", "not a url", "https://:80/"):
            self.post("/api/trends/theme", {"name": "Mine", "url": url}, expect=400)
        saved = self.post("/api/trends/theme", {"name": "Mine", "url": "https://example.com:8080/clip"})
        self.assertEqual(len(saved["sources"]), 1)
        # one that was saved before is dropped when read again, and does not take its snapshot with it
        old = Signal.from_dict({"kind": "headline", "name": "x", "source": "s", "authorization": "manual",
                                "observed_at": "2026-12-23", "source_url": "https://example.com:80a/"})
        self.assertEqual(old.source_url, "")

    def test_a_number_that_was_changed_on_saving_is_reported(self):
        run = self.new_run()
        answer = self.edit_plan(run, lambda plan: plan["lines"][0].update(speed=5, pause_after=9))
        said = " ".join(answer["notes"])
        self.assertIn("line 1: speed 5 saved as 1.25", said)
        self.assertIn("line 1: pause 9 saved as 2.0", said)

    def test_voice_and_face_assets_say_which_videos_used_them_and_clips_say_they_are_clips(self):
        run = self.written_run()
        self.pretend(run, "muse_raw.mp4", self.video)
        library.record_run(self.work / "runs" / run)
        render = self.get("/api/assets?role=render")["assets"][0]
        self.assertFalse(render["clip"])
        for role in ("voice", "face"):
            sha = self.get(f"/api/assets?role={role}")["assets"][0]["sha256"]
            used = self.get(f"/api/asset?id={sha}")["used_by"]
            self.assertIn(render["sha256"], [u["sha256"] for u in used], role)
        theme = self.get("/api/trends")["themes"][0]["id"]
        _, job = self.step("clip", theme=theme, duration=5)
        self.pretend(job["result"]["run"], "clip.mp4", self.video[:-1])
        library.record_run(self.work / "runs" / job["result"]["run"])
        self.assertIn(True, [a["clip"] for a in self.get("/api/assets?role=render")["assets"]])

    def test_the_page_itself(self):
        node = shutil.which("node")
        ready = node and subprocess.run(
            [node, "-e", "require('playwright').chromium.launch().then((b) => b.close())"],
            capture_output=True, timeout=300).returncode == 0
        if not ready:
            self.skipTest("needs node with Playwright and its Chromium")
        run = self.written_run()
        self.edit_plan(run, lambda plan: plan["lines"][0].update(text="A new first line."))
        self.post("/api/trends/theme", {"name": "Saved long ago"})
        themes = self.work / "trends" / "themes.json"
        saved = json.loads(themes.read_text(encoding="utf-8"))
        saved[0]["sources"] = [{"url": "https://exa%mple:80a/", "date": "2026-12-20"}]
        themes.write_text(json.dumps(saved), encoding="utf-8")
        spoken = len(self.state.tts)
        ran = subprocess.run([node, "-e", PAGE_WALK, f"http://127.0.0.1:{self.port}", run],
                             capture_output=True, text=True, encoding="utf-8", timeout=600)
        self.assertEqual(ran.returncode, 0, ran.stderr)
        seen = json.loads(ran.stdout)
        self.assertEqual(seen["errors"], [])
        self.assertLess(seen["titleTop"], 844, "on a phone, the run that was tapped has to come into view")
        self.assertIn("not saved", seen["refused"])
        self.assertEqual(seen["draft"], "Typed and not saved.")
        self.assertEqual(len(self.state.tts), spoken)
        self.assertEqual((seen["yes"], seen["dialogAfterBack"]), ("Spend anyway", 0))
        self.assertIn("OLD voice", seen["warning"])
        self.assertGreater(seen["contrast"], 4.5)
        self.assertEqual((seen["emptyPicker"], seen["receipt"], seen["themeListed"]), (0, False, 1))
        self.assertEqual(seen["widths"], [390])

    def test_the_page_log_and_downloads_are_written_for_the_page(self):
        run = self.new_run()
        _, job = self.step("voice", run)
        self.assertNotIn(str(self.work / "runs"), "\n".join(job["lines"]))
        self.assertEqual(plain_line("Full render: 30s = about $2.40.  [--yes]"), "Full render: 30s = about $2.40.")
        self.assertNotIn("copy it over", plain_line("Saved; copy it over video_prompt.txt to retry."))
        for hint in ("     your voice) and re-run with --audio-url <URL>. The docs say",
                     "Nothing was spent on a video. (--allow-native-voice generates with Muse's own voice instead.)"):
            self.assertNotIn("--", plain_line(hint))
        self.assertEqual(plain_line("Next: python vlog.py finish --source muse_edit.mp4"),
                         "Next: Finish, with muse_edit.mp4 as the picture.")
        self.pretend(run, "muse_raw.mp4")
        _, headers, _ = self.request("GET", f"/files/runs/{run}/muse_raw.mp4")
        self.assertEqual(headers["Content-Disposition"], f"inline; filename*=UTF-8''{run}-muse_raw.mp4")

if __name__ == "__main__":
    unittest.main()

"""The page's server. It listens on this computer only.

Three things keep other web pages from using it: requests must name this server in `Host` (so a
domain pointed at 127.0.0.1 is refused), anything that changes something needs the token that only
this server's own page is given, and no response allows another origin to read it.
"""
from __future__ import annotations

import hmac
import json
import os
import re
import secrets
import shutil
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit
from urllib.parse import quote as url_quote

from assetlib import library
from trends import brief, sources
from trends.records import slug, web_url
from trends.store import Store
from videotests import cases, checks, measure
from vlogkit import playbook as pb
from vlogkit.config import Settings

from . import actions, flow, uploads
from .jobs import Busy, Jobs

STATIC = Path(__file__).with_name("static")
PAGES = {"app.js": "text/javascript; charset=utf-8", "style.css": "text/css; charset=utf-8"}
MAX_JSON = 2_000_000
PAGE_POLICY = ("default-src 'self'; img-src 'self' data:; media-src 'self'; frame-src https://www.tiktok.com; "
               "object-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")


def plain_line(line: str) -> str:
    """One line of a command's output as the page shows it. The commands write for a terminal; their
    hints about commands and long folder paths only get in the way here."""
    line = line.replace(str(flow.runs_dir()) + os.sep, "").replace("  [--yes]", "")
    line = re.sub(r"Next: python vlog\.py finish --source (\S+)", r"Next: Finish, with \1 as the picture.", line)
    line = line.replace("then run `python vlog.py video`", "then press Render")
    line = line.replace("copy it over video_prompt.txt to retry", "press Use the revised prompt to try it")
    line = line.replace("re-run with --audio-url <URL>", "put its address in the box beside Render")
    line = line.replace("(--allow-native-voice generates", "(Ticking “If Muse rejects the voice” renders")
    return line.replace("run the full `video` step", "press Render")


class App:
    def __init__(self, *, demo: bool = False):
        self.demo = demo
        self.token = secrets.token_urlsafe(24)
        self.jobs = Jobs()
        self.quotes = actions.Quotes()
        self.files_lock = threading.RLock()      # reports, cases, themes and snapshots are written by one at a time
        self.test_lock = threading.Lock()        # one video is measured at a time; no page waits on this one
        self.index_lock = threading.Lock()       # likewise for copying files into the library
        self.progress = ""                       # how far a long round of tests has come

    # ----------------------------------------------------------------- reading
    def status(self, _query) -> dict:
        problem, keys = "", {"openrouter": False, "cartesia": False}
        try:
            st = Settings.from_env()
            keys = {"openrouter": bool(st.openrouter_key), "cartesia": bool(st.cartesia_key)}
        except SystemExit as err:
            problem = str(err).strip()
        return {
            "demo": self.demo, "keys": keys, "problem": problem,
            "tools": {name: bool(shutil.which(name)) for name in ("ffmpeg", "ffprobe", "node")},
            "reveals": {k: v.get("summary", "") for k, v in pb.REVEALS.items()}, "default_reveal": pb.DEFAULT_REVEAL,
            "aspects": actions.ASPECTS, "runs_dir": cases.relative(flow.runs_dir()),
        }

    def runs(self, _query) -> dict:
        running = {j["key"] for j in self.jobs.running()}
        return {"runs": [dict(r, running=r["id"] in running) for r in flow.list_runs()], "faces": uploads.faces(),
                "new_jobs": [j["id"] for j in self.jobs.for_key("new") if j["state"] == "running"]}

    def run(self, query) -> dict:
        jobs = self.jobs.for_key(query["id"])
        with self.files_lock:
            described = flow.describe(query["id"], jobs)
        described["jobs"] = [{k: j[k] for k in ("id", "step", "state", "exit")} for j in jobs]
        return described

    def text(self, query) -> dict:
        text = flow.editable_text(query["id"], query["name"])          # checks both values first
        return {"text": text, "saved": (flow.run_path(query["id"]) / query["name"]).is_file()}

    def job(self, query) -> dict:
        job = self.jobs.view(query["id"])
        lines = [plain_line(line) for line in job["lines"]]
        if self.demo:                                  # the stand-in names a price, but nothing is billed
            lines = [re.sub(r"\s*\(billed \$[\d.]+\)", "", line) for line in lines]
        return dict(job, lines=lines)

    def testing(self, _query) -> dict:
        return {"text": self.progress}

    def trends(self, _query) -> dict:
        store = Store()
        with self.files_lock:
            themes = store.themes(include_ignored=True)
            for item in themes:
                item["vlog_brief"] = brief.vlog_brief(item)
                item["clip_prompt"] = brief.clip_prompt(item)
                item["seconds"] = brief.seconds_for(item)
            return {"themes": themes, "momentum": store.momentum()[:60], "headlines": store.headlines(40)}

    def tests(self, _query) -> dict:
        with self.files_lock:
            videos = []
            for path in cases.videos_to_test(flow.runs_dir()):
                ref = uploads.video_ref(path)
                if not ref:
                    continue
                report = cases.load_report(path)
                flagged = report["flagged"] if report else []
                videos.append({
                    "video": ref, "verdict": report and report["verdict"],
                    "format_verdict": report and report["format_verdict"],
                    "hook_verdict": report and report["hook_verdict"],
                    "unchecked": report.get("unchecked", []) if report else [],
                    "problems": [r["title"] for r in flagged if r["category"] != "format"],
                    "format_problems": [r["title"] for r in flagged if r["category"] == "format"],
                })
            kept = cases.load_cases()
            return {
                "videos": videos, "score": cases.score(kept),
                "cases": [{"id": c["id"], "video": c["video"], "added": c.get("added", ""),
                           "reviews": c.get("reviews", {})} for c in kept],
            }

    def report(self, query) -> dict:
        ref = query["video"]
        path = uploads.video_path(ref)
        with self.files_lock:
            report = cases.load_report(path)
            case = cases.case_for(report["sha256"]) if report else None
        folder = "runs/" + ref.split("/")[1] if ref.startswith("runs/") else "inbox"
        return {"video": ref, "url": f"/files/{url_quote(ref)}", "folder": folder, "report": report, "case": case,
                "categories": checks.CATEGORIES,
                "jobs": [{k: j[k] for k in ("id", "step", "state")} for j in self.jobs.for_key(ref)]}

    # ----------------------------------------------------------------- the asset library
    @staticmethod
    def _asset(asset: dict, full: bool = False) -> dict:
        again, footage = library.can_start_from(asset)
        sha, kind = asset["sha256"], asset["kind"]
        hidden = {"recipe", "path"} | (set() if full else {"prompt", "script"})      # long text only on request
        shown = {k: v for k, v in asset.items() if k not in hidden}
        shown.update(url=f"/files/library/{sha}{Path(asset['path']).suffix}", can_again=again, can_footage=footage,
                     why_not=library.why_not(asset),
                     clip=(asset["recipe"].get("meta") or {}).get("kind") == "clip",
                     thumb=f"/files/library/{sha}.thumb.jpg" if kind == "video" and library.thumb_of(asset).is_file() else None)
        if full and asset["role"] in ("voice", "face"):          # an ingredient: say which videos it went into
            shown["used_by"] = [
                {k: v[k] for k in ("sha256", "title", "name", "made")} for v in library.search()
                if sha in (v["recipe"].get(key) for key in ("face", "voice_mp3", "voice_wav"))]
        return shown

    def assets(self, query) -> dict:
        with self.files_lock:
            found = library.search(query.get("q", "")[:200], role=query.get("role", ""), verdict=query.get("verdict", ""),
                                   format_verdict=query.get("format", ""))
            return {"assets": [self._asset(a) for a in found], "total": library.count(),
                    "folder": cases.relative(library.root())}

    def asset(self, query) -> dict:
        with self.files_lock:
            return self._asset(library.get(query["id"]), full=True)

    def asset_update(self, body) -> dict:
        with self.files_lock:
            return self._asset(library.update(str(body.get("id", "")), tags=str(body.get("tags", "")),
                                              note=str(body.get("note", ""))), full=True)

    def asset_reuse(self, body) -> dict:
        with self.files_lock:
            folder = library.reuse(str(body.get("id", "")), footage=body.get("footage") is True)
        return {"run": folder.name}

    def asset_index(self, _body) -> dict:
        skipped: list[str] = []
        with self.index_lock:
            added = library.index(say=skipped.append)
        return {"added": added, "log": skipped}

    # ----------------------------------------------------------------- jobs
    def quote(self, body) -> dict:
        actions.forget_prices()
        job = actions.build(body.get("step", ""), body.get("run"), body.get("video"), body.get("options") or {})
        answer = {"paid": job["paid"], "price": job["price"], "usd": job["usd"], "warning": job["warning"],
                  "missing_keys": actions.missing_keys(job), "demo": self.demo}
        if job["paid"] and not answer["missing_keys"]:
            answer["quote_id"] = self.quotes.make(job)
        return answer

    def start(self, body) -> dict:
        step = body.get("step", "")
        job = actions.build(step, body.get("run"), body.get("video"), body.get("options") or {})
        missing = actions.missing_keys(job)
        if missing:
            raise ValueError(f"no {' or '.join(missing)} key: add it to .env and restart studio")
        if job["paid"]:
            self.quotes.take(body.get("quote_id"), job)
        key = job["key"]
        if any(j["state"] == "running" for j in self.jobs.for_key(key)):
            raise Busy("something is already running for this video; wait for it to finish")
        on_done, log_dir = None, Path(os.environ.get("STUDIO_LOGS_DIR") or cases.ROOT / "data" / "logs")
        if step in actions.RUN_STEPS:
            actions.keep_previous(job, key)
            folder = flow.run_path(key)
            log_dir = folder / "logs"
            before = self._stamps(folder)
            on_done = lambda done: self._test_new(done, folder, before)      # noqa: E731
        elif step in actions.NEW_RUN:
            on_done = self._find_new_run
        return self.jobs.start(key=key, step=step, script=job["script"], args=job["args"], log_dir=log_dir,
                               ok_codes=job["ok_codes"], on_done=on_done)

    @staticmethod
    def _stamps(folder: Path) -> dict:
        return {p.name: p.stat().st_mtime_ns for p in folder.glob("*.mp4") if flow.VIDEOS.fullmatch(p.name)}

    def _test_new(self, job: dict, folder: Path, before: dict) -> None:
        """After a step, run the free tests on each video it made and keep it as a case."""
        for name, stamp in sorted(self._stamps(folder).items()):
            if before.get(name) == stamp:
                continue
            self.jobs.note(job, f"Testing {name}...")
            report = self._tested(folder / name)
            found = [r["title"] for r in report["flagged"]]
            self.jobs.note(job, f"  {checks.summary(report)}" + (f" ({'; '.join(found)})" if found else ""))

    def _measured(self, work):
        """Run a test without holding up the pages: ffmpeg takes minutes on a busy computer. A report
        is written whole or not at all (a temporary file, then a rename)."""
        with self.test_lock:
            try:
                return work()
            except PermissionError:          # Windows will not replace a file a page is reading this instant
                time.sleep(0.5)
                return work()

    def _tested(self, path: Path) -> dict:
        report = self._measured(lambda: cases.run_tests(path))
        with self.files_lock:
            cases.save_case(report)
        return report

    def _find_new_run(self, job: dict) -> None:
        for line in reversed(self.jobs.view(job["id"])["lines"]):
            match = re.match(r"(?:Run folder|Clip run):\s*(.+?)\s*$", line)
            if match:
                job["result"]["run"] = Path(match.group(1)).name
                return

    # ----------------------------------------------------------------- changes
    def save(self, body) -> dict:
        run_id, name, text = body.get("run", ""), body.get("name", ""), body.get("text", "")
        if name not in flow.TEXT_EDITABLE:
            raise ValueError("that file cannot be edited here")
        folder = flow.run_path(run_id)
        if any(j["state"] == "running" for j in self.jobs.for_key(run_id)):
            raise Busy("wait for the running step to finish before editing")
        if not isinstance(text, str) or not text.strip() or len(text) > 200_000:
            raise ValueError("the text is empty or too large")
        notes: list[str] = []
        if name.endswith(".json"):
            try:
                data = json.loads(text)
            except ValueError as err:
                raise ValueError(f"not valid JSON: {err}") from None
            if not isinstance(data, dict):
                raise ValueError("it must be a JSON object")
            if name == "plan.json":
                try:
                    asked = [(line.get("speed"), line.get("pause_after")) for line in data.get("lines") or []]
                    data, notes = pb.validate_plan(data)
                    for line, (speed, pause) in zip(data["lines"], asked):
                        for what, wanted, got in (("speed", speed, line["speed"]), ("pause", pause, line["pause_after"])):
                            if wanted is not None and float(wanted) != got:
                                notes.append(f"line {line['id']}: {what} {wanted} saved as {got}")
                except (ValueError, KeyError, TypeError, AttributeError) as err:
                    raise ValueError(f"the script is not usable: {err}") from None
            text = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
        path = folder / name
        if path.is_file():
            if path.read_text(encoding="utf-8-sig", errors="replace") == text:
                return {"saved": False,
                        "notes": [flow.keep_prompt(run_id) if name == "video_prompt.txt" else "nothing changed"]}
            (folder / "previous").mkdir(exist_ok=True)
            shutil.copy2(path, folder / "previous" / f"{secrets.token_hex(3)}-{name}")
        if name == "plan.json":
            flow.write_plan(folder, text)
        else:
            path.write_text(text, encoding="utf-8")
        return {"saved": True, "notes": notes}

    def trends_paste(self, body) -> dict:
        signals = sources.parse_paste(str(body.get("text", "")), region=str(body.get("region", ""))[:10],
                                      window=str(body.get("window", ""))[:10], source_url=str(body.get("url", ""))[:500])
        if not signals:
            raise ValueError("no hashtags found: copy rows that contain #names")
        with self.files_lock:
            Store().add(signals, "paste")
        return {"added": len(signals)}

    def trends_import(self, body) -> dict:
        signals = sources.parse_file(str(body.get("text", "")), name=str(body.get("name", "import.csv"))[:100])
        with self.files_lock:
            Store().add(signals, "file")
        return {"added": len(signals)}

    def trends_collect(self, _body) -> dict:
        if self.demo:
            raise ValueError("the demo does not go online; run studio without --demo to read the feeds")
        signals, problems = sources.collect_feeds()
        with self.files_lock:
            Store().add(signals, "feeds")
        headlines = sum(s.kind == "headline" for s in signals)
        return {"headlines": headlines, "hashtags": len(signals) - headlines, "problems": problems}

    def trends_theme(self, body) -> dict:
        url = str(body.get("url", "")).strip()
        if url and not web_url(url):
            raise ValueError("that link is not a web address (it should start with https://)")
        name = " ".join(str(body.get("name", "")).split())
        with self.files_lock:
            store = Store()
            try:      # the page has no way back from writing over a theme, so it never does
                taken = store.theme(slug(name))["name"] if name else ""
            except KeyError:
                taken = ""
            if taken:
                raise ValueError(f'there is a theme called "{taken}" already: give this one another name')
            return store.save_theme({
                "name": name, "description": body.get("description", ""), "hook": body.get("hook", ""),
                "typical_seconds": body.get("seconds") or 0,
                "hashtags": str(body.get("hashtags", "")).replace(",", " ").split(),
                "sources": [{"url": url, "date": ""}] if url else [],
            })

    def trends_status(self, body) -> dict:
        with self.files_lock:
            try:
                return Store().set_status(str(body.get("id", "")), str(body.get("status", "")))
            except KeyError as err:
                raise ValueError(err.args[0]) from None

    def tests_run(self, body) -> dict:
        report = self._tested(uploads.video_path(body.get("video", "")))
        return {key: report[key] for key in ("verdict", "format_verdict", "hook_verdict", "unchecked")}

    def tests_review(self, body) -> dict:
        path = uploads.video_path(body.get("video", ""))
        with self.files_lock:
            report = cases.load_report(path)
        report = report or self._measured(lambda: cases.run_tests(path))
        with self.files_lock:
            case = cases.review(report, str(body.get("check", "")), str(body.get("should_be", "")),
                                str(body.get("note", "")))
        return {"case": case["id"]}

    def tests_rerun(self, _body) -> dict:
        kept, outcomes = cases.load_cases(), []
        try:
            for number, case in enumerate(kept, 1):
                self.progress = f"Testing {number} of {len(kept)}…"
                outcomes.append(self._measured(lambda: cases.rerun_case(case)))
        finally:
            self.progress = ""
        return {"outcomes": outcomes}

    def tests_sweep(self, _body) -> dict:
        """What `vtest.py sweep` does, one video at a time, so the pages can be read meanwhile."""
        skipped: list[str] = []
        known = {case["sha256"] for case in cases.load_cases()}
        videos, added = cases.videos_to_test(flow.runs_dir()), 0
        try:
            for number, video in enumerate(videos, 1):
                sha = cases.file_hash(video)
                if sha in known:
                    continue
                self.progress = f"Testing {number} of {len(videos)}…"
                try:
                    self._tested(video)
                except measure.MeasureError as err:
                    skipped.append(f"  skipped {cases.relative(video)}: {err}")
                    continue
                known.add(sha)
                added += 1
        finally:
            self.progress = ""
        return {"added": added, "log": skipped}


GET = {"/api/status": App.status, "/api/runs": App.runs, "/api/run": App.run, "/api/text": App.text,
       "/api/job": App.job, "/api/trends": App.trends, "/api/tests": App.tests, "/api/report": App.report,
       "/api/assets": App.assets, "/api/asset": App.asset, "/api/progress": App.testing}
POST = {"/api/quote": App.quote, "/api/start": App.start, "/api/save": App.save,
        "/api/trends/paste": App.trends_paste, "/api/trends/import": App.trends_import,
        "/api/trends/collect": App.trends_collect, "/api/trends/theme": App.trends_theme,
        "/api/trends/status": App.trends_status, "/api/tests/run": App.tests_run,
        "/api/tests/review": App.tests_review, "/api/tests/rerun": App.tests_rerun,
        "/api/tests/sweep": App.tests_sweep, "/api/asset/update": App.asset_update,
        "/api/asset/reuse": App.asset_reuse, "/api/asset/index": App.asset_index}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "studio"
    sys_version = ""
    timeout = 120

    def log_message(self, *args):
        pass

    @property
    def app(self) -> App:
        return self.server.app

    def _send(self, code: int, body: bytes, ctype: str, headers: dict | None = None) -> None:
        self.send_response(code)
        for name, value in {
            "Content-Type": ctype, "Content-Length": str(len(body)), "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff", "Cross-Origin-Resource-Policy": "same-origin",
            "Referrer-Policy": "no-referrer", **(headers or {}),
        }.items():
            self.send_header(name, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, code: int, obj) -> None:
        self._send(code, json.dumps(obj).encode("utf-8"), "application/json")

    def _refuse(self, code: int, message: str) -> None:
        self.close_connection = True          # a body we did not read must not become the next request
        self._json(code, {"error": message})

    def _ours(self) -> bool:
        port = self.server.server_address[1]
        return self.headers.get("Host", "") in (f"127.0.0.1:{port}", f"localhost:{port}")

    def _answer(self, work) -> None:
        try:
            self._json(200, work())
        except PermissionError as err:
            self._refuse(402, str(err))
        except Busy as err:
            self._refuse(409, str(err))
        except FileNotFoundError as err:
            self._refuse(404, f"not found: {Path(str(err.filename or err)).name}")
        except KeyError as err:
            self._refuse(400, f"missing or unknown: {err.args[0] if err.args else ''}")
        except (ValueError, sources.SourceError, measure.MeasureError) as err:
            self._refuse(400, str(err))
        except SystemExit as err:             # the toolkit reports setup problems this way
            self._refuse(400, str(err).strip())
        except ConnectionError:
            pass
        except Exception as err:              # noqa: BLE001 - the page must get an answer, not a hang
            self._refuse(500, f"{type(err).__name__}: {str(err)[:300]}")

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        if not self._ours():
            return self._refuse(403, "wrong host")
        url = urlsplit(self.path)
        path = url.path
        if path == "/":
            page = (STATIC / "index.html").read_text(encoding="utf-8").replace("{{token}}", self.app.token)
            return self._send(200, page.encode("utf-8"), "text/html; charset=utf-8",
                              {"Content-Security-Policy": PAGE_POLICY})
        if path.startswith("/static/") and path[8:] in PAGES:
            return self._send(200, (STATIC / path[8:]).read_bytes(), PAGES[path[8:]])
        if path.startswith("/files/"):
            return self._file(unquote(path[7:]))
        if path in GET:
            query = {k: v[0] for k, v in parse_qs(url.query).items()}
            return self._answer(lambda: GET[path](self.app, query))
        self._refuse(404, "no such page")

    def do_POST(self):
        if not self._ours():
            return self._refuse(403, "wrong host")
        origin = self.headers.get("Origin")
        if origin and origin != f"http://{self.headers.get('Host')}":
            return self._refuse(403, "wrong origin")
        if not hmac.compare_digest(self.headers.get("X-Studio-Token", "").encode(), self.app.token.encode()):
            return self._refuse(403, "reload the page")
        url = urlsplit(self.path)
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            return self._refuse(411, "length required")
        if length < 0:
            return self._refuse(400, "bad length")
        if url.path == "/api/upload":
            return self._upload(parse_qs(url.query), length)
        if url.path not in POST:
            return self._refuse(404, "no such action")
        if length > MAX_JSON:
            return self._refuse(413, "too large")
        raw = self.rfile.read(length)

        def work():
            body = json.loads(raw or b"{}")
            if not isinstance(body, dict):
                raise ValueError("expected a JSON object")
            return POST[url.path](self.app, body)

        self._answer(work)

    def _upload(self, query: dict, length: int) -> None:
        kind, name = query.get("kind", [""])[0], query.get("name", ["upload"])[0]
        limit = {"face": uploads.MAX_FACE, "video": uploads.MAX_VIDEO}.get(kind)
        if not limit:
            return self._refuse(400, "upload a face or a video")
        if length > limit:
            return self._refuse(413, f"the file is over {limit // 1_000_000} MB")

        def work():
            if kind == "face":
                return {"face": uploads.save_face(self.rfile.read(length), name)}
            saved = uploads.save_video(self.rfile, length, name)
            try:
                with self.app.index_lock:
                    library.add(cases.inbox_dir() / saved, "imported", title=Path(name).stem[:120])
            except (OSError, ValueError, measure.MeasureError):
                pass                                   # "Add what is on this computer" tries again
            return {"video": "inbox/" + saved}

        self._answer(work)

    @staticmethod
    def _library_file(name: str) -> tuple[Path, dict]:
        """<checksum>.<ext> or <checksum>.thumb.jpg, looked up in the library, never built from the request."""
        match = re.fullmatch(r"([0-9a-f]{64})(\.thumb\.jpg|\.[a-z0-9]{3,4})", name)
        if not match:
            raise ValueError("not a library file")
        asset = library.get(match.group(1))
        path = library.thumb_of(asset) if match.group(2) == ".thumb.jpg" else library.file_of(asset)
        if path.name != name or not path.is_file():
            raise FileNotFoundError(name)
        return path, asset

    def _file(self, ref: str) -> None:
        """Videos, audio and text from a run folder or the inbox, with byte ranges so a player can seek."""
        parts = ref.split("/")
        saved_as = ""                    # every run has a final_native.mp4, so a download also says which run
        try:
            if len(parts) == 3 and parts[0] == "runs":
                path = uploads.inside(flow.run_path(parts[1]), parts[2])
                saved_as = f"{parts[1]}-{path.name}"
            elif len(parts) == 2 and parts[0] == "inbox":
                path = uploads.inside(cases.inbox_dir(), parts[1])
            elif len(parts) == 2 and parts[0] == "library":
                path, asset = self._library_file(parts[1])
                if not parts[1].endswith(".thumb.jpg"):
                    saved_as = "-".join(filter(None, (asset["run_id"], asset["name"])))
            else:
                raise ValueError("not a file reference")
        except (ValueError, OSError, KeyError):
            return self._refuse(404, "no such file")
        size = path.stat().st_size
        start, end, code = 0, size - 1, 200
        headers = {"Accept-Ranges": "bytes", "Content-Security-Policy": "default-src 'none'"}
        if saved_as:
            headers["Content-Disposition"] = f"inline; filename*=UTF-8''{url_quote(saved_as, safe='')}"
        match = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
        if match and (match.group(1) or match.group(2)):
            if match.group(1):
                start = int(match.group(1))
                end = min(int(match.group(2)), size - 1) if match.group(2) else size - 1
            else:
                start = max(size - int(match.group(2)), 0)
            if start > end or start >= size:
                return self._send(416, b"", "text/plain", {"Content-Range": f"bytes */{size}"})
            code = 206
            headers["Content-Range"] = f"bytes {start}-{end}/{size}"
        self.send_response(code)
        for name, value in {
            "Content-Type": uploads.SERVED[path.suffix.lower()], "Content-Length": str(max(end - start + 1, 0)),
            "Cache-Control": "no-cache", "X-Content-Type-Options": "nosniff",
            "Cross-Origin-Resource-Policy": "same-origin", **headers,
        }.items():
            self.send_header(name, value)
        self.end_headers()
        if self.command == "HEAD":
            return
        try:
            with open(path, "rb") as handle:
                handle.seek(start)
                left = end - start + 1
                while left > 0:
                    block = handle.read(min(left, 1 << 18))
                    if not block:
                        break
                    self.wfile.write(block)
                    left -= len(block)
        except ConnectionError:
            self.close_connection = True      # the player moved on


class Server(ThreadingHTTPServer):
    daemon_threads = True
    # On Windows "reuse address" lets a second program listen on a port that is already taken: a --demo studio
    # could then share it with the real one, and clicks meant for the demo would spend money.
    allow_reuse_address = os.name != "nt"

    def handle_error(self, request, client_address):
        # A browser that stops loading a video drops the connection; Windows reports that as "aborted".
        if not isinstance(sys.exc_info()[1], ConnectionError):
            super().handle_error(request, client_address)


def serve(app: App, port: int = 8787) -> ThreadingHTTPServer:
    server = Server(("127.0.0.1", port), Handler)
    server.app = app
    return server

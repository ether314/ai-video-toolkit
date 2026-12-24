"""Running the toolkit's own commands for the page, one at a time per video, with their output kept.

The page never does a step itself: it runs `vlog.py` or `vtest.py`, so it can do nothing the
command line cannot, and a paid render interrupted here is collected the same way it is there.
"""
from __future__ import annotations

import os
import secrets
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAX_LINES = 600
MAX_RUNNING = 4


class Busy(RuntimeError):
    pass


class Jobs:
    def __init__(self):
        self._jobs: dict[str, dict] = {}
        self._lock = threading.Lock()

    def start(self, *, key: str, step: str, script: str, args: list[str], log_dir: Path,
              ok_codes: tuple[int, ...] = (0,), on_done=None) -> dict:
        """Run `script args` in the background. `key` names what it works on: a second job for the
        same thing is refused, so nothing is rendered (and billed) twice by a double click."""
        with self._lock:
            running = [j for j in self._jobs.values() if j["state"] == "running"]
            if any(j["key"] == key for j in running):
                raise Busy("something is already running for this video; wait for it to finish")
            if len(running) >= MAX_RUNNING:
                raise Busy(f"{MAX_RUNNING} jobs are already running")
            job = {
                "id": secrets.token_hex(8), "key": key, "step": step, "state": "running", "exit": None,
                "started": time.time(), "ended": None, "lines": [], "result": {},
            }
            self._jobs[job["id"]] = job
        try:
            log_dir.mkdir(parents=True, exist_ok=True)
            log = log_dir / f"{datetime.now():%Y%m%d-%H%M%S}-{step}-{job['id'][:4]}.log"
            process = subprocess.Popen(
                [sys.executable, "-X", "utf8", str(ROOT / script), *args], cwd=ROOT,
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", env={**os.environ, "PYTHONUNBUFFERED": "1"},
            )
        except (OSError, ValueError) as err:      # ValueError: a NUL byte or half a surrogate in an argument
            job.update(state="failed", ended=time.time(), lines=[f"could not start: {err}"])
            return self.view(job["id"])
        threading.Thread(target=self._follow, args=(job, process, log, ok_codes, on_done), daemon=True).start()
        return self.view(job["id"])

    def note(self, job: dict, text: str) -> None:
        with self._lock:
            job["lines"].append(text)
            del job["lines"][:-MAX_LINES]

    def _follow(self, job, process, log: Path, ok_codes, on_done) -> None:
        with process.stdout, open(log, "w", encoding="utf-8") as handle:
            for line in process.stdout:
                handle.write(line)
                handle.flush()
                self.note(job, line.rstrip("\n"))
            code = process.wait()
            job["written"] = True      # the command has ended: its files are whole, whatever the follow-up does
            state = "done" if code in ok_codes else "failed"
            if on_done and state == "done":
                try:
                    on_done(job)
                except (Exception, SystemExit) as err:          # the step worked; only the follow-up did not
                    self.note(job, f"note: {str(err).strip()[:300]}")
        with self._lock:
            job.update(state=state, exit=code, ended=time.time())

    def view(self, job_id: str) -> dict:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                raise KeyError("no such job")
            return {**job, "lines": list(job["lines"]), "result": dict(job["result"])}

    def for_key(self, key: str) -> list[dict]:
        with self._lock:
            found = [j for j in self._jobs.values() if j["key"] == key]
        return [self.view(j["id"]) for j in sorted(found, key=lambda j: j["started"])]

    def running(self) -> list[dict]:
        with self._lock:
            ids = [j["id"] for j in self._jobs.values() if j["state"] == "running"]
        return [self.view(i) for i in ids]

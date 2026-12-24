"""What the page can start: for each step, the command it runs, whether it costs money and how much.

Every value from the page is checked against a fixed list or pattern before it becomes an argument,
and arguments go to the program directly (no shell), as `--name=value` so a value can never be
read as another option.
"""
from __future__ import annotations

import hashlib
import json
import re
import secrets
import shutil
import time
from pathlib import Path

from trends.store import Store
from videotests import cases, looks, measure
from vlogkit import muse, playbook as pb
from vlogkit.config import Settings

from . import flow, uploads

ASPECTS = ("9:16", "16:9", "1:1", "4:3", "3:4", "21:9")
NEW_RUN = ("plan", "clip")
RUN_STEPS = ("voice", "direct", "probe", "video", "retouch", "finish", "critique")
CENTS = "a few cents"
_PRICE: dict[str, tuple[float, float]] = {}


def price_per_second(st: Settings) -> tuple[float, bool]:
    """(price, whether it is the live one). Only a live price is remembered."""
    key = f"{st.openrouter_origin}|{st.muse_model}"
    cached = _PRICE.get(key)
    if cached and time.time() - cached[1] <= 600:
        return cached[0], True
    live = muse.live_price(st)
    if not live:
        return muse.PUBLISHED_PRICE, False
    _PRICE[key] = (live, time.time())
    return live, True


def forget_prices() -> None:
    """So that the next price shown is looked up now. The start that follows goes by what was shown."""
    _PRICE.clear()


def _flag(options: dict, name: str, default: bool) -> bool:
    value = options.get(name, default)
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be true or false")
    return value


def _choice(options: dict, name: str, allowed, default: str) -> str:
    value = options.get(name) or default
    if value not in allowed:
        raise ValueError(f"{name} must be one of: {', '.join(map(str, allowed))}")
    return value


def _whole(options: dict, name: str, low: int, high: int, default: int) -> int:
    value = options.get(name)
    if value in (None, ""):
        return default
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a whole number") from None
    if not low <= number <= high:
        raise ValueError(f"{name} must be between {low} and {high}")
    return number


def _words(options: dict, name: str, limit: int, default: str = "") -> str:
    value = " ".join(str(options.get(name) or default).split())
    if len(value) > limit:
        raise ValueError(f"{name} is too long (limit {limit} characters)")
    return value


def _theme(options: dict, required: bool) -> str:
    theme_id = str(options.get("theme") or "")
    if not theme_id:
        if required:
            raise ValueError("pick a theme")
        return ""
    try:
        return Store().theme(theme_id)["id"]
    except KeyError as err:
        raise ValueError(err.args[0]) from None


def _audio_url(options: dict) -> list[str]:
    url = str(options.get("audio_url") or "").strip()
    if not url:
        return []
    if not re.fullmatch(r"https://[^\s\"'<>]{4,2000}", url):
        raise ValueError("the audio URL must start with https://")
    return [f"--audio-url={url}"]


def _plan_new(options: dict) -> tuple[list[str], bool, str]:
    mode = _choice(options, "mode", ("sample", "claude", "file"), "sample")
    args = ["plan", f"--face={uploads.face_path(str(options.get('face') or ''))}",
            f"--duration={_whole(options, 'duration', 4, 30, 30)}",
            f"--aspect={_choice(options, 'aspect', ASPECTS, '9:16')}",
            f"--reveal={_choice(options, 'reveal', list(pb.REVEALS), pb.DEFAULT_REVEAL)}",
            f"--name={_words(options, 'name', 60, 'Joe')}"]
    brief = _words(options, "brief", 2000)
    if brief:
        args.append(f"--brief={brief}")
    theme_id = _theme(options, False)
    if theme_id:
        args.append(f"--theme={theme_id}")
    if mode == "sample":
        args.append("--sample")
    elif mode == "file":
        args.append(f"--plan-file={uploads.save_plan(str(options.get('plan_text') or ''))}")
    return args, mode == "claude", f"Claude writes the script: {CENTS}."


def _clip_new(options: dict) -> list[str]:
    args = ["clip", f"--theme={_theme(options, True)}", f"--aspect={_choice(options, 'aspect', ASPECTS, '9:16')}"]
    if options.get("duration") not in (None, ""):
        args.append(f"--duration={_whole(options, 'duration', 4, 30, 12)}")
    if options.get("face"):
        args.append(f"--face={uploads.face_path(str(options['face']))}")
    return args


def out_of_date(step: str, run_id: str, source: str = "") -> str:
    """What a paid step would be made from that is no longer current, said for the price dialog. "" if nothing."""
    run = flow.describe(run_id)
    old = {s["id"] for s in run["stages"] if s["state"] == "stale"}
    if run["kind"] == "clip":                   # one prompt and one render: nothing can lag behind
        return ""
    if "voice" in old and step in ("direct", "probe", "video", "finish"):
        would = {"direct": "the timecodes would be the OLD ones", "probe": "this test uses the OLD voice",
                 "video": "this buys the OLD voice", "finish": "the cuts would have the OLD voice"}[step]
        redo = "Record the voice again, then rebuild the prompt," if step == "video" else "Record the voice again"
        return f"The voice was recorded before the script changed: {would}. {redo} before paying."
    if step == "video":
        if _written_for_another_take(flow.run_path(run_id)):
            return ("The prompt was written for an earlier voice recording, so it may not fit this one. Rebuild the "
                    "prompt before paying.")
        if "direct" in old:
            return ("The prompt was written before the script or the voice changed: this buys the OLD prompt. "
                    "Rebuild the prompt before paying.")
        missing = flow.lines_not_in_prompt(flow.run_path(run_id))
        if missing:
            return (f"The prompt does not have line {', '.join(map(str, missing[:4]))} of the script as it is now, "
                    "so the video may not say it. Check the prompt before paying.")
    if "video" in old and step in ("finish", "critique"):
        return (f"The render was made before the voice or the prompt changed: this "
                f"{'reviews' if step == 'critique' else 'finishes'} the OLD picture.")
    if step == "finish" and source == "muse_edit.mp4" and "retouch" in old:
        return "The repaired copy is older than the render: this finishes the OLD picture. Apply the retouch again first."
    return ""


def _written_for_another_take(folder: Path) -> bool:
    """The prompt came with reused footage and has not been rewritten since."""
    try:
        meta = json.loads((folder / "run.json").read_text(encoding="utf-8-sig"))
        prompt = (folder / "video_prompt.txt").read_text(encoding="utf-8")
        return meta.get("prompt_for_other_take") == hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    except (OSError, ValueError, AttributeError):
        return False


def build(step: str, run_id: str | None, video: str | None, options: dict) -> dict:
    """{"script", "args", "paid", "usd", "price", "warning", "needs": [keys], "key", "ok_codes"} for one request."""
    st = Settings.from_env()
    job = {"script": "vlog.py", "paid": False, "usd": None, "price": "free", "warning": "", "needs": [],
           "ok_codes": (0,)}

    def paid(price: str, *needs: str, usd: float | None = None) -> None:
        job.update(paid=True, price=price, usd=usd, needs=list(needs))

    if step in NEW_RUN:
        job["key"] = "new"
        if step == "clip":
            job["args"] = _clip_new(options)
        else:
            job["args"], costs, price = _plan_new(options)
            if costs:
                paid(price, "openrouter")
        return job

    if step == "looks":
        path = uploads.video_path(video or "")
        info = measure.info(path)
        spec = cases.spec_for(path)
        usd = looks.estimate_usd(info["duration"], reference=bool(spec.get("reference")))
        job.update(script="vtest.py", key=video, args=["check", str(path), "--looks", "--yes", "--report-only"])
        paid(f"Claude looks at {len(looks.frame_times(info['duration']))} frames: about ${usd:.2f}",
             "openrouter", usd=usd)
        return job

    if step not in RUN_STEPS:
        raise ValueError(f"unknown step {step!r}")
    folder = flow.run_path(run_id or "")
    meta = flow.read_json(folder / "run.json") or {}
    job["key"] = folder.name
    args = [step, f"--run={folder}"]

    if step == "voice":
        trim = _flag(options, "trim", True)
        paid(f"Cartesia text-to-speech: {CENTS}" + (" (Claude also shortens a script that runs long)" if trim else ""),
             "cartesia")
        if not trim:
            args.append("--no-claude")
    elif step == "direct":
        if _flag(options, "claude", True):
            paid(f"Claude writes the prompt: {CENTS}", "openrouter")
        else:
            args.append("--no-claude")
    elif step in ("probe", "video"):
        args += _audio_url(options)
        fallback = ""
        if step == "video" and _flag(options, "allow_native_voice", False):
            args.append("--allow-native-voice")
            fallback = (". If Muse rejects the recorded voice, Claude rewrites the prompt (a few cents; yours is kept "
                        "in previous/) and Muse voices the speaker")
        if (folder / f"{step}.job.json").is_file():
            job.update(needs=["openrouter"], price="free: collects the render already paid for")
        else:
            seconds = 4 if step == "probe" else int(meta.get("duration") or 0)
            price, live = price_per_second(st)
            usd = round(seconds * price, 2)
            published = "" if live else " at the published rate (the live price could not be read)"
            sends = ", sending the face photo" if meta.get("kind") == "clip" and (folder / "face.jpg").is_file() else ""
            paid(f"{seconds}s of Muse Video 2: about ${usd:.2f}{published}{sends}{fallback}", "openrouter", usd=usd)
            # Only for a price the person has seen. A collect goes without: if the job file is gone by the
            # time the command looks, it then refuses to buy a new render.
            # The price shown is also the most the command may spend: if it has risen since, nothing is bought.
            args += ["--yes", f"--max-usd={usd:.2f}"]
    elif step == "critique":
        paid(f"Claude reviews keyframes: {CENTS}", "openrouter")
    elif step == "finish":
        source = _choice(options, "source", ("muse_raw.mp4", "muse_edit.mp4"), "muse_raw.mp4")
        args += [f"--source={source}",
                 f"--captions={_choice(options, 'captions', ('full', 'punch', 'none'), 'full')}",
                 f"--badge-from={_choice(options, 'badge_from', ('reveal', 'start'), 'reveal')}"]
        if not _flag(options, "receipt", True):
            args.append("--no-receipt")
        if _flag(options, "stt", True):
            paid(f"Cartesia speech-to-text for word timing: {CENTS}", "cartesia")
        else:
            args.append("--no-stt")
    job["args"] = args
    if job["paid"]:
        notes = [out_of_date(step, folder.name, str(options.get("source") or "")),
                 muse.unanswered(folder, step) if step in ("probe", "video") else ""]
        job["warning"] = " ".join(n for n in notes if n)
        job["have"] = tuple((folder / n).stat().st_mtime_ns if (folder / n).is_file() else 0
                            for n in ("muse_raw.mp4", "clip.mp4", "probe.mp4"))
    return job


def missing_keys(job: dict) -> list[str]:
    st = Settings.from_env()
    have = {"openrouter": bool(st.openrouter_key), "cartesia": bool(st.cartesia_key)}
    return [name for name in job["needs"] if not have[name]]


class Quotes:
    """A paid job starts only with the id of a price the person was just shown, used once."""

    LIFETIME = 300

    def __init__(self):
        self._open: dict[str, tuple[tuple, float]] = {}

    @staticmethod
    def _what(job: dict) -> tuple:
        return (job["script"], tuple(a for a in job["args"] if not a.startswith("--plan-file=")),
                job["key"], job["price"], job["warning"], job.get("have"))

    def make(self, job: dict) -> str:
        now = time.time()
        self._open = {k: v for k, v in self._open.items() if v[1] > now}
        quote_id = secrets.token_hex(16)
        self._open[quote_id] = (self._what(job), now + self.LIFETIME)
        return quote_id

    def take(self, quote_id: str, job: dict) -> None:
        found = self._open.pop(str(quote_id or ""), None)
        if not found or found[1] < time.time() or found[0] != self._what(job):
            raise PermissionError("this costs money: check the price again and confirm it")


def keep_previous(job: dict, run_id: str) -> None:
    """Before paying for a new render, set the old one aside so a paid video is never lost."""
    step = job["args"][0]
    if step not in ("probe", "video") or not job["paid"]:
        return
    folder = flow.run_path(run_id)
    meta = flow.read_json(folder / "run.json") or {}
    name = "probe.mp4" if step == "probe" else "clip.mp4" if meta.get("kind") == "clip" else "muse_raw.mp4"
    old: Path = folder / name
    if old.is_file():
        target = folder / "previous" / f"{time.strftime('%Y%m%d-%H%M%S')}-{name}"
        target.parent.mkdir(exist_ok=True)
        shutil.copy2(old, target)                    # with its time, which says what it was made from

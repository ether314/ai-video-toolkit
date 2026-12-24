"""Orchestration. Each step reads and writes files in a run folder, so any step can be re-run alone.

plan -> voice (measure) -> direct (timecoded prompt) -> [probe] -> video -> finish -> [critique]

Muse performs the dialogue itself, so the Cartesia track is its voice reference and the timing plan.
`finish` listens to what was actually said (speech-to-text word timestamps) before it places text.
"""
from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import math
import os
import re
import secrets
import shutil
import sys
from datetime import datetime
from pathlib import Path

from . import align, cartesia, claude, media, muse, playbook as pb
from .config import RUNS_DIR, ConfigError, Settings
from .http import ApiError

LEAD_IN = 0.35  # the first word lands almost at once: phone viewers decide in the first second
TAIL = 1.0      # seconds of held look after the last word
SYNC_LIMIT = 0.12   # seconds of audio/lip offset that starts to be visible
MATCH_FLOOR = 0.35  # below this, two sounds are too unlike for their offset to be measured
BED_DUCK_DB = 20.0  # how far the video's own sound is turned down while the Cartesia voice speaks a line
REVOICE_OUTSIDE = (0.9, 1.12)   # re-record a line when the video speaks it this much slower or faster
AI_NOTE = "AI-generated video: picture by Muse Video 2, voice by Cartesia, made from one photo of a face."


def say(message: str = "") -> None:
    print(message, flush=True)


def _shown(path: Path) -> str:
    """A path for a message: from where the command was run, when the file is under there."""
    try:
        return str(path.relative_to(Path.cwd()))
    except ValueError:
        return str(path)


def _keep(run: "Run") -> None:
    """Copy what this run holds into the asset library. A failure here never stops a step: the run folder is
    untouched, and `python assets.py index` picks it up later."""
    from assetlib import library                      # here, because the library itself reads run folders

    try:
        if run.dir.resolve().parent == library.runs_dir().resolve():
            library.record_run(run.dir)
    except Exception as err:                          # noqa: BLE001
        say(f"  note: not added to the asset library yet ({type(err).__name__}: {str(err)[:200]})")


def _keep_before_overwriting(run: "Run", *names: str) -> None:
    """Keep the videos that a step is about to write over. Each one the library does not hold afterward (it
    failed, it does not keep a file of that name, or the run is not in its folder) is copied to replaced/."""
    from assetlib import library
    from videotests import cases

    _keep(run)
    for name in names:
        old = run.p(name)
        if not old.is_file() or not old.stat().st_size:
            continue
        sha = cases.file_hash(old)
        try:
            if library.file_of(library.get(sha)).is_file():
                continue
        except Exception:                             # noqa: BLE001 - not there, or the library cannot say
            pass
        copy = run.p("replaced") / f"{sha[:8]}-{name}"
        if not copy.is_file():
            copy.parent.mkdir(exist_ok=True)
            with media.whole_file(copy) as part:
                shutil.copy2(old, part)
            say(f"  the {name} that was there is copied to replaced/")


def _set_aside(run: "Run", name: str, replacement: str) -> None:
    """Keep a copy of a file that is about to be written over, so that edits made by hand are not lost."""
    old = run.p(name)
    if old.is_file() and old.read_text(encoding="utf-8", errors="replace") != replacement:
        run.p("previous").mkdir(exist_ok=True)
        shutil.copy2(old, run.p("previous") / f"{secrets.token_hex(3)}-{name}")
        say(f"  the {name} that was there is kept in previous/")


# --------------------------------------------------------------------------- run folder
class Run:
    def __init__(self, path: Path):
        self.dir = path

    @staticmethod
    def create(slug: str, root: Path | None = None) -> "Run":
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        name = f"{stamp}-{re.sub(r'[^a-z0-9]+', '-', slug.lower()).strip('-')[:30] or 'vlog'}"
        for number in range(1, 100):                  # two of a kind can be made within one second
            path = (root or RUNS_DIR) / (name if number == 1 else f"{name}-{number}")
            try:
                path.mkdir(parents=True)
                break
            except FileExistsError:
                continue
        else:
            raise ConfigError(f"could not make a new run folder called {name}")
        (path / "lines").mkdir()
        return Run(path)

    @staticmethod
    def open(path: str | None) -> "Run":
        if path:
            run = Run(Path(path))
            if not (run.dir / "run.json").is_file():
                raise ConfigError(f"{path} is not a run folder (no run.json).")
            return run
        folders = sorted(p for p in RUNS_DIR.glob("*") if (p / "run.json").is_file()) if RUNS_DIR.is_dir() else []
        if not folders:
            raise ConfigError("No runs yet. Start with `python vlog.py plan --face face.png`.")
        return Run(folders[-1])

    def p(self, name: str) -> Path:
        return self.dir / name

    def read_json(self, name: str):
        try:
            return json.loads(self.p(name).read_text(encoding="utf-8-sig"))
        except ValueError as err:
            raise ConfigError(f"{name} in {self.dir.name} is not valid JSON: {err}") from None

    def plan(self, *, scene: bool = False) -> dict:
        """plan.json, which can be edited by hand: a missing or oddly shaped one gets a plain message.
        `scene` also asks for what the video prompt is written from."""
        if not self.p("plan.json").is_file():
            raise ConfigError(f"plan.json is missing in {self.dir.name}, so this run has no script. Put the file back "
                              "(an earlier version may be in previous/), or start a new video.")
        try:      # utf-8-sig: Windows Notepad may put a byte order mark in front
            plan = pb.readable_plan(json.loads(self.p("plan.json").read_text(encoding="utf-8-sig")))
            if scene:
                pb.check_scene(plan)
        except ValueError as err:
            raise ConfigError(f"plan.json in {self.dir.name} cannot be used: {err}") from None
        return plan

    def write_json(self, name: str, obj) -> None:
        self.p(name).write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def need(self, name: str, step: str) -> Path:
        if not self.p(name).is_file():
            raise ConfigError(f"{name} is missing in {self.dir.name}. Run the `{step}` step first.")
        return self.p(name)

    def log(self, entry: dict) -> None:
        manifest = self.read_json("manifest.json") if self.p("manifest.json").is_file() else []
        manifest.append({"at": datetime.now().isoformat(timespec="seconds"), **entry})
        self.write_json("manifest.json", manifest)


def confirm(yes: bool, message: str) -> None:
    """Gate before anything that costs real money."""
    if yes:
        say(f"{message}  Going ahead.")
        return
    refusal = (f"{message}\nRefusing to spend without confirmation, so nothing was submitted. Start the step again "
               "(the page shows the price first; in a terminal, add --yes).")
    # On Windows a NUL stdin still reports isatty() == True, so EOF must be handled as well.
    if not sys.stdin or not sys.stdin.isatty():
        raise SystemExit(refusal)
    try:
        answer = input(f"{message}  Continue? [y/N] ")
    except EOFError:
        raise SystemExit(refusal) from None
    if answer.strip().lower() not in ("y", "yes"):
        raise SystemExit("Cancelled. Nothing was spent.")


def _agree_price(
    st: Settings, what: str, seconds: int, *, yes: bool, max_usd: float | None, warnings: tuple[str, ...] = (),
) -> None:
    """Show what a render costs now and get it agreed. `max_usd` is the price someone was shown earlier:
    a render that costs more than that is refused, even with `yes`."""
    live = muse.live_price(st)
    price = live or muse.PUBLISHED_PRICE
    cost = seconds * price
    message = f"{what} at ${price:.2f}/s = about ${cost:.2f}."
    if not live:
        message += " (The live price could not be read; this is the published rate.)"
    if max_usd is not None and round(cost, 2) > max_usd + 1e-9:
        raise SystemExit(f"{message}\nThat is more than the ${max_usd:.2f} that was agreed to (--max-usd), so nothing "
                         "was submitted. Check the price again.")
    confirm(yes, "".join([message, *(f"\nNote: {w}" for w in warnings if w)]))


# --------------------------------------------------------------------------- 1. plan
def step_plan(
    st: Settings,
    *,
    face: Path,
    sample: bool,
    brief: str,
    reveal: str,
    name: str,
    duration: int,
    aspect: str,
    badge: str,
    plan_file: Path | None = None,
    theme: dict | None = None,
) -> Run:
    media.need_ffmpeg()
    if not face.is_file():
        raise ConfigError(f"Face image not found: {face}")
    if not 4 <= duration <= 30:
        raise ConfigError("--duration must be between 4 and 30 seconds (Muse Video 2's range).")
    if plan_file and not plan_file.is_file():
        raise ConfigError(f"Plan file not found: {plan_file}")
    run = Run.create("custom" if plan_file else "sample" if sample else reveal)
    media.prepare_face(face, run.p("face.jpg"))
    if plan_file:
        say(f"Using your plan file {plan_file.name} (no Claude call).")
        try:
            plan = json.loads(plan_file.read_text(encoding="utf-8-sig"))     # Notepad may add a BOM
        except ValueError as err:
            raise ConfigError(f"{plan_file.name} is not valid JSON: {err}") from None
    elif sample:
        say("Using the built-in house plan (no Claude call).")
        plan = pb.sample_plan()
    else:
        say(f"Claude ({st.claude_model}) is writing the episode...")
        plan = claude.plan_episode(
            st, brief=brief, reveal=reveal, name=name, duration=duration, face=run.p("face.jpg")
        )
    try:
        plan, notes = pb.validate_plan(plan)
        pb.check_scene(plan)
    except (ValueError, KeyError, TypeError) as err:
        raise ConfigError(f"The plan is not usable: {err}") from None
    run.write_json("plan.json", plan)
    run.write_json(
        "run.json",
        {
            "name": name, "duration": duration, "aspect": aspect, "reveal": plan["reveal"],
            "brief": brief, "badge": badge, "sample": sample,
            "models": {"claude": st.claude_model, "muse": st.muse_model, "tts": st.cartesia_model},
            **({"theme": theme} if theme else {}),
        },
    )
    show_plan(plan, duration, notes)
    say(f"\nRun folder: {_shown(run.dir)}")
    return run


def show_plan(plan: dict, duration: int, notes: list[str]) -> None:
    words, budget = pb.word_count(plan), pb.word_budget(duration)
    say(f"\n  {plan.get('title') or 'Untitled'}  [{plan['reveal']} reveal]\n  {plan.get('logline') or ''}\n")
    for line in plan["lines"]:
        say(f"  {line['id']}. ({line['beat']}/{line['emotion']}) {line['text']}")
    say(f"\n  {words} words (budget {budget}).")
    for note in notes:
        say(f"  note: {note}")


def step_clip(st: Settings, *, theme: dict, prompt: str, duration: int, aspect: str = "9:16",
              face: Path | None = None) -> Run:
    """A clip run: one prompt and one render, with no script or separate voice."""
    if not 4 <= duration <= 30:
        raise ConfigError("--duration must be between 4 and 30 seconds (Muse Video 2's range).")
    if face and not face.is_file():
        raise ConfigError(f"Reference image not found: {face}")
    run = Run.create(f"clip-{theme['id']}")
    if face:
        media.need_ffmpeg()
        media.prepare_face(face, run.p("face.jpg"))
    run.p("video_prompt.txt").write_text(prompt, encoding="utf-8")
    run.write_json("run.json", {
        "kind": "clip", "name": theme["name"], "duration": duration, "aspect": aspect, "theme": theme,
        "idea": theme.get("description") or theme["name"], "models": {"muse": st.muse_model},
    })
    say(f"Clip run: {_shown(run.dir)}\nEdit video_prompt.txt, then make the render "
        "(Render on the page; in a terminal, `python vlog.py video`).")
    return run


def _spans(run: Run, plan: dict) -> list[dict]:
    """When each line is spoken on the voice track. A prompt written from other lines than the script has now
    would leave a new line out of the render, so those must be the same."""
    spans = run.read_json(run.need("timings.json", "voice").name)["spans"]
    if [span["id"] for span in spans] != [line["id"] for line in plan["lines"]]:
        raise ConfigError("plan.json no longer has the same lines as the voice track (lines were added, removed, "
                          "moved or renumbered since it was recorded). Run the `voice` step again.")
    return spans


def _need_script(run: Run) -> None:
    if run.p("run.json").is_file() and run.read_json("run.json").get("kind") == "clip":
        raise ConfigError(f"{run.dir.name} is a clip run: it has a prompt and a render, no script or voice.")


# --------------------------------------------------------------------------- 2. voice
def _line_clip(st: Settings, run: Run, voice_id: str, line: dict) -> Path:
    key = hashlib.sha1(   # keyed on what the voice model is actually sent
        f"{st.cartesia_model}|{voice_id}|{pb.tts_text(line['text'])}|{line['emotion']}|{line['speed']}".encode()
    ).hexdigest()[:10]
    final = run.p(f"lines/line{line['id']:02d}_{key}.wav")
    if final.is_file():
        return final
    raw = final.with_suffix(".raw.wav")
    raw.write_bytes(
        cartesia.synth(st, line["text"], voice_id, emotion=line["emotion"], speed=line["speed"])
    )
    media.normalize_wav(raw, final, trim=True)
    raw.unlink()
    return final


def step_voice(st: Settings, run: Run, *, use_claude: bool = True) -> dict:
    """Render each line in Joe's voice, measure real timings, trim the script if it overruns."""
    _need_script(run)
    media.need_ffmpeg()
    meta, plan = run.read_json("run.json"), run.plan()
    duration = meta["duration"]
    budget = duration - TAIL
    voice_id = cartesia.resolve_voice_id(st)
    say(f"Rendering {len(plan['lines'])} lines with Cartesia {st.cartesia_model}...")
    for attempt in range(3):
        clips = [_line_clip(st, run, voice_id, line) for line in plan["lines"]]
        durations = [media.wav_duration(c) for c in clips]
        pauses = [line["pause_after"] for line in plan["lines"]]
        spans = media.layout(durations, pauses, LEAD_IN)
        speech_end = spans[-1][1]
        if speech_end <= budget:
            break
        say(f"  speech would end at {speech_end:.1f}s; the budget is {budget:.1f}s.")
        if attempt == 2 or not use_claude:
            raise SystemExit(
                "Script is too long for the clip. Shorten plan.json by hand, or start a new video with a longer "
                "length (--duration in a terminal)."
            )
        say("  Claude is tightening the script...")
        measured = [
            {"id": ln["id"], "start": s, "end": e, "text": ln["text"]}
            for ln, (s, e) in zip(plan["lines"], spans)
        ]
        plan["lines"] = claude.trim_script(st, plan=plan, spans=measured, budget_s=budget, duration=duration)
        plan, notes = pb.validate_plan(plan)
        _set_aside(run, "plan.json", json.dumps(plan, indent=2, ensure_ascii=False) + "\n")
        run.write_json("plan.json", plan)
        show_plan(plan, duration, notes)
    with media.whole_file(run.p("voice.wav")) as wav, media.whole_file(run.p("voice.mp3")) as mp3:
        media.assemble_voice(clips, pauses, lead_in=LEAD_IN, total=duration, out=wav)
        media.to_mp3(wav, mp3)
    timings = {
        "lead_in": LEAD_IN, "duration": duration, "speech_end": round(speech_end, 2),
        "spans": [
            {"id": ln["id"], "start": round(s, 2), "end": round(e, 2), "text": ln["text"]}
            for ln, (s, e) in zip(plan["lines"], spans)
        ],
    }
    run.write_json("timings.json", timings)
    run.log({"step": "voice", "voice_id": voice_id, "speech_end_s": timings["speech_end"]})
    say(f"Voice track ready: speech ends at {speech_end:.1f}s of {duration}s.  ({run.p('voice.mp3').name})")
    _keep(run)
    return timings


# --------------------------------------------------------------------------- 3. direct
def step_direct(st: Settings, run: Run, *, use_claude: bool = True, audio_ref: bool = True) -> str:
    _need_script(run)
    meta, plan = run.read_json("run.json"), run.plan(scene=True)
    spans = _spans(run, plan)
    baseline = pb.fallback_video_prompt(
        plan, spans, duration=meta["duration"], aspect=meta["aspect"], audio_ref=audio_ref
    )
    run.p("video_prompt.baseline.txt").write_text(baseline, encoding="utf-8")
    if use_claude:
        say(f"Claude ({st.claude_model}) is directing the Muse prompt...")
        result = claude.direct_video(
            st, plan=plan, spans=spans, duration=meta["duration"], aspect=meta["aspect"],
            audio_ref=audio_ref, baseline=baseline,
        )
        prompt, checks = result["video_prompt"].strip(), result["frame_checks"]
    else:
        prompt = baseline
        # Look just before the next line starts, when each change has had time to land.
        ends = [s["start"] for s in spans[1:]] + [meta["duration"]]
        checks = [
            {"t": round(max(s["start"], end - 0.3), 1), "expect": ln["visual"]}
            for s, end, ln in zip(spans, ends, plan["lines"])
        ]
    _set_aside(run, "video_prompt.txt", prompt)
    run.p("video_prompt.txt").write_text(prompt, encoding="utf-8")
    run.write_json("frame_checks.json", checks)
    say(f"\n--- Muse prompt ({len(prompt)} chars) ---\n{prompt}\n--- end ---")
    return prompt


# --------------------------------------------------------------------------- 4. Muse calls
def _audio_ref(run: Run, audio_url: str | None, source: Path) -> tuple[str, str]:
    """Return (url, mode). A public URL is the documented path; a data URL is tried otherwise."""
    if audio_url:
        return audio_url, "public_url"
    encoded = base64.b64encode(source.read_bytes()).decode()
    return f"data:audio/mpeg;base64,{encoded}", "data_url"


def _redacted(payload: dict) -> dict:
    clean = json.loads(json.dumps(payload))
    for ref in clean.get("input_references", []):
        for value in ref.values():
            if isinstance(value, dict) and str(value.get("url", "")).startswith("data:"):
                value["url"] = value["url"].split(",")[0] + f",<{len(value['url'])} chars>"
    return clean


# What a render is made from. One of these that changes after its job was submitted did not go into it.
RENDER_INPUTS = {
    "video": ("video_prompt.txt", "plan.json", "timings.json", "voice.wav", "voice.mp3", "face.jpg"),
    "probe": ("plan.json", "timings.json", "voice.wav", "voice.mp3", "face.jpg"),
}


def _inputs(run: Run) -> dict:
    """What a render is about to be made from. The folder may be edited before the video is downloaded, and
    the asset library then needs this to say what went into it."""
    found: dict = {}
    for key, name in (("plan", "plan.json"), ("timings", "timings.json")):
        if run.p(name).is_file():
            try:
                found[key] = run.read_json(name)
            except ConfigError:
                pass
    for key, name in (("face", "face.jpg"), ("voice_mp3", "voice.mp3"), ("voice_wav", "voice.wav")):
        if run.p(name).is_file():
            found[key] = hashlib.sha256(run.p(name).read_bytes()).hexdigest()
    return found


def _date_from_submission(run: Run, video: Path, label: str) -> None:
    """A render collected later is as new as its download, so an edit made while it waited would look older
    than the video and pass for part of it, on the page and in the asset library. After such an edit the
    video is dated just before it."""
    request = run.p(f"{label}.request.json")          # written just before the job was submitted
    if not request.is_file():
        return
    submitted = request.stat().st_mtime_ns
    edited = {n: run.p(n).stat().st_mtime_ns for n in RENDER_INPUTS[label] if run.p(n).is_file()}
    edited = {n: at for n, at in edited.items() if at > submitted}
    if edited:
        # Not all the way back: a cut made while waiting, from the render before, has to stay the older one.
        made = max(submitted, min(edited.values()) - 500_000_000)
        os.utime(video, ns=(made, made))
        say(f"  note: {', '.join(edited)} changed after this render was submitted, so the video does not have "
            "that change.")


def _generate(
    st: Settings, run: Run, *, prompt: str, duration: int, aspect: str, audio_source: Path | None,
    audio_url: str | None, out_name: str, label: str, collecting: bool = False,
) -> dict:
    """Submit a render and collect it, or collect one submitted earlier. `collecting` says that the caller
    found one to collect and so asked nobody to pay: if it is gone by now, nothing is submitted."""
    pending = run.p(f"{label}.job.json")
    if pending.is_file():
        # Submitted earlier and never collected (a dropped connection, a closed window): collect it.
        job = run.read_json(pending.name)
        mode = job.get("voice_reference", "unknown")
        say(f"Picking up job {job['id']}, which was already submitted. Nothing new is bought.")
    elif collecting:
        raise SystemExit(f"{pending.name} is gone: the job was probably collected from another window. Nothing new "
                         "was bought. Run the step again if you do want another render.")
    else:
        clip = run.p("run.json").is_file() and run.read_json("run.json").get("kind") == "clip"
        face_url = None if clip and not run.p("face.jpg").is_file() else claude.data_url(run.need("face.jpg", "plan"))
        audio_ref, mode = (None, "none")
        if audio_source or audio_url:
            audio_ref, mode = _audio_ref(run, audio_url, audio_source)
        _keep(run)                                    # the earlier render, while its request is still on disk
        payload = muse.build_payload(
            st, prompt=prompt, duration=duration, aspect=aspect, face_data_url=face_url, audio_ref_url=audio_ref
        )
        run.write_json(f"{label}.inputs.json", _inputs(run))      # before the request, which dates the submission
        run.write_json(f"{label}.request.json", _redacted(payload))
        say(f"Submitting {duration}s to {st.muse_model} (voice reference: {mode})...")
        unanswered = run.p(f"{label}.unanswered.json")    # stays if nothing says whether the job was taken
        earlier = unanswered.is_file()                    # an earlier submit that was never answered either
        run.write_json(unanswered.name, {"submitted": True})
        try:
            job = muse.submit(st, payload)
        except ApiError as err:
            if err.never_sent or 400 <= err.status < 500 and err.status != 408:     # nothing was bought
                if not earlier:                                                      # says nothing about that one
                    unanswered.unlink(missing_ok=True)
            else:
                say("No usable answer came back, so the job may have been accepted and billed. Check your "
                    "OpenRouter activity before paying again.")
            if err.status != 402:
                raise
            say(f"\n{err}{GUIDE_CREDITS}")
            raise SystemExit(4) from None
        run.write_json(pending.name, {"id": job["id"], "polling_url": job["polling_url"], "voice_reference": mode})
        unanswered.unlink(missing_ok=True)
        say(f"  job {job['id']} accepted.")

    def tick(status: str, elapsed: float) -> None:
        say(f"  ... {status} ({int(elapsed)}s)")

    busy = run.p(f"{label}.collecting")      # locked for as long as a process is waiting for this job
    lock = muse.hold(busy)
    try:
        done = muse.wait(st, job["polling_url"], on_tick=tick)
        if done["status"] == "completed":
            _keep_before_overwriting(run, out_name)   # an earlier render is about to be written over
            muse.download(st, done, run.p(out_name))
    except (ApiError, OSError, KeyboardInterrupt):
        say(f"\nJob {job['id']} was accepted and is not lost. Collect it, without buying another, with "
            f"`python vlog.py {label} --run {_shown(run.dir)}` (on the page: Collect the paid render).")
        raise
    finally:
        if lock:
            lock.close()
            with contextlib.suppress(OSError):
                busy.unlink()
    if done["status"] != "completed":
        pending.unlink(missing_ok=True)
        raise SystemExit(f"Muse job ended as {done['status']}: {done.get('error', 'no detail')}")
    _date_from_submission(run, run.p(out_name), label)
    pending.unlink(missing_ok=True)
    cost = (done.get("usage") or {}).get("cost")
    run.log({"step": label, "job_id": job["id"], "voice_reference": mode, "cost_usd": cost, "file": out_name})
    say(f"  saved {out_name}" + (f"  (billed ${cost})" if cost is not None else ""))
    _keep(run)
    return {"mode": mode, "cost": cost}


GUIDE_CREDITS = """
OpenRouter refused the job before it reached Muse, so nothing was charged for a video.
While a job renders, OpenRouter holds its estimated cost against a share of your credit balance. This
job's estimate is larger than that share, even if the final charge would fit your balance. The share
is not published: in one real case a $2.40 render was refused with $4.75 of credits.
Add credits at openrouter.ai/settings/credits, or make the video shorter, then run this step again."""


GUIDE_AUDIO = """
Muse (or its provider) rejected the audio reference. Two ways forward:
  1. Host voice.mp3 at a public https URL (an unguessable name, deleted afterwards, since it is
     your voice) and render again with that URL: the box beside Render on the page, or
     --audio-url <URL> in a terminal. The docs say public URLs are the safe form for audio.
  2. If the error names a different field type, set MUSE_AUDIO_REF_TYPE in .env.
Nothing was spent on a video. (Muse can also use its own voice instead: tick that box on the page,
or add --allow-native-voice in a terminal.)"""


def step_probe(
    st: Settings, run: Run, *, audio_url: str | None, yes: bool, max_usd: float | None = None, warning: str = "",
) -> None:
    """A 4-second, ~$0.32 test: does Muse accept the face + voice references, and does it lip-sync?"""
    _need_script(run)
    meta = run.read_json("run.json")
    collecting = run.p("probe.job.json").is_file()      # a job already submitted costs nothing more to collect
    prompt, audio = "", None
    if not collecting:
        plan = run.plan(scene=True)
        spans = _spans(run, plan)
        probe_audio = media.trim_pad_audio(run.need("voice.wav", "voice"), run.p("probe_audio.wav"), 4)
        audio = media.to_mp3(probe_audio, run.p("probe_audio.mp3"))
        prompt = pb.fallback_video_prompt(
            plan, spans, duration=4, aspect=meta["aspect"], audio_ref=True, only_first_line=True
        )
        _agree_price(st, "Probe: 4s of Muse Video 2", 4, yes=yes, max_usd=max_usd,
                     warnings=(warning, muse.unanswered(run.dir, "probe")))
    try:
        _generate(
            st, run, prompt=prompt, duration=4, aspect=meta["aspect"], audio_source=audio,
            audio_url=audio_url, out_name="probe.mp4", label="probe", collecting=collecting,
        )
    except muse.AudioRefRejected as err:
        say(f"\n{err}{GUIDE_AUDIO}")
        raise SystemExit(3) from None
    info = media.probe(run.p("probe.mp4"))
    say(
        f"\nProbe done: {info['duration']:.1f}s, {info['width']}x{info['height']}, "
        f"audio={'yes' if info['has_audio'] else 'NO'}.\n"
        f"Watch {_shown(run.p('probe.mp4'))} and check three things: the face matches the photo, the voice sounds "
        f"like yours, and the lips follow the words. If yes, make the full render (Render on the page; in a "
        f"terminal, `python vlog.py video`)."
    )


def step_video(
    st: Settings, run: Run, *, audio_url: str | None, allow_native_voice: bool, yes: bool,
    max_usd: float | None = None, warning: str = "",
) -> None:
    meta = run.read_json("run.json")
    duration, aspect = meta["duration"], meta["aspect"]
    clip = meta.get("kind") == "clip"
    collecting = run.p("video.job.json").is_file()      # a job already submitted costs nothing more to collect
    if not collecting:
        run.need("video_prompt.txt", "direct")
        if not clip:
            run.plan()      # `finish` reads it: say that it cannot before the render is bought, not after
            run.need("voice.mp3", "voice")
        _agree_price(st, f"Full render: {duration}s", duration, yes=yes, max_usd=max_usd,
                     warnings=(warning, muse.unanswered(run.dir, "video")))
    # read after the price was agreed, so that an edit made while the question was open is sent
    prompt = "" if collecting else run.p("video_prompt.txt").read_text(encoding="utf-8")
    if clip:
        _generate(
            st, run, prompt=prompt, duration=duration, aspect=aspect, audio_source=None, audio_url=None,
            out_name="clip.mp4", label="video", collecting=collecting,
        )
        return
    try:
        _generate(
            st, run, prompt=prompt, duration=duration, aspect=aspect,
            audio_source=None if collecting else run.need("voice.mp3", "voice"),
            audio_url=audio_url, out_name="muse_raw.mp4", label="video", collecting=collecting,
        )
    except muse.AudioRefRejected as err:
        if not allow_native_voice:
            say(f"\n{err}{GUIDE_AUDIO}")
            raise SystemExit(3) from None
        say(f"\n{err}\nContinuing without the voice reference, as requested (Muse will voice the speaker itself).")
        prompt = step_direct(st, run, use_claude=True, audio_ref=False)
        _generate(
            st, run, prompt=prompt, duration=duration, aspect=aspect, audio_source=None, audio_url=None,
            out_name="muse_raw.mp4", label="video",
        )


# --------------------------------------------------------------------------- 5. finish
def _heard(st: Settings, run: Run, audio: Path, label: str) -> list[dict] | None:
    """Word timestamps for an audio file, snapped onto the sound itself. The transcript is cached
    by content. None if speech-to-text is unavailable."""
    cache = run.p(f"heard_{label}_{hashlib.sha1(audio.read_bytes()).hexdigest()[:10]}.json")
    if cache.is_file():
        words = json.loads(cache.read_text(encoding="utf-8"))
    else:
        try:
            words = cartesia.transcribe(st, audio)["words"]
        except (ApiError, ConfigError) as err:
            say(f"  note: could not listen to the {label} audio ({str(err).strip()[:160]}).")
            return None
        cache.write_text(json.dumps(words, indent=1) + "\n", encoding="utf-8")
    return align.snap_to_sound(words, *media.sound_levels(audio))


def _revoice(st: Settings, run: Run, plan: dict, tempos: dict[int, float], duration: float) -> list[dict] | None:
    """Re-record the lines the video speaks clearly faster or slower than the voice track does, at
    the video's pace, and rebuild the track from them (voice_paced.wav). A person talking faster
    sounds different from a recording played faster, so a time-stretch is left with only the last
    few percent. Returns the new line spans, or None when no line needed it.

    The voice model treats speed as guidance, so each new take is measured, a second one is tried
    if the first misses, and a take is used only if it is closer to the video's pace than the original.
    """
    off = {line_id: ratio for line_id, ratio in tempos.items() if not REVOICE_OUTSIDE[0] <= ratio <= REVOICE_OUTSIDE[1]}
    if not off:
        return None
    voice_id = cartesia.resolve_voice_id(st)
    clips, changed = [], []
    for line in plan["lines"]:
        clip = _line_clip(st, run, voice_id, line)
        if line["id"] in off:
            got = media.wav_duration(clip)
            target = got / off[line["id"]]
            best, miss, speed = clip, abs(math.log(got / target)), float(line["speed"])
            for _ in range(2):
                speed = round(min(max(speed * got / target, 0.6), 1.5), 2)
                take = _line_clip(st, run, voice_id, dict(line, speed=speed))
                got = media.wav_duration(take)
                if abs(math.log(got / target)) < miss:
                    best, miss = take, abs(math.log(got / target))
                if miss < 0.08:
                    break
            if best is not clip:
                changed.append(str(line["id"]))
            clip = best
        clips.append(clip)
    if not changed:
        return None
    pauses = [line["pause_after"] for line in plan["lines"]]
    spans = media.assemble_voice(clips, pauses, lead_in=LEAD_IN, total=duration, out=run.p("voice_paced.wav"))
    say(f"  re-recorded line {', '.join(changed)} at the pace the video speaks, so the voice is not stretched.")
    return [{"id": line["id"], "start": a, "end": b} for line, (a, b) in zip(plan["lines"], spans)]


def _fit_voice(
    st: Settings, run: Run, plan: dict, spans: list[dict], track_words: list[dict], video_words: list[dict],
    duration: float, *, bed: bool, revoice: bool, video: str = "muse_raw.mp4",
) -> dict | None:
    """The Cartesia voice, rebuilt so every phrase sits on the video's own speech (voice_fitted.wav).
    None if nothing could be placed."""
    source = run.p("voice.wav")
    video_sound = media.sound_levels(run.p("stt_video.wav"))
    pieces, words = align.fit_voice(
        plan, track_words, video_words, spans, media.sound_levels(source), video_sound, duration
    )
    if pieces and revoice and align.pace_is_measurable(video_sound[1]):
        # The first fit shows how much faster or slower the video speaks each line. Those lines are
        # recorded again at that pace and fitted again; the new takes stay only if they needed less
        # stretching than the first ones.
        try:
            paced = _revoice(st, run, plan, align.line_pace(pieces), duration)
        except (ApiError, ConfigError) as err:
            say(f"  note: could not re-record lines at the video's pace ({str(err).strip()[:160]}).")
            paced = None
        if paced:
            heard = _heard(st, run, media.extract_audio(run.p("voice_paced.wav"), run.p("stt_paced.wav")), "paced")
            again, share = align.align(plan, heard) if heard else ([], 0.0)
            better = None
            if share >= 0.6:
                again = align.restore_pauses(again, video_words, *media.sound_levels(run.p("stt_paced.wav")))
                better = align.fit_voice(
                    plan, again, video_words, paced, media.sound_levels(run.p("voice_paced.wav")), video_sound, duration
                )
            if better and better[0] and align.strain(better[0]) <= align.strain(pieces) + 1e-6:
                source, (pieces, words) = run.p("voice_paced.wav"), better
            else:
                say("  the new takes did not sit closer to the video's pace, so the first takes are used.")
    if not pieces:
        return None
    media.fitted_voice(source, pieces, run.p("voice_fitted.wav"), duration=duration)
    fitted_sound = media.sound_levels(run.p("voice_fitted.wav"))
    under = None
    if bed:
        windows = align.duck_windows(pieces, video_words)
        steady = media.sound_levels(media.ambience(run.p(video), run.p("ambience.wav")))
        under = {
            "windows": windows, "duck_db": BED_DUCK_DB,
            "voice_db": align.level_gap(video_sound[1], fitted_sound[1]),
            "ambience_db": align.ambience_gain(video_sound[1], steady[1], windows, video_sound[0]),
        }
    return {
        "audio": "voice_fitted.wav", "words": words, "bed": under, "pieces": pieces, "source": source.name,
        "match": align.voice_match(plan, words, fitted_sound, video_sound, pieces=pieces),
    }


def step_finish(
    st: Settings,
    run: Run,
    *,
    captions: str = "full",
    receipt: bool = True,
    badge_from: str = "reveal",
    stt: bool = True,
    upscale: bool = True,
    fit: bool = True,
    bed: bool = True,
    revoice: bool = False,
    source: str = "muse_raw.mp4",
    tag: str = "",
) -> list[Path]:
    """Phone-ready masters: 1080 wide, text inside the platform-safe area, loudness set for mobile.

    `source` is the picture to finish (muse_raw.mp4, or an edited copy such as muse_edit.mp4 from the
    `retouch` step). A `tag` is added to the output names (final_native_edit.mp4) so a finished cut
    from another source is never overwritten.

    final_native.mp4 keeps the video's own voice (lips in sync by construction).
    final_joe.mp4 carries the real Cartesia voice. The video model speaks the lines with its own
    timing, so the track is rebuilt phrase by phrase to sit on the video's lips (`fit`), and it is
    mixed over the video's own sound, which steps back while a line is spoken (`bed`). `revoice`
    first records again the lines the video speaks at a clearly different pace. It is off unless
    asked for: it swaps in takes nobody has listened to, and a voice that takes its pacing from its
    source recordings (a Cartesia Professional Voice Clone) hardly follows the speed it is asked for.
    """
    _need_script(run)
    media.need_ffmpeg()
    meta, plan = run.read_json("run.json"), run.plan()
    spans = run.read_json(run.need("timings.json", "voice").name)["spans"]
    run.need(source, "video" if source == "muse_raw.mp4" else "retouch")
    suffix = f"_{tag}" if tag else ""
    _keep_before_overwriting(run, f"final_native{suffix}.mp4", f"final_joe{suffix}.mp4")
    info = media.probe(run.p(source))
    duration = info["duration"]
    width, height = media.output_size(info["width"] or 720, info["height"] or 1280, upscale)
    planned = align.planned_words(plan, spans)

    def timed(label: str, audio: Path) -> tuple[list[dict], bool]:
        heard = _heard(st, run, audio, label) if stt else None
        if heard:
            words, share = align.align(plan, heard)
            if share >= 0.6:
                say(f"  {label} audio: heard {share:.0%} of the script; text follows the real timing.")
                return words, True
            say(f"  note: only {share:.0%} of the script was recognized in the {label} audio.")
        say(f"  {label} audio: text follows the planned timeline.")
        return planned, False

    if stt:
        say("Listening for word timing...")
    track_words, track_heard = timed("track", media.extract_audio(run.need("voice.wav", "voice"), run.p("stt_track.wav")))
    native_words, native_heard = planned, False
    if info["has_audio"]:
        native_words, native_heard = timed("video", media.extract_audio(run.p(source), run.p("stt_video.wav")))

    if track_heard and native_heard:      # each performance shows where the other's timestamps swallowed a pause
        native_words, track_words = (
            align.restore_pauses(native_words, track_words, *media.sound_levels(run.p("stt_video.wav"))),
            align.restore_pauses(track_words, native_words, *media.sound_levels(run.p("stt_track.wav"))),
        )
    joe = None
    if fit and track_heard and native_heard:
        say("Moving the Cartesia voice onto the video's lips...")
        joe = _fit_voice(st, run, plan, spans, track_words, native_words, duration, bed=bed, revoice=revoice, video=source)
    cuts = [("native", None, native_words, None)]
    cuts.append(("joe", joe["audio"], joe["words"], joe["bed"]) if joe else ("joe", "voice.wav", track_words, None))

    outputs = []
    for stem, audio, words, under in cuts:
        events = align.caption_events(plan, words, mode=captions, duration=duration)
        window = align.receipt_window(plan, words, duration) if receipt else None
        split = (
            window is not None and meta["aspect"] == "9:16" and window[1] - window[0] >= 1.0
            and run.p("face.jpg").is_file()
        )
        labels = []
        if split:
            # The two labels meet at the seam: the photo's bottom-left corner, the video's top-left.
            box, inset = media.receipt_layout(width, height), round(width * 0.018)
            labels = [
                (*window, 1, box["x"] + inset, box["top"] + box["side"] - inset, "INPUT: 1 PHOTO"),
                (*window, 7, box["x"] + inset, box["bottom"] + inset, "OUTPUT: AI VIDEO"),
            ]
        media.write_ass(
            run.p(f"captions_{stem}{suffix}.ass"), events=events, badge=meta.get("badge") or None, duration=duration,
            width=width, height=height, badge_from=align.badge_time(plan, words, badge_from), labels=labels,
            badge_hide=window if split else None,
        )
        outputs.append(media.finalize(
            workdir=run.dir, video=source, out=f"final_{stem}{suffix}.mp4", audio=audio, ass=f"captions_{stem}{suffix}.ass",
            upscale=upscale, comment=AI_NOTE, bed=under,
            receipt={"image": "face.jpg", "start": window[0], "end": window[1]} if split else None,
        ))

    before = align.sync_report(plan, native_words, track_words) if native_heard and track_heard else []
    if joe:
        measured = align.trusted_offsets(joe["match"], MATCH_FLOOR)
    else:
        measured = [(row["line_id"], row["offset"]) for row in before]
    worst = max((abs(offset) for _, offset in measured), default=None)
    run.write_json(f"sync_report{suffix}.json", {
        "fitted": bool(joe), "worst_offset_s": worst, "lines": joe["match"] if joe else before,
        "before_fit": before, "pieces": joe["pieces"] if joe else [], "voice_source": joe["source"] if joe else "voice.wav",
    })
    run.log({"step": "finish", "source": source, "outputs": [o.name for o in outputs], "fitted": bool(joe),
             "worst_lip_offset_s": worst})
    _keep(run)
    say(f"\nFinished cuts for phones ({width}x{height}, captions inside the app-safe area):")
    say(f"  {_shown(outputs[0])}   <- the video's own voice; lips are in sync by construction")
    if joe:
        say(f"  {_shown(outputs[1])}   <- your Cartesia voice, moved onto the video's lips"
            + (", over the video's own sound" if joe["bed"] else ""))
        moved = max((abs(row["offset"]) for row in before), default=0.0)
        tempos = [piece["tempo"] for piece in joe["pieces"]]
        say(f"Voice match: the video spoke up to {moved:.2f}s away from the voice track. {len(joe['pieces'])} phrases "
            f"were moved onto its timing and played at {min(tempos):.0%} to {max(tempos):.0%} speed.")
        if worst is None:
            say("  The result could not be measured against the video's own sound; compare the two cuts by eye.")
        elif worst > SYNC_LIMIT:
            late = ", ".join(str(n) for n in sorted({n for n, offset in measured if abs(offset) > SYNC_LIMIT}))
            say(f"  Measured on the finished audio: up to {worst:.2f}s off the video's own speech (line {late}). "
                f"Check those lines by eye; {outputs[0].name} is the safe cut.  (details: sync_report{suffix}.json)")
        else:
            say(f"  Measured on the finished audio: within {worst:.2f}s of the video's own speech on "
                f"{len({n for n, _ in measured})} of {len(joe['match'])} lines.  (details: sync_report{suffix}.json)")
        for piece in joe["pieces"]:
            if piece["guessed"] and not piece["cue"]:
                say(f'  note: "{piece["text"]}" was not recognized in the video, so its place is an estimate.')
            if piece["cut"] >= 0.08:
                say(f'  note: {piece["cut"]:.2f}s of sound after "{piece["text"]}" did not fit before the next phrase and was faded out.')
            if piece["lead_dropped"]:
                say(f'  note: the sound before "{piece["text"]}" was left out; the video left no room for it.')
    else:
        say(f"  {_shown(outputs[1])}   <- your exact Cartesia track laid over the picture, not moved")
        if worst is None:
            say("Lip sync of the Cartesia track could not be measured; compare the two cuts by eye.")
        elif worst > SYNC_LIMIT:
            say(f"Lip sync: the video speaks up to {worst:.2f}s away from the Cartesia track, so "
                f"{outputs[1].name} will drift. Post {outputs[0].name}.  (details: sync_report{suffix}.json)")
        else:
            say(f"Lip sync: the Cartesia track is within {worst:.2f}s of the video's own speech on every line.")
    return outputs


# --------------------------------------------------------------------------- 5b. retouch
def step_retouch(st: Settings, run: Run, *, config: str = "retouch.json", source: str = "muse_raw.mp4",
                 out: str = "muse_edit.mp4") -> Path:
    """Repair a finished render without a new Muse call (no paid request is made).

    The zone file (retouch.json in the run folder) lists head-locked tooth zones, an optional snow layer and
    an optional span to cut out; see README, "Repairing a render". The result is a near-lossless copy,
    muse_edit.mp4, that `finish --source muse_edit.mp4` turns into the phone cuts."""
    from . import retouch

    media.need_ffmpeg()
    if not run.p(config).is_file():
        raise ConfigError(f"{config} is missing in {run.dir.name}. It lists the tooth zones, an optional snow layer "
                          "and an optional cut (see README, 'Repairing a render').")
    source_path = run.need(source, "video")
    cfg = run.read_json(config)
    _keep_before_overwriting(run, out)
    say(f"Retouching {source} -> {out} (no new Muse call)...")
    try:
        report = retouch.retouch_video(source_path, run.p(out), cfg, say=say)
    except (RuntimeError, ValueError) as err:
        raise ConfigError(str(err)) from err
    run.log({"step": "retouch", "source": source, "out": out, **report})
    cut = report["cut"]
    say(f"Wrote {_shown(run.p(out))}: {report['frames_out']} frames ({report['frames_out'] / report['fps']:.2f}s)"
        + (f", frames {cut[0]}-{cut[1] - 1} cut out" if cut else "")
        + f", {report['zones']} tooth zone(s)" + (", snow layer" if report["snow"] else "") + ".")
    _keep(run)
    say(f"Next: the phone cuts from {out} (Finish on the page; in a terminal, `python vlog.py finish --source {out}`).")
    return run.p(out)


# --------------------------------------------------------------------------- 6. critique
def step_critique(st: Settings, run: Run) -> dict:
    _need_script(run)
    video = run.need("muse_raw.mp4", "video")
    checks = run.read_json(run.need("frame_checks.json", "direct").name)
    written = run.need("video_prompt.txt", "direct")
    plan = run.plan()
    frames = media.extract_frames(video, [c["t"] for c in checks], run.p("frames"))
    say("Claude is reviewing keyframes...")
    result = claude.critique_video(
        st, plan=plan,
        video_prompt=written.read_text(encoding="utf-8"),
        frames=frames, frame_checks=checks,
    )
    run.write_json("critique.json", result)
    run.p("video_prompt.revised.txt").write_text(result["revised_video_prompt"], encoding="utf-8")
    scores = result["scores"]
    say("  scores: " + ", ".join(f"{k}={v}/10" for k, v in scores.items()))
    say(f"  verdict: {result['verdict']}")
    for problem in result["problems"]:
        say(f"  - problem: {problem}")
    for fix in result["prompt_fixes"]:
        say(f"  - fix: {fix}")
    say(f"Revised prompt saved to {run.p('video_prompt.revised.txt').name}; copy it over video_prompt.txt to retry.")
    return result

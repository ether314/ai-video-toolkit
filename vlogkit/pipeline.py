"""Orchestration. Each step reads and writes files in a run folder, so any step can be re-run alone.

plan -> voice (measure) -> direct (timecoded prompt) -> [probe] -> video -> finish -> [critique]

Muse performs the dialogue itself, so the Cartesia track is its voice reference and the timing plan.
`finish` listens to what was actually said (speech-to-text word timestamps) before it places text.

A Muse submission may be paid for once OpenRouter accepts it, even if its reply never arrives. So
<label>.unconfirmed.json is written before the POST and removed only when the job id is saved or the
request is refused (HTTP 4xx). While it is there, the step submits again only with --resubmit, and a
refused resubmission leaves it as it was. It also stops `run`, in any folder, until `run --resubmit`
has acknowledged it once.
"""
from __future__ import annotations

import base64
import hashlib
import json
import math
import re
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


# --------------------------------------------------------------------------- run folder
class Run:
    def __init__(self, path: Path):
        self.dir = path

    @staticmethod
    def create(slug: str) -> "Run":
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        path = RUNS_DIR / f"{stamp}-{re.sub(r'[^a-z0-9]+', '-', slug.lower()).strip('-')[:30] or 'vlog'}"
        (path / "lines").mkdir(parents=True)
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
        return json.loads(self.p(name).read_text(encoding="utf-8"))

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
        say(f"{message}  [--yes]")
        return
    refusal = f"{message}\nRefusing to spend without confirmation; re-run with --yes."
    # On Windows a NUL stdin still reports isatty() == True, so EOF must be handled as well.
    if not sys.stdin or not sys.stdin.isatty():
        raise SystemExit(refusal)
    try:
        answer = input(f"{message}  Continue? [y/N] ")
    except EOFError:
        raise SystemExit(refusal) from None
    if answer.strip().lower() not in ("y", "yes"):
        raise SystemExit("Cancelled. Nothing was spent.")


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
            plan = json.loads(plan_file.read_text(encoding="utf-8"))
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
    except (ValueError, KeyError, TypeError) as err:
        raise ConfigError(f"The plan is not usable: {err}") from None
    run.write_json("plan.json", plan)
    run.write_json(
        "run.json",
        {
            "name": name, "duration": duration, "aspect": aspect, "reveal": plan["reveal"],
            "brief": brief, "badge": badge, "sample": sample,
            "models": {"claude": st.claude_model, "muse": st.muse_model, "tts": st.cartesia_model},
        },
    )
    show_plan(plan, duration, notes)
    say(f"\nRun folder: {run.dir}")
    return run


def show_plan(plan: dict, duration: int, notes: list[str]) -> None:
    words, budget = pb.word_count(plan), pb.word_budget(duration)
    say(f"\n  {plan['title']}  [{plan['reveal']} reveal]\n  {plan['logline']}\n")
    for line in plan["lines"]:
        say(f"  {line['id']}. ({line['beat']}/{line['emotion']}) {line['text']}")
    say(f"\n  {words} words (budget {budget}).")
    for note in notes:
        say(f"  note: {note}")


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
    media.need_ffmpeg()
    meta, plan = run.read_json("run.json"), run.read_json("plan.json")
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
                "Script is too long for the clip. Shorten plan.json by hand, or use a longer --duration."
            )
        say("  Claude is tightening the script...")
        measured = [
            {"id": ln["id"], "start": s, "end": e, "text": ln["text"]}
            for ln, (s, e) in zip(plan["lines"], spans)
        ]
        plan["lines"] = claude.trim_script(st, plan=plan, spans=measured, budget_s=budget, duration=duration)
        plan, notes = pb.validate_plan(plan)
        run.write_json("plan.json", plan)
        show_plan(plan, duration, notes)
    media.assemble_voice(clips, pauses, lead_in=LEAD_IN, total=duration, out=run.p("voice.wav"))
    media.to_mp3(run.p("voice.wav"), run.p("voice.mp3"))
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
    return timings


# --------------------------------------------------------------------------- 3. direct
def step_direct(st: Settings, run: Run, *, use_claude: bool = True, audio_ref: bool = True) -> str:
    meta, plan = run.read_json("run.json"), run.read_json("plan.json")
    spans = run.read_json(run.need("timings.json", "voice").name)["spans"]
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


def _marker(run: Run, label: str) -> Path:
    return run.p(f"{label}.unconfirmed.json")


def _unconfirmed(marker: Path) -> bool:
    """True if a submission went out and nothing says whether OpenRouter took it."""
    label = marker.name.removesuffix(".unconfirmed.json")
    return marker.is_file() and not marker.with_name(f"{label}.job.json").is_file()


def _maybe_bought(marker: Path, advice: str = "run the command with --resubmit.") -> str:
    return (
        "\nThis job may already be bought: a submission went out and no usable reply came back."
        "\nCheck openrouter.ai/activity before trying again. If it is not there, or you accept paying again,"
        f"\n{advice}  (marker: {marker})"
    )


def _guard_unconfirmed(marker: Path, resubmit: bool) -> None:
    """--yes agrees to a price, not to paying twice: only --resubmit gets past an unconfirmed job."""
    if not _unconfirmed(marker):
        return
    if not resubmit:
        say(_maybe_bought(marker))
        raise SystemExit(5)
    say(f"  note: --resubmit: going ahead although {marker.name} in {marker.parent.name} was never confirmed.")


def guard_new_run(*, resubmit: bool) -> None:
    """`run` starts a new folder each time, so it looks for unconfirmed jobs in all of them.
    --resubmit acknowledges the ones it passes, so they do not stop a later `run`. Each marker stays:
    submitting that episode again still takes --resubmit in its own folder."""
    for marker in sorted(RUNS_DIR.glob("*/*.unconfirmed.json")):
        if not _unconfirmed(marker):
            continue
        try:
            record = json.loads(marker.read_text(encoding="utf-8"))
        except ValueError:      # half-written: still unconfirmed
            record = {}
        if record.get("acknowledged"):
            continue
        if not resubmit:
            label = marker.name.removesuffix(".unconfirmed.json")
            say(_maybe_bought(marker, (
                f"retry that episode (vlog.py {label} --run \"{marker.parent}\" --resubmit), or make a new one"
                "\nby adding --resubmit to `run`, which is needed only once for this job."
            )))
            raise SystemExit(5)
        Run(marker.parent).write_json(marker.name, {**record, "acknowledged": True})
        say(f"  note: --resubmit: {marker.name} in {marker.parent.name} was never confirmed; it will not stop `run` again.")


def _kept_note(run: Run, name: str) -> str:
    dest = run.p(name)
    return f" The current {name} is kept as {muse.backup_path(dest).name}." if dest.exists() else ""


def _generate(
    st: Settings, run: Run, *, prompt: str, duration: int, aspect: str, audio_source: Path | None,
    audio_url: str | None, out_name: str, label: str,
) -> dict:
    pending, marker = run.p(f"{label}.job.json"), _marker(run, label)
    if pending.is_file():
        # Submitted earlier and never collected (a dropped connection, a closed window): collect it.
        job = run.read_json(pending.name)
        mode = job.get("voice_reference", "unknown")
        say(f"Picking up job {job['id']}, which was already submitted. Nothing new is bought.")
        marker.unlink(missing_ok=True)
    else:
        face_url = claude.data_url(run.need("face.jpg", "plan"))
        audio_ref, mode = (None, "none")
        if audio_source or audio_url:
            audio_ref, mode = _audio_ref(run, audio_url, audio_source)
        payload = muse.build_payload(
            st, prompt=prompt, duration=duration, aspect=aspect, face_data_url=face_url, audio_ref_url=audio_ref
        )
        run.write_json(f"{label}.request.json", _redacted(payload))
        say(f"Submitting {duration}s to {st.muse_model} (voice reference: {mode})...")
        st.openrouter()     # a missing key must stop here, before anything counts as sent
        # A refusal of this request says nothing about an earlier unconfirmed one, so keep that record.
        earlier = marker.read_text(encoding="utf-8") if marker.is_file() else None
        attempt = {"at": datetime.now().isoformat(timespec="seconds"), "seconds": duration}
        run.write_json(marker.name, attempt)    # before the POST: a killed process leaves it behind too
        try:
            job = muse.submit(st, payload)
        except ApiError as err:
            if not 400 <= err.status < 500:     # network error, 5xx, unreadable reply
                run.write_json(marker.name, {**attempt, "error": str(err)})
                say(f"\n{err}{_maybe_bought(marker)}")
                raise SystemExit(5) from None
            if earlier is None:
                marker.unlink()                 # refused, so nothing was bought
            else:
                marker.write_text(earlier, encoding="utf-8")
                say("  note: an earlier submission of this step is still unconfirmed and may be bought "
                    "(openrouter.ai/activity).\n  Submitting it again still takes --resubmit.")
            if err.status != 402:
                raise
            say(f"\n{err}{GUIDE_CREDITS}")
            raise SystemExit(4) from None
        run.write_json(pending.name, {"id": job["id"], "polling_url": job["polling_url"], "voice_reference": mode})
        marker.unlink()
        say(f"  job {job['id']} accepted.")

    def tick(status: str, elapsed: float) -> None:
        say(f"  ... {status} ({int(elapsed)}s)")

    done = muse.wait(st, job["polling_url"], on_tick=tick)
    if done["status"] != "completed":
        pending.unlink(missing_ok=True)
        raise SystemExit(f"Muse job ended as {done['status']}: {done.get('error', 'no detail')}")
    kept = muse.download(st, done, run.p(out_name))
    pending.unlink(missing_ok=True)
    cost = (done.get("usage") or {}).get("cost")
    entry = {"step": label, "job_id": job["id"], "voice_reference": mode, "cost_usd": cost, "file": out_name}
    if kept:
        say(f"  the earlier {out_name} is now {kept.name}")
        entry["previous_file"] = kept.name
    run.log(entry)
    say(f"  saved {out_name}" + (f"  (billed ${cost})" if cost is not None else ""))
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
     your voice) and re-run with --audio-url <URL>. The docs say public URLs are the safe form for audio.
  2. If the error names a different field type, set MUSE_AUDIO_REF_TYPE in .env.
Nothing was spent on a video. (--allow-native-voice generates with Muse's own voice instead.)"""


def step_probe(st: Settings, run: Run, *, audio_url: str | None, yes: bool, resubmit: bool = False) -> None:
    """A 4-second, ~$0.32 test: does Muse accept the face + voice references, and does it lip-sync?"""
    meta, plan = run.read_json("run.json"), run.read_json("plan.json")
    spans = run.read_json(run.need("timings.json", "voice").name)["spans"]
    probe_audio = media.trim_pad_audio(run.need("voice.wav", "voice"), run.p("probe_audio.wav"), 4)
    media.to_mp3(probe_audio, run.p("probe_audio.mp3"))
    prompt = pb.fallback_video_prompt(
        plan, spans, duration=4, aspect=meta["aspect"], audio_ref=True, only_first_line=True
    )
    _guard_unconfirmed(_marker(run, "probe"), resubmit)
    price = muse.price_per_second(st)
    if not run.p("probe.job.json").is_file():       # a job already submitted costs nothing more to collect
        confirm(yes, f"Probe: 4s of Muse Video 2 at ${price:.2f}/s = about ${4 * price:.2f}."
                + _kept_note(run, "probe.mp4"))
    try:
        _generate(
            st, run, prompt=prompt, duration=4, aspect=meta["aspect"], audio_source=run.p("probe_audio.mp3"),
            audio_url=audio_url, out_name="probe.mp4", label="probe",
        )
    except muse.AudioRefRejected as err:
        say(f"\n{err}{GUIDE_AUDIO}")
        raise SystemExit(3) from None
    info = media.probe(run.p("probe.mp4"))
    say(
        f"\nProbe done: {info['duration']:.1f}s, {info['width']}x{info['height']}, "
        f"audio={'yes' if info['has_audio'] else 'NO'}.\n"
        f"Watch {run.p('probe.mp4')} and check three things: the face matches the photo, the voice sounds "
        f"like yours, and the lips follow the words. If yes, run the full `video` step."
    )


def step_video(
    st: Settings, run: Run, *, audio_url: str | None, allow_native_voice: bool, yes: bool, resubmit: bool = False
) -> None:
    meta = run.read_json("run.json")
    duration, aspect = meta["duration"], meta["aspect"]
    prompt = run.need("video_prompt.txt", "direct").read_text(encoding="utf-8")
    _guard_unconfirmed(_marker(run, "video"), resubmit)
    price = muse.price_per_second(st)
    if not run.p("video.job.json").is_file():       # a job already submitted costs nothing more to collect
        confirm(yes, f"Full render: {duration}s at ${price:.2f}/s = about ${duration * price:.2f}."
                + _kept_note(run, "muse_raw.mp4"))
    try:
        _generate(
            st, run, prompt=prompt, duration=duration, aspect=aspect, audio_source=run.need("voice.mp3", "voice"),
            audio_url=audio_url, out_name="muse_raw.mp4", label="video",
        )
    except muse.AudioRefRejected as err:
        if not allow_native_voice:
            say(f"\n{err}{GUIDE_AUDIO}")
            raise SystemExit(3) from None
        say(f"\n{err}\nContinuing without the voice reference, as requested (Muse will voice the speaker itself).")
        # No Claude call and no new prompt: nobody asked for either. video_prompt.txt stays as it is.
        native = pb.without_audio_ref(prompt)
        run.p("video_prompt.native_voice.txt").write_text(native, encoding="utf-8")
        if native == prompt:
            say("  no @Audio1 wording found, so your prompt is sent unchanged (video_prompt.native_voice.txt)."
                "\n  Check it for mentions of an attached voice: none is attached.")
        else:
            say("  sending your prompt with only the voice-reference wording changed (video_prompt.native_voice.txt).")
        prompt = native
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
    media.need_ffmpeg()
    meta, plan = run.read_json("run.json"), run.read_json("plan.json")
    spans = run.read_json(run.need("timings.json", "voice").name)["spans"]
    run.need(source, "video" if source == "muse_raw.mp4" else "retouch")
    suffix = f"_{tag}" if tag else ""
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
    say(f"\nFinished cuts for phones ({width}x{height}, captions inside the app-safe area):")
    say(f"  {outputs[0]}   <- the video's own voice; lips are in sync by construction")
    if joe:
        say(f"  {outputs[1]}   <- your Cartesia voice, moved onto the video's lips"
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
        say(f"  {outputs[1]}   <- your exact Cartesia track laid over the picture, not moved")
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
    say(f"Retouching {source} -> {out} (no new Muse call)...")
    try:
        report = retouch.retouch_video(source_path, run.p(out), cfg, say=say)
    except (RuntimeError, ValueError) as err:
        raise ConfigError(str(err)) from err
    run.log({"step": "retouch", "source": source, "out": out, **report})
    cut = report["cut"]
    say(f"Wrote {run.p(out)}: {report['frames_out']} frames ({report['frames_out'] / report['fps']:.2f}s)"
        + (f", frames {cut[0]}-{cut[1] - 1} cut out" if cut else "")
        + f", {report['zones']} tooth zone(s)" + (", snow layer" if report["snow"] else "") + ".")
    say(f"Next: python vlog.py finish --source {out}")
    return run.p(out)


# --------------------------------------------------------------------------- 6. critique
def step_critique(st: Settings, run: Run) -> dict:
    video = run.need("muse_raw.mp4", "video")
    checks = run.read_json(run.need("frame_checks.json", "direct").name)
    frames = media.extract_frames(video, [c["t"] for c in checks], run.p("frames"))
    say("Claude is reviewing keyframes...")
    result = claude.critique_video(
        st, plan=run.read_json("plan.json"),
        video_prompt=run.p("video_prompt.txt").read_text(encoding="utf-8"),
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

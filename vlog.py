#!/usr/bin/env python3
"""Reality-check vlog: Claude writes and directs, Cartesia speaks (Joe), Muse Video 2 films.

  python vlog.py voices                      find your Joe voice id
  python vlog.py plan --face face.png        Claude writes the episode  (add --sample to skip Claude)
  python vlog.py voice                       render Joe's lines, measure timing, trim script if long
  python vlog.py direct                      Claude writes the timecoded Muse prompt
  python vlog.py probe                       4-second ~$0.32 test of face + voice references
  python vlog.py video                       full render (asks before spending)
  python vlog.py retouch                     repair teeth / add snow / cut dead air in the render (no new Muse call)
  python vlog.py finish                      phone-ready 1080x1920 cuts: captions, AI badge, photo split screen
  python vlog.py finish --source muse_edit.mp4   the same, from the retouched copy (files get an _edit tag)
  python vlog.py critique                    Claude reviews keyframes and revises the prompt
  python vlog.py run --face face.png         everything above in order
  python vlog.py clip --theme <id>           start a no-script clip from a trend theme, then `video`

`plan` and `run` also take --theme <id> to write the episode around a trend (see trendscout.py).
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

from trends import brief as trend_brief
from trends.store import Store
from vlogkit import cartesia, config, muse, pipeline as pl, playbook as pb
from vlogkit.config import ConfigError, Settings
from vlogkit.http import ApiError


def dollars(text: str) -> float:
    value = float(text)
    if not 0 <= value < math.inf:          # also turns away "nan", which no price would exceed
        raise ValueError(text)
    return value


def out_of_date(step: str, run: pl.Run) -> str:
    """What the page would warn of before this is bought. "" for nothing, or for a folder outside runs/."""
    from webui.actions import out_of_date as judged

    if run.dir.resolve().parent != config.RUNS_DIR.resolve():
        return ""
    try:
        return judged(step, run.dir.name)
    except Exception:          # noqa: BLE001 - it is only a warning, so it must never stop a step
        return ""


def _waiting_jobs():
    """(step, job file, whether some window is waiting for it now) for every accepted job not yet downloaded."""
    for label in ("video", "probe"):
        for job in sorted(config.RUNS_DIR.glob(f"*/{label}.job.json")):
            yield label, job, muse.held(job.with_name(f"{label}.collecting"))


def waiting_render() -> str:
    """How to collect a render that was paid for and never downloaded. "" if there is none."""
    for label, job, live in _waiting_jobs():
        if not live:
            return (f"A paid render is still waiting to be collected. Collect it first, which buys nothing:\n"
                    f"  python vlog.py {label} --run \"{job.parent}\"\n"
                    f"To start a new episode without it, delete {job}.")
    return ""


def unsettled_elsewhere() -> str:
    """A new episode gets a new folder, so its price question has to say what other folders would."""
    notes = []
    live = [job.parent.name for _, job, waiting in _waiting_jobs() if waiting]
    if live:
        notes.append(f"Another window is still waiting for a render of {max(live)}, already paid for. This buys "
                     "another one.")
    lost = [marker.parent.name for label in ("video", "probe")
            for marker in config.RUNS_DIR.glob(f"*/{label}.unanswered.json")
            if time.time() - marker.stat().st_mtime < 7 * 86400 and muse.unanswered(marker.parent, label)]
    if lost:
        notes.append(f"A render submitted for {max(lost)} got no answer, so it may have been billed. Check your "
                     "OpenRouter activity before paying again.")
    return " ".join(notes)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="vlog.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_run(p):
        p.add_argument("--run", help="run folder (default: the newest in runs/)")

    def add_make(p):
        p.add_argument("--face", required=True, type=Path, help="photo of the face (yours, or a synthetic one)")
        p.add_argument("--sample", action="store_true", help="use the built-in house plan, no Claude call")
        p.add_argument("--plan-file", type=Path, help="use your own plan JSON (same shape as examples/sample_plan.json)")
        p.add_argument("--reveal", choices=list(pb.REVEALS), default=pb.DEFAULT_REVEAL, help="the proof-it's-fake visual")
        p.add_argument("--brief", default=pb.DEFAULT_BRIEF)
        p.add_argument("--name", default="Joe", help="name the speaker uses")
        p.add_argument("--duration", type=int, default=30, help="seconds, 4-30")
        p.add_argument("--aspect", default="9:16", choices=["9:16", "16:9", "1:1", "4:3", "3:4", "21:9"])
        p.add_argument("--badge", default="AI-GENERATED", help="burned-in label; '' to disable")
        p.add_argument("--theme", help="id of a trend theme to write around (`python trendscout.py themes`)")

    def add_finish(p):
        p.add_argument("--captions", choices=["full", "punch", "none"], default="full",
                       help="full: every spoken phrase (sound-off viewing); punch: emphasis cards only")
        p.add_argument("--badge-from", choices=["reveal", "start"], default="reveal",
                       help="show the AI badge from the admission onward (default) or from the first frame")
        p.add_argument("--no-receipt", action="store_true", help="skip the input-photo split screen at the end")
        p.add_argument("--no-stt", action="store_true", help="do not listen for word timing; use the planned timeline")
        p.add_argument("--no-upscale", action="store_true", help="keep Muse's 720p instead of 1080 wide")
        p.add_argument("--no-fit", action="store_true",
                       help="lay the Cartesia track over the picture as it is, instead of moving it onto the video's lips")
        p.add_argument("--revoice", action="store_true",
                       help="first record again the lines the video speaks at a clearly different pace (off by default)")
        p.add_argument("--dry-voice", action="store_true",
                       help="final_joe.mp4 gets the voice alone, without the video's own sound under it")
        p.add_argument("--source", default="muse_raw.mp4",
                       help="picture to finish, inside the run folder (e.g. muse_edit.mp4 from `retouch`)")
        p.add_argument("--tag", default=None,
                       help="added to the output names, e.g. final_joe_edit.mp4 (default: from --source, none for muse_raw.mp4)")

    p = sub.add_parser("voices", help="list Cartesia voices your key can use")
    p.add_argument("--query", default=None, help="filter by name (default: the configured voice name)")

    add_make(sub.add_parser("plan", help="Claude writes the episode"))

    p = sub.add_parser("voice", help="render and time Joe's lines")
    add_run(p)
    p.add_argument("--no-claude", action="store_true", help="never call Claude to trim the script")

    p = sub.add_parser("direct", help="write the timecoded Muse prompt")
    add_run(p)
    p.add_argument("--no-claude", action="store_true", help="use the deterministic baseline prompt")

    for name, text in (("probe", "4-second test render"), ("video", "full render")):
        p = sub.add_parser(name, help=text)
        add_run(p)
        p.add_argument("--audio-url", help="public https URL of the voice track (the documented form for audio)")
        p.add_argument("--yes", action="store_true", help="skip the spend confirmation")
        p.add_argument("--max-usd", type=dollars, help="refuse, before submitting, a render that costs more than this")
        if name == "video":
            p.add_argument("--allow-native-voice", action="store_true", help="if the voice reference is rejected, render with Muse's own voice")

    p = sub.add_parser("retouch", help="repair teeth, add snow, cut dead air in a finished render (no new Muse call)")
    add_run(p)
    p.add_argument("--config", default="retouch.json", help="zone file inside the run folder")
    p.add_argument("--source", default="muse_raw.mp4", help="video to repair, inside the run folder")
    p.add_argument("--out", default="muse_edit.mp4", help="name of the repaired copy")

    p = sub.add_parser("finish", help="phone-ready final cuts")
    add_run(p)
    add_finish(p)
    p = sub.add_parser("critique", help="Claude reviews keyframes of the render")
    add_run(p)
    sub.add_parser("estimate", help="cost summary").add_argument("--duration", type=int, default=30)

    p = sub.add_parser("clip", help="start a no-script clip from a trend theme")
    p.add_argument("--theme", required=True, help="theme id (`python trendscout.py themes`)")
    p.add_argument("--duration", type=int, help="seconds, 4-30 (default: the theme's usual length)")
    p.add_argument("--aspect", default="9:16", choices=["9:16", "16:9", "1:1", "4:3", "3:4", "21:9"])
    p.add_argument("--face", type=Path, help="optional reference picture of the subject")

    p = sub.add_parser("run", help="plan, voice, direct, [probe], video, finish, [critique]")
    add_make(p)
    add_finish(p)
    p.add_argument("--probe", action="store_true", help="do the 4-second probe first")
    p.add_argument("--critique", action="store_true", help="have Claude review the result")
    p.add_argument("--no-claude", action="store_true", help="skip Claude for trimming, directing and review")
    p.add_argument("--audio-url", help="public https URL of the voice track")
    p.add_argument("--allow-native-voice", action="store_true")
    p.add_argument("--yes", action="store_true", help="skip spend confirmations")
    return ap


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args(argv)
    st = Settings.from_env()

    def finish(run):
        tag = args.tag
        if tag is None:       # an edited source names its own outputs; the original keeps the plain names
            tag = "" if args.source == "muse_raw.mp4" else Path(args.source).stem.removeprefix("muse_")
        return pl.step_finish(
            st, run, captions=args.captions, receipt=not args.no_receipt, badge_from=args.badge_from,
            stt=not args.no_stt, upscale=not args.no_upscale,
            fit=not args.no_fit, bed=not args.dry_voice, revoice=args.revoice, source=args.source, tag=tag,
        )

    def theme():
        try:
            return Store().theme(args.theme)
        except KeyError as err:
            raise ConfigError(err.args[0]) from None

    def plan():
        chosen = theme() if args.theme else None
        brief = args.brief
        if chosen and brief == pb.DEFAULT_BRIEF:
            brief = trend_brief.vlog_brief(chosen)
        return pl.step_plan(
            st, face=args.face, sample=args.sample, brief=brief, reveal=args.reveal, name=args.name,
            duration=args.duration, aspect=args.aspect, badge=args.badge, plan_file=args.plan_file, theme=chosen,
        )
    try:
        if args.cmd == "voices":
            query = args.query if args.query is not None else st.cartesia_voice_name
            voices = cartesia.list_voices(st, query=query or None)
            if not voices:
                print(f"No voices matched {query!r}.")
            for v in voices:
                mine = "  (yours)" if v.get("is_owner") else ""
                print(f"{v['id']}  {v.get('name', '?')}{mine}")
            print("\nPut the id in .env as CARTESIA_VOICE_ID.")
        elif args.cmd == "estimate":
            price = muse.price_per_second(st)
            print(f"Muse Video 2: ${price:.2f}/s -> {args.duration}s = ${args.duration * price:.2f}; "
                  f"4s probe = ${4 * price:.2f}. Claude and Cartesia calls are cents.")
        elif args.cmd == "plan":
            plan()
        elif args.cmd == "clip":
            chosen = theme()
            seconds = args.duration or trend_brief.seconds_for(chosen)
            pl.step_clip(st, theme=chosen, prompt=trend_brief.clip_prompt(chosen, seconds=seconds),
                         duration=seconds, aspect=args.aspect, face=args.face)
        elif args.cmd == "voice":
            pl.step_voice(st, pl.Run.open(args.run), use_claude=not args.no_claude)
        elif args.cmd == "direct":
            pl.step_direct(st, pl.Run.open(args.run), use_claude=not args.no_claude)
        elif args.cmd == "probe":
            run = pl.Run.open(args.run)
            pl.step_probe(st, run, audio_url=args.audio_url, yes=args.yes, max_usd=args.max_usd,
                          warning=out_of_date("probe", run))
        elif args.cmd == "video":
            run = pl.Run.open(args.run)
            pl.step_video(st, run, audio_url=args.audio_url, allow_native_voice=args.allow_native_voice,
                          yes=args.yes, max_usd=args.max_usd, warning=out_of_date("video", run))
        elif args.cmd == "retouch":
            pl.step_retouch(st, pl.Run.open(args.run), config=args.config, source=args.source, out=args.out)
        elif args.cmd == "finish":
            finish(pl.Run.open(args.run))
        elif args.cmd == "critique":
            pl.step_critique(st, pl.Run.open(args.run))
        elif args.cmd == "run":
            if waiting_render():
                raise SystemExit(waiting_render())
            unsettled = unsettled_elsewhere()
            run = plan()
            pl.step_voice(st, run, use_claude=not args.no_claude)
            pl.step_direct(st, run, use_claude=not args.no_claude)
            if args.probe:
                pl.step_probe(st, run, audio_url=args.audio_url, yes=args.yes, warning=unsettled)
            pl.step_video(st, run, audio_url=args.audio_url, allow_native_voice=args.allow_native_voice, yes=args.yes,
                          warning=unsettled)
            finish(run)
            if args.critique and not args.no_claude:
                pl.step_critique(st, run)
    except ApiError as err:
        print(f"\n{err}", file=sys.stderr)
        return 1
    except ConfigError:
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main())

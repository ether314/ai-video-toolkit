"""python shorts.py transcribe video.mp4 [--script script.txt] [--model base.en] [-o words.json] [--json]

The words said in a video or sound file, each with its start and end in seconds (shorts/speech/stt.py). English
only. With --script the words are the script's own, timed by what was heard.

On exit 0, --json prints, and -o writes, one object: source, model, status ("ok" or "warn"), duration, matched (the share
of the script's words matched to heard ones; null without --script), warnings, and words: word, start, end, and
probability (without a script) or heard (with one; false means it was not matched to a heard word and the time is guessed).

Exit 0: the words were written or printed, perhaps with warnings. 1: there are none to give: speech to text was
skipped (faster-whisper or its model is missing), nothing was heard, or the sound does not match the script.
2: a file could not be read or written. On 1 and 2 nothing is written to -o, and --json prints another object:
source, status ("skipped", "no_speech", "mismatch" or "error"), reason, and words: an empty list.
"""
from __future__ import annotations

import json
from pathlib import Path

from shorts import models
from shorts.speech import stt


def register(sub):
    p = sub.add_parser("transcribe", help="get the words said in a video, with their times")
    p.add_argument("file", type=Path, help="a video or sound file")
    p.add_argument("--script", type=Path, help="text file of what was meant to be said, to time its words")
    p.add_argument("--model", choices=stt.SIZES, default=stt.SIZES[0])
    p.add_argument("-o", "--out", type=Path, help="write the words here as JSON")
    p.add_argument("--json", action="store_true", help="print JSON")
    p.set_defaults(run=run)


def _stop(args, status: str, reason: str) -> int:
    code = 2 if status == "error" else 1
    if args.json:
        print(json.dumps({"source": str(args.file.resolve()), "status": status, "reason": reason, "words": []}))
    else:
        print(f"{status}: {reason}")
    return code


def _record(word: stt.Word) -> dict:
    record = {"word": word.text, "start": word.start, "end": word.end}
    if word.probability is None:
        record["heard"] = word.heard
    else:
        record["probability"] = word.probability
    return record


def _same(one: Path, other: Path) -> bool:
    return one.resolve() == other.resolve() or (one.exists() and other.exists() and one.samefile(other))


def run(args) -> int:
    if args.out and any(given and _same(args.out, given) for given in (args.file, args.script)):
        return _stop(args, "error", f"-o {args.out} is an input file; it is not written over")
    try:
        script = args.script.read_text(encoding="utf-8-sig") if args.script else None
        heard = stt.transcribe(args.file, model=args.model)
        words, warnings, matched = heard.words, list(heard.warnings), None
        if not words:
            return _stop(args, "no_speech", "; ".join(["no words were heard", *warnings]))
        if script is not None:
            lined = stt.align(heard, script)
            words, matched = lined.words, lined.matched
            warnings += lined.warnings
            if not words:
                return _stop(args, "mismatch",
                             "; ".join([f"{lined.mismatch}: this sound does not match the script", *warnings]))
        result = {"source": str(args.file.resolve()), "model": f"faster-whisper {heard.model}",
                  "status": "warn" if warnings else "ok", "duration": heard.duration, "matched": matched,
                  "warnings": warnings, "words": [_record(word) for word in words]}
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    except models.ModelUnavailable as error:
        return _stop(args, "skipped", str(error))
    except (OSError, ValueError, RuntimeError) as error:
        return _stop(args, "error", str(error))
    if args.json:
        print(json.dumps(result, indent=1))
        return 0
    for word in words:
        print(f"{word.start:8.2f} {word.end:8.2f}  {word.text}{'' if word.heard else '   (not matched: time guessed)'}")
    for warning in warnings:
        print(f"!! {warning}")
    share = "" if matched is None else f", {matched:.0%} of the script matched"
    print(f"{len(words)} words, read as English by faster-whisper {heard.model}{share}")
    if args.out:
        print(args.out)
    return 0

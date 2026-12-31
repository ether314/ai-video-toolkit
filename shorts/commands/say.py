"""python shorts.py say "First line." "Second line." [--file script.txt] [-o DIR]

Speaks each line into its own WAV file on this computer and records how long each one is, for narration.

--file reads the lines from a UTF-8 text file, one per line (empty lines are left out), instead of the command line.
--engine phonon (the default) is Phonon 31M, an English AI voice: turn on the platform's AI label when you post it.
--engine tone is NOT SPEECH: a beep per word, to try out timing without the model. --voice picks one of the voices
that come with the model; a wrong name lists them. --gap is the pause between lines (default 0.25 s).

Writes into DIR (default shorts-out/narration): line-001.wav, ..., a .meta.json beside each, and lines.json with the
text, start and duration of every line. shorts/speech/tts.py says what is and is not measured.

Exit 0: every line was written. 1: the engine is not available here (skipped) or a line gave no usable sound, and
nothing was written; or the files could not be written, and the message says whether the folder is now incomplete.
2: the request was wrong.
"""
from __future__ import annotations

from pathlib import Path

from shorts.speech import tts


def register(sub):
    p = sub.add_parser("say", help="speak lines of text into narration files (local text to speech)")
    p.add_argument("lines", nargs="*", help="the words, one argument per line")
    p.add_argument("--file", type=Path, help="a text file with one line of narration per line")
    p.add_argument("--engine", choices=sorted(tts.BACKENDS), default="phonon",
                   help="default: phonon. tone is beeps, not speech")
    p.add_argument("--voice", help="a voice of the model")
    p.add_argument("--gap", type=float, default=tts.GAP_S, help="seconds of pause between lines")
    p.add_argument("-o", "--out", type=Path, default=Path("shorts-out/narration"), help="folder to write into")
    p.set_defaults(run=run)


def _lines(args) -> list[str]:
    if bool(args.lines) == bool(args.file):
        raise ValueError("give the lines either on the command line or with --file")
    if args.lines:
        return args.lines
    try:
        text = args.file.expanduser().read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError(f"{args.file} is not UTF-8 text") from error
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        raise ValueError(f"{args.file} has no lines to say")
    return lines


def run(args) -> int:
    try:
        engine = tts.backend(args.engine, args.voice)
        spoken = tts.speak(_lines(args), args.out, engine, gap=args.gap)
    except tts.TTSUnavailable as error:
        print(f"skipped, nothing was written: {error}")
        return 1
    except tts.TTSFailed as error:
        print(f"failed, nothing was written: {error}")
        return 1
    except tts.TTSWriteFailed as error:
        print(f"failed: {error}")
        return 1
    except OSError as error:
        print(f"error: {error}")
        return 2
    for number, line in enumerate(spoken.lines, 1):
        print(f"  {number:3}  at {line.start:7.2f} s  {line.duration:6.2f} s  {line.path.name}  {line.text}")
    for warning in spoken.warnings:
        print(f"warning: {warning}")
    print(f"{len(spoken.lines)} lines, {spoken.duration:.2f} s -> {spoken.manifest}")
    if not engine.speech:
        print("this is the tone stand-in: beeps, not speech. Do not post it.")
    elif engine.ai_generated:
        print("an AI voice: turn on the platform's AI label when you post it.")
    return 0

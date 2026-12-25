---
name: remix-decompose
description: Take a video apart so it can be remixed - speech and background stems, a word-timed transcript, shots, keyframes and contact sheets - and record who owns it. Use when the user gives a video to analyze, remix, restyle or dub, or asks what projects exist.
---

# Taking a video apart

Everything runs in the Remix container. From the repository root, every command is
`docker compose -f remix/compose.yaml run --rm remix <command>`, written below as `remix <command>`.
Build the image once with `docker compose -f remix/compose.yaml build`. With an NVIDIA GPU, add
`-f remix/compose.gpu.yaml` after the first `-f` on both the build and the run.

## Steps

1. Put the video in `remix/inbox/`.
2. `remix decompose inbox/<file>`. Model weights download on the first run. It prints the project's slug.
3. `remix rights <slug> own|client|template` (add `--note "who confirmed it"`). Ask the user whose video it is; do not guess.
   A `template` project is someone else's video: its footage, music and voices may not be reused, and the remix
   commands that would reuse them refuse it.
4. Read `overview.md`, then the contact sheets in `shots/sheets/`.

Everything made from a video lands in `remix/projects/<slug>/`: `audio/speech.wav` and `background.wav`, the
transcript, `shots/`, `overview.md`.

## Options

| Option | Effect |
|---|---|
| `--only audio,stems,transcript,shots,overview` | Run just these steps (their prerequisites run too) |
| `--force` | Run finished steps again |
| `--language en` | Skip language detection |
| `--whisper-model <name>` | Another faster-whisper model |
| `--detector adaptive\|content`, `--threshold N` | Shot detection; a lower threshold finds more cuts |
| `--max-keyframes N` | Most keyframes per shot (default 8) |
| `--keep-stems` | Also save the four raw Demucs stems |

`remix list` shows the projects and how far each got. `remix info <slug>` prints a project's manifest. A unique
prefix of a slug works wherever a slug does.

Next: the `blueprint` skill, then `remix-cost` before anything paid.

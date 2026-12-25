---
name: remix-restyle
description: Redraw every shot of a video in a new visual style with Gemini Omni, keeping the dialogue in sync - look.json, the dialogue gate, a cheap pilot, the full run and the mouth check. Use when asked to restyle, re-skin, animate or change the look or characters of a video.
---

# New picture

`remix <command>` below means `docker compose -f remix/compose.yaml run --rm remix <command>`, from the repository root.
This is the most expensive route. Read `remix-cost` first.

## Before

- A finished blueprint: who is on screen in each shot comes from `characters[].shots` (and `no_one_on_screen`).
- A remix with finished audio (`output.mp4` from `audio-remix`), and its `lines.json`.
- Shots between 3 and 15 seconds. Longer ones are not split yet.

## look.json

In `projects/<slug>/remixes/<name>/look.json`, next to a `lines.json` with the same lines as the audio's:

```json
{
  "style": "Hand-painted gouache animation, soft paper grain.",
  "characters": {"mara": "A tall baker in a mustard apron, short grey hair."},
  "keep": "Keep the framing, camera movement, timing and actions exactly as they are.",
  "names": {"mara": "the baker"},
  "audio_from": "new-voices",
  "shots": {"26": {"description": "replaces the blueprint's", "note": "added after it", "characters": ["mara"]}},
  "rename": {"old words": "new words"},
  "end_credit": {"text": "Made by me", "seconds": 1.2}
}
```

`style`, `characters` and `keep` are required. Character keys are the blueprint's character ids.

## Steps

1. `remix dialogue <slug> --name <name>` writes `dialogue.md`: who speaks, when, over which shot. Paid runs refuse
   to start while this gate is closed; fix what it lists.
2. Pilot a few shots and look at them: `remix restyle <slug> --name <name> --only 2,3,4`. Or compare a style alone:
   `remix restyle-pilot <slug> --name <name> --shots 2,3 --style "..."`.
3. Full run: `remix restyle <slug> --name <name> --resolution 360p`. Piloted shots are reused, never paid twice, and
   a stopped run resumes.
4. Read every sheet in `check/`, then `remix verify <slug> --name <name> --frames-ok` (see `remix-verify`).

| Option | Effect |
|---|---|
| `--dry-run` | Everything except the paid calls, on the source shots. Run this first on a new setup |
| `--resolution 360p\|720p\|1080p` | Price rises with it |
| `--workers N` | Shots at once (default 3). The Google token lasts an hour |
| `--audio-from <remix>` | Overrides `audio_from` |
| `--no-mouth-check`, `--defer-check` | Skip checks now; the video is then unverified |

`remix mouths <slug> --name <name> [--only 5,20]` checks that the right character's mouth moves, and only theirs
(paid, cents).

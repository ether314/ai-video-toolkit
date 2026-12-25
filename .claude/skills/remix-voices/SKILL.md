---
name: remix-voices
description: Dub a video or rewrite its script - turn the transcript into timed lines, give each speaker a voice (Google stock voices, or any ElevenLabs voice including your own cloned one), add vocal cues, and fit every line to its original utterance. Use when asked for new voices, a new script, a dub or expressive narration.
---

# New voices

`remix <command>` below means `docker compose -f remix/compose.yaml run --rm remix <command>`, from the repository root.
Speakers come from the blueprint (without one, every line is `narrator`), so finish the `blueprint` skill first.

## Steps

1. `remix lines <slug> --name <remix>` writes `projects/<slug>/remixes/<remix>/lines.json`, timed on the measured
   speech. `--force` rebuilds it from the transcript and loses edits.
2. Edit `lines.json`: the text, the `voices` map, `directions` per speaker, and `say` texts.
3. `remix lines <slug> --name <remix> --anchor` puts each slot back on its original utterance after edits to times.
4. `remix voices <slug> --name <remix> --pilot 4`, listen to `voice_pilot.wav`, then run it without `--pilot`.
5. Mix with `remix audio-remix <slug> --name <remix> --music <file> --new-voices` (see `remix-music`).

## lines.json

```json
{
  "voices": {"narrator": "Charon"},
  "directions": {"narrator": "calm, close to the mic"},
  "lines": [
    {"id": 1, "start": 0.42, "end": 2.10, "speaker": "narrator",
     "text": "Nobody told me about this.", "say": "<sigh> Nobody told me, uh, about this."}
  ]
}
```

`text` is what the captions show and the check listens for. `say` is what gets spoken: the same words in the same
order, plus vocal cues and small hesitation words (`uh`, `um`, `well`, `so`, `like`...), nothing else.

## Vocal cues

Voices should sound alive: a full Gemini run is refused unless at least a quarter of the lines carry a cue
(`--plain` overrides this for a deliberately flat read). Allowed, in angle brackets: `breath`, `heavy breath`,
`exhales`, `sigh`, `chuckle`, `laugh`, `giggle`, `gasp`, `groan`, `cough`, `yawn`, `sob`, `whispers`, `shout`,
`cheer`, `scream`, `short pause`, `long pause`; the full list is `VOCAL_TAGS` in `remix/src/remix/voices.py`.
Any other tag is refused, because the model would read it aloud.

## Which voices

| Provider | Voices | Cost |
|---|---|---|
| `--provider gemini` (default) | Google's stock voices (`Charon`, `Kore`, `Puck`, `Aoede`...). Google offers no others | Dollars, see `remix-cost` |
| `--provider elevenlabs` | Any voice in the user's ElevenLabs account, by name or id, **including their own cloned voices** | ElevenLabs credits |

For a real voice, put its name or voice id in `voices` in `lines.json`, set `"audio": "elevenlabs"` beside it
(otherwise the name is refused as an unknown Google voice) and run with `--provider elevenlabs`.
`remix make eleven --voice "<name>"` checks the connection and finds the voice without spending anything. With
`ELEVENLABS_API_KEY` set the lines are spoken through the API; without it, `eleven/order.md` lists what to make by
hand and where to save each take.

Use a real person's voice only when the user says it is theirs or that they have that person's consent.

## Fixing single lines

`remix voices <slug> --name <remix> --redo 23,44` speaks just those again. A line that cannot fit its slot needs
shorter words or more room, not a second identical run.

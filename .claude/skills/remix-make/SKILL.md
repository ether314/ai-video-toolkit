---
name: remix-make
description: Make a whole video from a written brief, with no source footage - plan, Veo shots, voice-over, music, on-screen text drawn in code, render and check. Use when asked to create an ad, promo, explainer or short from a prompt.
---

# Make from a prompt

`remix <command>` below means `docker compose -f remix/compose.yaml run --rm remix <command>`, from the repository root.

## Steps

1. `remix make new "<title>" --prompt "..." --seconds 30 --aspect 9:16,16:9 [--brand X --cta "..." --audience "..." --style "..."]`
   makes `projects/make-<title>/`. Put pictures and logos in its `assets/`.
2. `remix make plan <slug> --draft` has Gemini draft the plan (cents), or write `plan.json` yourself and load it with
   `--file`. Fix every problem it lists.
3. `remix make shots <slug> --tier pilot` (Veo Lite 720p). Watch the clips before spending more.
   `final` is Fast 1080p, `hero` is full 1080p. `--only v1,v2`, `--redo` (paid again).
4. `remix make voice <slug> --pilot 2`, then without `--pilot`. `remix make music <slug>` (`--long` for over 30 s).
5. `remix make render <slug> [--aspect 9:16] [--preview]` (free; `--preview` allows pilot clips).
6. `remix make check <slug> --aspect 9:16`, read the contact sheet, then add `--frames-ok`.

## plan.json

```json
{
  "title": "...", "style": "...", "music_prompt": "...",
  "voice": {"name": "Kore", "elevenlabs": "<voice name or id>"},
  "shots": {"v1": {"seconds": 6, "prompt": "one continuous photoreal moment, no visible text"}},
  "scenes": [
    {"id": "s1", "kind": "veo", "clip": "v1", "seconds": 5, "vo": "A spoken line.",
     "overlays": [{"type": "headline", "text": "Big Words"}]}
  ]
}
```

- `kind` is `veo`, `image` (`image.file` in the project) or `title`.
- A shot is 4, 6 or 8 seconds, at least as long as the scene using it.
- At most 2.7 spoken words a second.
- Overlay types: `subtitle`, `headline`, `bubble`, `tabs`, `chips`, `timeline`, `logo`, `endcard`.
- A line spoken on camera needs a shot with `"audio": true`.

## Real voices

`--provider elevenlabs` on `make voice` and `make music` uses the user's ElevenLabs account, including their own
cloned voices (see `remix-voices` for consent). `remix make order <slug>` writes what to make by hand;
`remix make eleven --voice "<name>"` checks the connection for free.

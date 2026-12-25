---
name: remix-captions
description: Write captions for a remix from its script - SRT and styled ASS with one color per speaker - and optionally burn them into the video. Use when asked to caption or subtitle a remix.
---

# Captions

`remix <command>` below means `docker compose -f remix/compose.yaml run --rm remix <command>`, from the repository root.

Captions come from `lines.json` (see `remix-voices`), the same script the voices and picture use, so fix wording
there and run again. Do not edit the `.srt` by hand.

```
remix captions <slug> --name <remix>           # .srt and .ass
remix captions <slug> --name <remix> --burn    # also burned into a copy of the remix's video, then checked
```

`--burn` needs a finished video for that remix (from `audio-remix` or `restyle`). A restyle burns its own captions,
so it needs no `--burn`.

---
name: remix-cost
description: Price a remix before paying for it, read the spend ledger and remaining provider credit, and run paid Google or ElevenLabs steps within the cap. Use before any paid Remix command, or when asked what something costs or what has been spent.
---

# Cost

`remix <command>` below means `docker compose -f remix/compose.yaml run --rm remix <command>`, from the repository root.

| Command | What it does |
|---|---|
| `remix cost estimate <slug>` | Prices every remix route for one video; saves `cost_estimate.md` |
| `remix cost prices [--on YYYY-MM-DD]` | The price table that applies on a date |
| `remix cost report [--by provider]` | What the ledger says was spent, and what is left of any recorded credit |
| `remix cost credit --usd N --ends YYYY-MM-DD [--name X]` | Record a provider credit balance for the report |

## The rule for paid steps

1. Show the user the estimate first.
2. Anything over the cap (`REMIX_CAP_USD`, 5 dollars by default) stops and asks. Add `--yes` only after the user has
   approved that estimate. An approval covers that run, not the next one.
3. Pilot first where the command has a pilot (`--pilot`, `--only`, the `pilot` tier), and read the result before the full run.

Prices and model names live in `remix/src/remix/prices.yaml` with the date each was read. They drift: if a price
looks old, say so.

## Credentials

Google steps need a one-hour token from the host. Nothing is stored:

```bash
GOOGLE_ACCESS_TOKEN="$(gcloud auth print-access-token)" GOOGLE_CLOUD_PROJECT=<project> \
  docker compose -f remix/compose.yaml run --rm remix <command>
```

ElevenLabs uses `ELEVENLABS_API_KEY` from the user's environment or `remix/.env` (ignored by git). Never ask for a
key or a token in chat, never print one and never write one into a tracked file.

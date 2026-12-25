---
name: remix-music
description: Put new music under an existing video - generate a track with Google Lyria or use your own file, mixed at the level the old background had, keeping the original voices, new voices or none. Use when asked to change, replace or add the soundtrack of a decomposed video.
---

# New music

`remix <command>` below means `docker compose -f remix/compose.yaml run --rm remix <command>`, from the repository root.
The project must be decomposed (`remix-decompose`) and must not be a `template` project.

1. Generate a track (paid, see `remix-cost` for the token and the cap):

   ```
   remix music <slug> --name <remix> --prompt "warm lo-fi, 90 bpm, instrumental"
   ```

   Say `instrumental` to keep vocals out. It writes `projects/<slug>/remixes/<remix>/music.*`.
   To use your own file instead, copy it under `remix/inbox/` or `remix/projects/`; the container sees nothing else.

2. Mix it (free):

   ```
   remix audio-remix <slug> --name <remix> --music projects/<slug>/remixes/<remix>/music.mp3
   ```

| Option | Effect |
|---|---|
| `--music-gain <dB>` | Trim on top of matching the old background level |
| `--no-speech` | Leave the original voices out |
| `--new-voices` | Use this remix's `voice.wav` (see `remix-voices`) |
| `--defer-check` | Skip the check now; the video stays unverified until `remix verify` passes |

The check runs after the mix. Exit code 3 means the video was made and did not pass: see `remix-verify`.

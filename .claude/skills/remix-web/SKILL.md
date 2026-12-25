---
name: remix-web
description: Start the Remix web app, which walks one video through take-apart, blueprint, music, voices and restyle as approval gates with a price on every paid button. Use when the user wants to do a remix in the browser.
---

# The web app

From the repository root:

```bash
docker compose -f remix/compose.yaml up web
```

Then open http://localhost:8765. On Windows, `remix\start-web.cmd` also fetches a one-hour Google token and opens
the browser; run it again when paid steps say access has run out. Elsewhere, pass `GOOGLE_ACCESS_TOKEN` and
`GOOGLE_CLOUD_PROJECT` in the environment when starting it (see `remix-cost`).

- The port is published to this computer only, because the page can start paid steps. Keep it that way.
- A paid run over the cap needs its own approval in the page. Leave that click to the user.
- A remix can be approved only after it passes the check (`remix-verify`).

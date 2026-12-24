# The short-form pipeline

Raw clips, photos and songs go in; checked, repaired 9:16 videos with a post kit come out. Everything runs on your
own computer. No step needs a paid service or sends your media anywhere.

```
sources/  ->  library  ->  formats/  ->  Timeline  ->  renderer  ->  checks/  <->  fixes/  ->  post kit  ->  Drive
                                                                       ^
                                     trends, your analytics, reference videos tune the thresholds
```

Run `python shorts.py --help` and `python shorts.py list`.

## Adding a plugin

One plugin family, one new module, one new test file. Plugins are found automatically; there is no list to edit.

| Kind | Module | Decorator | Test |
|---|---|---|---|
| Quality check | `shorts/checks/<family>.py` | `@check` | `tests/test_shorts_check_<family>.py` |
| Fix | `shorts/fixes/<family>.py` | `@fix` | `tests/test_shorts_fix_<family>.py` |
| Format | `shorts/formats/<name>.py` | `@video_format` | `tests/test_shorts_format_<name>.py` |
| Source | `shorts/sources/<name>.py` | `@source` | `tests/test_shorts_source_<name>.py` |
| Command | `shorts/commands/<name>.py` | `register(sub)` | `tests/test_shorts_command_<name>.py` |

The contract of each is the docstring of its package's `__init__.py`.

Larger parts (renderer, library, delivery, speech, trends) are modules or packages of their own under `shorts/`.

## Rules

1. **Local and free.** No paid API, no upload of media. A source may call an official free API with the user's own key.
2. **Terms of service.** No scraping or automated browsing of a site that forbids it (TikTok and YouTube both do).
3. **Optional weight.** `numpy`, `opencv` and `ffmpeg` may be assumed. A model or another heavy package is imported
   inside the function that needs it, listed in `requirements-shorts.txt`, and the check or feature says `skipped`
   with the reason when it is missing. Never a silent pass.
4. **Models** are downloaded once from their official home, verified against a pinned SHA-256, and kept in
   `~/.cache/shorts-models`. Only licenses that allow commercial use.
5. **Tests are offline.** They generate their own media (`tests/shorts_media.py`, ffmpeg `lavfi`) and never download a
   model: test the logic around a model with a stand-in. No real person's face or voice.
6. **Honest thresholds.** A check says what it measured and what it expected. A number that is a guess is named as one
   in the module docstring, and is overridable in `shorts/data/platforms.json`.
7. **A fix never breaks something else.** `shorts.fixes.improve` keeps a fix only when the report gets better.
8. **Nothing that deceives.** AI-made footage keeps its disclosure flag through the pipeline. No impersonation of a
   real person, no invented testimonials, news or screenshots of real services.

## Shared files

Changes to these are their own, small item, because every plugin depends on them: `registry.py`, `media.py`,
`timeline.py`, `report.py`, `assets.py`, the `__init__.py` of each plugin package, `README.md`,
`requirements*.txt` and `shorts/data/platforms.json`.

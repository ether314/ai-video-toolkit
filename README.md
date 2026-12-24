# AI Video Toolkit

Tools for making short vertical videos with Meta's Muse Video 2, and for checking them before you post.

| Part | What it does | Language |
|---|---|---|
| `fightflow/` | Checks an action scene's plan before you pay for a render, then measures whether the cuts in the finished clip flow | Node |
| `vlogkit/` + `vlog.py` | Turns one photo and a cloned voice into a 30-second vlog: script, voice, render, captions, repair | Python |
| `studio.py` + `webui/` | A web page on your computer showing each video's flow, the trend themes and the test cases | Python |
| `trends/` + `trendscout.py` | Keeps a history of TikTok trend numbers and a list of themes worth making | Python |
| `videotests/` + `vtest.py` | Test cases for finished AI videos, corrected by you over time | Python |
| `fitvideo.py` | Splits big videos so they fit on GitHub, automatically on every commit, and joins them back | Python |
| `tests/` | Tests all of the above except `fightflow/` against a local mock server, at no cost | Python |

## Setup

You need Python, Node and ffmpeg (with `ffprobe`) on your PATH.

```
pip install -r requirements.txt
pip install numpy opencv-python
```

The second line is only for the `retouch` step and its tests. Without it, most of those tests are skipped.

## Run the tests

```
python -m unittest discover -s tests -v
node fightflow/test/run.cjs
```

The tests need no API keys and spend nothing. `tests/mock_server.py` stands in for OpenRouter and Cartesia, the
keys in it are fake, and the test videos are generated with ffmpeg.

What the Python tests cover:

- **Spending:** nothing is bought without a yes, and a paid job is collected again after a dropped connection, not
  bought twice.
- **Keys:** they are only sent to an allowed list of addresses and are never written to disk.
- **Voice and captions:** word timing, moving the voice onto the lips, and captions that follow what was said.
- **Retouching:** tooth repair, cuts and the snow layer, on synthetic frames and a small generated video.

- **Fitting on GitHub:** splitting, joining and automatic commits, in throwaway git repositories.
- **Studio:** who may use the page, the price gate, and a whole vlog and trend clip through it. One test drives the
  page in a browser; it is skipped without Node and Playwright.
- **Video checks:** every free check against a clip with that defect planted in it.
- **Trends:** pasted and imported rows, feeds and `robots.txt`, history and ranking.

The Node tests cover the fight plan rules and the cut checker. They include measurements from a real render that was
rejected for choppy cuts, which must keep failing.

## The studio

```
python studio.py --demo
python studio.py
```

| Command | What it does |
|---|---|
| `python studio.py --demo` | try every step with no keys and no spend |
| `python studio.py` | your own runs, at http://127.0.0.1:8787 |

- **Flow:** each video as a row of stages (trend, script, voice, prompt, probe, render, retouch, finish, tests), with
  its files, an editor for the script, prompt and retouch zones, and the log of the step that is running. A stage made
  from something that has since changed is marked out of date. When you save the script on the page, changing only a
  caption card leaves the voice, prompt and render as they are.
- **Trends:** the themes, what is rising in your own numbers, headlines, and a preview for a TikTok link you paste.
- **Tests:** every video's report, with buttons that jump to the second in question.
- **Library:** every video you made, to search and use again (below).

Free steps start at once. A paid step shows its price and waits for a second click, and says so first if it would buy
something made from an older script or voice. Changes you typed but have not saved are kept while you move around, and
a step that would use the old file waits until you save or discard them. Before a render is bought again, the old one
is copied to the run's `previous/` folder, and so is a script or prompt before a step rewrites it. A video is written
under a temporary name and takes its place only when it is complete, and one that the asset library does not hold is
copied to the run's `replaced/` folder before a step writes over it. The page listens on your computer only.

| Step | Cost |
|---|---|
| Sample or pasted script, built-in prompt, retouch, finish without word timing, tests | free |
| Claude script, prompt, keyframe review; Cartesia voice and word timing | cents |
| 4-second probe | about $0.32 |
| Render | about $0.08 a second |
| Claude looks at a finished video | about $0.06 |

## Trend themes

```
python trendscout.py collect
python trendscout.py paste rows.txt
python trendscout.py themes
python vlog.py clip --theme <id>
python vlog.py plan --theme <id> --face your_photo.png
```

| Command | What it does |
|---|---|
| `python trendscout.py collect` | headlines and hashtags from public feeds |
| `python trendscout.py paste rows.txt` | rows you copied from TikTok's trend pages |
| `python trendscout.py themes` | what to make, best first |
| `python vlog.py clip --theme <id>` | a one-prompt clip from a theme, then `python vlog.py video` |

Nothing here scrapes tiktok.com: TikTok does not allow automated collection without approval, and its official
trend data needs an approved business or research account. The numbers are the ones you paste or import. Feeds are
read only where the site's `robots.txt` allows it. Paste on two different days to see what is rising.

The 16 built-in themes were gathered on December 23, 2026, each with its sources. Trends go stale quickly: a theme's
score halves every three weeks, and you add new ones with `trendscout.py add` or on the Trends tab.

## Test cases for videos

```
python vtest.py check clip.mp4
python vtest.py check clip.mp4 --looks
python vtest.py sweep
python vtest.py review clip.mp4 frozen pass "why"
python vtest.py run
python vtest.py score
python vtest.py prove
python vtest.py samples
```

| Command | What it does |
|---|---|
| `python vtest.py check clip.mp4` | free checks |
| `python vtest.py check clip.mp4 --looks` | plus Claude on 12 frames (paid, asks first) |
| `python vtest.py sweep` | test new videos in runs/ and inbox/, keep each as a case |
| `python vtest.py review clip.mp4 frozen pass "why"` | say what a check should have answered |
| `python vtest.py run` | re-run every case |
| `python vtest.py score` | how often the checks agreed with you |
| `python vtest.py prove` | each check against a planted defect |
| `python vtest.py samples` | download 25 AI videos that have test cases (about 70 MB) |

| Kind | Checks |
|---|---|
| Technical | length asked for, decoding, frozen, blank, flicker, unplanned cuts, sharpness, color drift, silence, clipping, fight-cut flow |
| Speech and captions | script heard, pace, cut-off last word, lip sync offset, caption placement |
| Holds viewers | motion and sound in the first second, loop |
| Looks fake (paid, or your own eyes) | limbs, hands, teeth, faces, same subject throughout, garbled text, morphing, things appearing or vanishing, parts turning soft, physics |
| Format for TikTok | shape and size, black bars, loudness, length |

Each video gets separate answers. **Broken** comes from the technical, speech and looks checks, plus anything you
marked yourself. A clip that nothing has looked at says **passes free checks**, because those cannot see an extra arm
or garbled text. **Wrong format** means it is not broken but needs reshaping or a sound change before posting.
**May lose viewers** is advice. A silent clip that this toolkit did not make counts as wrong format; one of its own
renders with no sound counts as broken. `vtest.py check` exits with 1 for broken, 3 for wrong format only, and 0
otherwise.

A check that did not run says "not checked", never "pass". You can mark what you saw on any "looks fake" line
without paying for a review; when Claude later looks, it is held to your answer.

`testcases/` starts with 25 openly licensed AI videos: known flaws (four arms, extra fingers, garbled text, a bottle
that turns into another, black bars, a clip that stalls) and four clean controls. Fetch them with
`python vtest.py samples`, then `python vtest.py run`. The free checks cannot see the anatomy and text flaws; those
cases test the visual review.

The thresholds are starting points, proven on generated clips and spot-checked on those samples, not on your own
renders, so expect to correct them: each correction goes into a case, and `vtest.py run` shows when a change to a
check breaks one. Commit `testcases/` to keep your cases. The videos themselves (`runs/`, `inbox/`) and your trend
history (`data/`) are ignored by git.

Known misses and false alarms: a slight camera sway, soft focus over the whole clip and flicker in part of the
picture can pass, and a very washed-out grade can be called blank.

## Asset library

Every render, probe, repaired copy, finished cut, voice and face photo is copied into `library/` with a small SQLite
database, together with its prompt, script, trend theme and test results. A later render cannot write over it, and
nothing is deleted. New ones are added by themselves; for videos you made before this, run `index` once.

```
python assets.py index
python assets.py add old_videos/
python assets.py list snow
python assets.py reuse <id>
python assets.py reuse <id> --footage
python assets.py tag <id> "hook best"
python assets.py export <id> somewhere/
```

| Command | What it does |
|---|---|
| `python assets.py index` | keep what is already in runs/ and inbox/ |
| `python assets.py add old_videos/` | keep videos from anywhere else |
| `python assets.py list snow` | search titles, prompts, scripts, themes, tags, notes |
| `python assets.py reuse <id>` | new run: same script, prompt, face and voice |
| `python assets.py reuse <id> --footage` | new run that starts from the video itself, nothing to render |

A video whose script (for a clip, its prompt) was never recorded, such as an imported one, can be exported but not
made again. If the script was changed after the voice was recorded, `reuse` without `--footage` brings the new script
with no voice or prompt: run `voice` and `direct` before `video`.

The same is on the studio's Library tab. `library/` is ignored by git, like `runs/`, because it holds your face and
voice: back it up yourself, or point `ASSETS_DIR` at a synced folder.

## Repairing a render

`retouch` fixes a finished render without paying for a new one. It needs `pip install numpy opencv-python`. It reads
`retouch.json` from the run folder, writes `muse_edit.mp4` and leaves `muse_raw.mp4` as it was. On the studio's Flow
tab, the Retouch stage edits the same file.

```
python vlog.py retouch
python vlog.py finish --source muse_edit.mp4
```

| Command | What it does |
|---|---|
| `python vlog.py retouch` | muse_raw.mp4 -> muse_edit.mp4 |
| `python vlog.py finish --source muse_edit.mp4` | the phone cuts, from the repaired copy |

Frame numbers count from 0 in the original; a render has 24 frames a second.

```json
{
  "cut": {"from": 240, "to": 264, "fade": 0.12},
  "snow": {"start": 2.0, "end": 9.0, "fade_in": 1.2, "fade_out": 0.8, "count": 230},
  "zones": []
}
```

- `cut` removes frames `from` up to, not including, `to`, from picture and sound. The picture is a hard cut; the sound crossfades over `fade` seconds.
- `snow` adds falling flakes between `start` and `end` (seconds). Most fall behind the speaker, over the blue parts.
- `zones` repairs a ragged or missing tooth. Each entry needs `ref` (a frame where the face is clear), `k0` and `k1`
  (first and last frame to repair), and six pixel rectangles `[left, top, right, bottom]` measured on frame `ref`:
  `box` (the head, used to follow it), `win` (the mouth window), `wide` (the teeth), `notch` (where gaps are bridged),
  `odd` (the bad tooth) and `smooth` (where its outline is smoothed). Other settings and their defaults are listed in
  `vlogkit/retouch.py`.

Leave out what you do not need.

## Check a fight scene

```
node fightflow/bin/fightflow.cjs lint fightflow/examples/zeus-poseidon-v3.plan.json
node fightflow/bin/fightflow.cjs build fightflow/examples/zeus-poseidon-v3.plan.json
node fightflow/bin/fightflow.cjs check clip.mp4 --sheet cuts.png
```

`lint` checks the plan, `build` prints the prompt, and `check` measures a finished clip. The checker is tuned for
fights, so a quiet scene can fail just for holding still. See [fightflow/SKILL.md](fightflow/SKILL.md).

## Fit big videos on GitHub

GitHub warns about files over 50 MiB and [blocks files over 100 MiB](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github).
Run this once in each copy of a repository, and videos over 50 MiB are split for you on every commit:

```
python fitvideo.py install --repo path/to/your/repo
```

Then use git as usual. `clip.mp4` stays on your disk, and `clip.mp4.parts/` is committed in its place. Git keeps
listing `clip.mp4` as untracked, which is expected.

To rebuild a video after downloading the repository, or to split one by hand:

```
python fitvideo.py join clip.mp4.parts
python fitvideo.py split clip.mp4 --max-mib 25
```

25 MiB is the limit for files added through GitHub's website.

- **No quality is lost.** Nothing is re-encoded, each part plays by itself, and every split is test-joined and compared
  with the original before it is used.
- **Fallback:** if a video cannot be cut that way, it is stored as raw pieces. Those do not play until you join them,
  and joining gives back the identical file.
- **What it does not do:** shrink the total size, or fix a big file that is already in the repository's history. GitHub
  recommends keeping a repository under 1 GB, and a single push cannot be over 2 GB.

## Make a vlog

Copy `.env.example` to `.env` and add your OpenRouter and Cartesia keys. `.env` is ignored by git.

```
python vlog.py voices
python vlog.py run --face your_photo.png --sample --no-claude
```

This makes a paid render, and it asks before spending. Run `python vlog.py --help` for the individual steps. `probe`
and `video` also take `--max-usd`: a render that costs more than that is refused before anything is submitted, even
with `--yes`. If the live price cannot be read, the published rate of $0.08 a second is what is compared.

A render that was accepted and never downloaded is not lost: `python vlog.py video` collects it for free, and `run`
will not start a new episode until it is collected. If a submit gets no answer at all, it may still have been billed,
and the next price question says so: check your OpenRouter activity before agreeing.

## Using faces and voices

Use your own face and voice, or synthetic ones. Turn on the platform's AI label when you post.

## Where this came from

`vlogkit/`, `vlog.py`, `examples/` and `tests/` are copied from [ether314/muse](https://github.com/ether314/muse), which has
the full documentation for the vlog pipeline.

## License

MIT. See [LICENSE](LICENSE).

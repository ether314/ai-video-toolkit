# AI Video Toolkit

Tools for making short vertical videos with Meta's Muse Video 2, and for checking them before you post.

The toolkit is growing into a general short-form pipeline, `shorts.py`: AI clips and stock photos in; checked,
repaired 9:16 videos out. See [docs/PIPELINE.md](docs/PIPELINE.md) and [docs/ROADMAP.md](docs/ROADMAP.md).

```
python shorts.py list                              # the checks, fixes, formats and sources there are
python shorts.py check clip.mp4 --platform tiktok
python shorts.py fix clip.mp4 -o better.mp4
```

| Part | What it does | Language |
|---|---|---|
| `shorts/` + `shorts.py` | The short-form pipeline: quality checks, automatic fixes, formats, sources | Python |
| `fightflow/` | Checks an action scene's plan before you pay for a render, then measures whether the cuts in the finished clip flow | Node |
| `vlogkit/` + `vlog.py` | Turns one photo and a cloned voice into a 30-second vlog: script, voice, render, captions, repair | Python |
| `editkit/` + `edit.py` | Cuts beat-synced TikTok edits from a song and a folder of clips | Python |
| [`remix/`](remix/README.md) | Takes a video apart and remixes it (new music, voices, captions, a restyled picture), or makes one from a prompt. Runs in Docker | Python |
| `fitvideo.py` | Splits big videos so they fit on GitHub, automatically on every commit, and joins them back | Python |
| `tests/` | Runs the vlog pipeline against a local mock server, and tests `edit.py` and `fitvideo.py`, at no cost | Python |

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

CI installs the toolkit's Python packages at the exact versions in [constraints-ci.txt](constraints-ci.txt), so a new
release of one of them cannot turn it red on its own. The remix tests' packages are not pinned. The requirements files
keep their minimum versions, and your own installs are not pinned. To move CI to newer versions, or after you add a
package, use a new virtual environment on Linux with Python 3.11:

```
python -m venv /tmp/ci-env && . /tmp/ci-env/bin/activate
pip install -r requirements.txt -r requirements-edit.txt
python -m unittest discover -s tests -v
pip freeze
```

Replace the pins below the comment in `constraints-ci.txt` with what `pip freeze` prints.

What the Python tests cover:

- **Spending:** nothing is bought without a yes, and a paid job is collected again after a dropped connection, not
  bought twice.
- **Keys:** they are only sent to an allowed list of addresses and are never written to disk.
- **Voice and captions:** word timing, moving the voice onto the lips, and captions that follow what was said.
- **Retouching:** tooth repair, cuts and the snow layer, on synthetic frames and a small generated video.

- **Fitting on GitHub:** splitting, joining and automatic commits, in throwaway git repositories.

The Node tests cover the fight plan rules and the cut checker. They include measurements from a real render that was
rejected for choppy cuts, which must keep failing.

## Remix a video

```bash
docker compose -f remix/compose.yaml build
docker compose -f remix/compose.yaml run --rm remix decompose inbox/<file>   # after putting it in remix/inbox/
```

See [remix/README.md](remix/README.md). Each feature has a skill in [`.claude/skills/`](.claude/skills) that an agent follows: `remix-decompose`, `blueprint`, `remix-cost`, `remix-music`, `remix-voices`, `remix-captions`, `remix-restyle`, `remix-make`, `remix-verify` and `remix-web`.

## Check a fight scene

```
node fightflow/bin/fightflow.cjs lint fightflow/examples/zeus-poseidon-v3.plan.json
node fightflow/bin/fightflow.cjs build fightflow/examples/zeus-poseidon-v3.plan.json
node fightflow/bin/fightflow.cjs check clip.mp4 --sheet cuts.png
```

`lint` checks the plan, `build` prints the prompt, and `check` measures a finished clip. The checker is tuned for
fights, so a quiet scene can fail just for holding still. See [fightflow/SKILL.md](fightflow/SKILL.md).

## Make a TikTok edit

```
pip install -r requirements.txt -r requirements-edit.txt
```

Put some clips in `library/` (your own, or downloaded stock) and a song anywhere, then:

```
python edit.py make --music music/song.mp3 --footage library/night-drive --style phonk --title "NIGHT DRIVE"
```

The video lands in `edits/<name>/edit.mp4` at 1080x1920, with its loudness matched, the cuts on the beat and the
drop where the style wants it. It is a whole number of bars long, so it loops cleanly.

| Style | Looks like |
|---|---|
| `phonk` | Dark car and gym edit: slow muffled build, then hard cuts, punch zooms, shake and flashes |
| `velocity` | Speed ramps: each shot rushes in, hangs in slow motion, rushes out |
| `cinematic` | Travel film: long slow-motion shots, letterbox, grain, soft fades |
| `y2016` | The 2016 throwback: warm faded color, glow and grain |
| `clean` | Plain beat cuts for products and vlogs |

### No song? Compose one

```
python edit.py make --music phonk --footage library/night-drive --title "NIGHT DRIVE"
python edit.py song synthwave --seed 7      # just the track, into music/
```

`phonk`, `trap`, `synthwave` and `cinematic` tracks are synthesized from scratch on your computer: no samples and no
one else's recording in your video. The same `--seed` gives the same track, and another gives a new key, riff and
drum pattern. The beats and drop are saved beside each track, so the cuts land exactly.

### Making many of them quickly

```
python edit.py make --music music/song.mp3 --draft --variants 3   # three quick takes; pick one
python edit.py reroll edits/NAME/plan.json 3 7                     # new footage for shots 3 and 7 only
python edit.py render edits/NAME/plan.json                         # full quality, or after editing the plan by hand
```

- `sheet.jpg` numbers every shot, so you can say which one to change.
- `reroll ... --never` also stops those moments from being used again, in this edit or any later one. They are listed
  in `edits/rejected.json`.
- `plan.json` holds the whole edit: the clip, start second, speed ramp and effects of each shot.
- Shots are cached. After a change, only the shots that differ are rendered again.
- `--fx slowed-reverb`, `--fx sped-up` or `--fx bass-boost` reworks the song first, and the cuts follow the new tempo.
- `--title-look 3d` renders the title in Blender, and `python edit.py background grid` (or `tunnel`) makes looping
  footage of your own.

### Every shot on theme

The title is also the theme: with `--title "NIGHT DRIVE"`, footage that does not look like a night drive is left out,
including anything in daylight. Use `--theme "city at night"` to say it differently, or `--theme none` to use
everything.

```bash
python edit.py make --music phonk --footage my-clips --title "NIGHT DRIVE"
python edit.py check edits/NAME/plan.json          # test every shot again, for instance after editing the plan
```

It lists what it left out and why, and it looks at each finished shot before drawing the video. The judge is a small
image model (CLIP, about 155 MB, downloaded once). It can be wrong, so glance over `sheet.jpg` before posting.

### Steering an edit

| Option | What it does |
|---|---|
| `--drop 16.5` | Puts the drop at that second of your song. Use it when the guess is wrong |
| `--hook clip.mp4` | Opens on that clip or photo. Without it, the busiest-looking moment opens |
| `--loop` | The last shot runs straight into the first, so a replay has no seam |
| `--fresh` | Prefers footage your saved edits have not used yet |

Near-black and blank moments, and ones blown out by headlights, are used as little as the footage allows.

Styles are a few lines each in [editkit/styles.py](editkit/styles.py). Add your own there.

### Stock footage

With a free [Pexels](https://www.pexels.com/api/) or [Pixabay](https://pixabay.com/api/docs/) key in `.env`:

```
python edit.py fetch "red sports car night" --count 8
```

Clips are saved under `library/`, with their authors and licenses in `credits.json`. Both licenses allow commercial
use without credit, but not passing the clips on as they are, so keep `library/` out of public places (git already
ignores it). Pexels asks you to credit it where you can.

[Mixkit](https://mixkit.co/free-stock-video/) has good free clips and music too. Download those by hand: its
[terms](https://mixkit.co/terms/) forbid scripted bulk downloads. Check each item's license, since some videos are
for personal use only.

### Before you post

- **Music:** a license for a file does not stop TikTok's copyright check from muting it. To use a trending sound, run
  with `--silent`, then add the sound inside TikTok; the tool prints where in the song to start it. Business accounts
  can only use TikTok's Commercial Music Library for in-app sounds.
- **Originality:** TikTok keeps unoriginal or reused material out of For You unless you add something new. Mix in
  your own footage.
- **AI label:** turn it on for generated or heavily altered footage that looks real.

## Fit big videos on GitHub

GitHub warns about files over 50 MiB and [blocks files over 100 MiB](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github).
Run this once in each copy of a repository, and videos over 50 MiB are split for you on every commit:

```
python fitvideo.py install --repo path/to/your/repo
```

Then use git as usual. `clip.mp4` stays on your disk, and `clip.mp4.parts/` is committed in its place. Git keeps
listing `clip.mp4` as untracked, which is expected. Commit without naming the video's path (`git add clip.mp4`, then
`git commit -m "message"`): a commit that names it, such as `git commit -m "message" clip.mp4`, is refused, because git would
leave its index out of step with the commit.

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

This makes a paid render, and it asks before spending. Run `python vlog.py --help` for the individual steps.

## Using faces and voices

Use your own face and voice, or synthetic ones. Turn on the platform's AI label when you post.

## Where this came from

`vlogkit/`, `vlog.py`, `examples/` and `tests/` are copied from [ether314/muse](https://github.com/ether314/muse), which has
the full documentation for the vlog pipeline.

## License

MIT. See [LICENSE](LICENSE).

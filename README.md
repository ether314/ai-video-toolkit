# AI Video Toolkit

Tools for making short vertical videos with Meta's Muse Video 2, and for checking them before you post.

| Part | What it does | Language |
|---|---|---|
| `fightflow/` | Checks an action scene's plan before you pay for a render, then measures whether the cuts in the finished clip flow | Node |
| `vlogkit/` + `vlog.py` | Turns one photo and a cloned voice into a 30-second vlog: script, voice, render, captions, repair | Python |
| `tests/` | Runs the whole vlog pipeline against a local mock server, at no cost | Python |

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

The Node tests cover the fight plan rules and the cut checker. They include measurements from a real render that was
rejected for choppy cuts, which must keep failing.

## Check a fight scene

```
node fightflow/bin/fightflow.cjs lint fightflow/examples/zeus-poseidon-v3.plan.json
node fightflow/bin/fightflow.cjs build fightflow/examples/zeus-poseidon-v3.plan.json
node fightflow/bin/fightflow.cjs check clip.mp4 --sheet cuts.png
```

`lint` checks the plan, `build` prints the prompt, and `check` measures a finished clip. The checker is tuned for
fights, so a quiet scene can fail just for holding still. See [fightflow/SKILL.md](fightflow/SKILL.md).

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

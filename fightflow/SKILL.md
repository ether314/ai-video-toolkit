---
name: fight-flow
description: Plan, lint and check AI-generated fight and action scenes so the cuts flow instead of reading as a slideshow. Use this whenever you write or revise a prompt for a video model (Muse Video 2, Veo, Sora, Kling, Runway and the like) that contains a fight, duel, chase, battle or any action sequence with more than one shot, whenever you extend such a clip, and whenever you judge or report on a rendered action clip. Use it too when the user says the cuts are choppy, the scene does not flow, it looks like a slideshow, or it does not look like a real fight. Never call an action render good without running the check.
---

# Fight flow

Tools and rules for one problem: a multi-shot action clip from a video model whose shots each look fine, but whose cuts do not flow.

## Why this exists

On 2026-12-22 a 30-second anime fight was rendered from a prompt that described five separate three-second shots "joined by hard cuts", one action per shot. Every shot contained what the prompt asked for, so it was reported as following the prompt. The user's verdict: the cuts were bad, it did not flow, and it did not look like a real fight. Measured afterwards, five of the nine real cuts landed on a picture that had stopped moving, the first five shots were all about three seconds long, a fighter changed place between shots three times, and no blow ever landed on anyone.

Two lessons, and they are the whole skill:

1. **A fight is one chain of cause and effect, and a cut has to be carried by a movement.** Something starts moving before the cut and finishes after it: a thrown weapon, a fall, a charge. Shots written as self-contained scenes give the model nothing to carry across, so each shot settles into a pose before the cut.
2. **"Matches the prompt" is a different question from "flows".** Checking stills of each shot answers the first. Only looking across the cuts answers the second.

The one cut in that render that worked was the one where a thrown bolt left one shot and landed in the next. That is the pattern to repeat on every cut.

## The workflow

All commands run with Node. `<skill>` is this skill's folder.

### 1. Write the fight as a plan, not as prose

Write a plan file (JSON): shots made of beats, each fighter's position at the start of each shot, and for every cut the movement that carries it. Start from `examples/zeus-poseidon-v2.plan.json`, and read `references/plan-format.md` for the fields and every rule.

The shape of a good plan: each shot opens by *landing* the movement that the previous shot launched, shows its result on a fighter, then *launches* the next movement as its last beat. Land, react, launch.

### 2. Lint it until it passes

```
node <skill>/bin/fightflow.cjs lint plan.json
```

It prints each shot's time budget, whether each cut is carried, then FAIL and warn lines that say what to change. Fix every FAIL. Read the warnings; most are worth fixing.

What it refuses, in short: a cut nothing carries, a fighter who is somewhere else when the next shot starts, a blow with no visible result, a fight where nothing lands, equal shot lengths, the same framing on both sides of a cut, too many flashes, blank frames inside the clip, a shot too short for its action, a message over the Muse app's 4,000-character limit.

### 3. Build the message from the plan

```
node <skill>/bin/fightflow.cjs build plan.json
```

This prints the message to paste into Muse, and prints nothing if the plan fails lint. Send what it prints. Hand-editing the message afterwards puts back the problems the linter removed, so change the plan and rebuild.

Rendering costs the user tokens. Ask before sending, every time.

### 4. Check the render before saying anything about it

With the video file:

```
node <skill>/bin/fightflow.cjs check clip.mp4 --plan plan.json --sheet cuts.png
```

It needs ffmpeg. It reports where the cuts are, whether the picture is moving on both sides of each, shot rhythm, holds, flashes and flicker, and with `--plan` whether the planned shot changes happened. PASS or FAIL.

Then open `cuts.png`. It has one row per cut: four frames before, four after. For each row ask the question the numbers cannot answer: is the right half the *same movement* as the left half, going the same way, with everyone where they were? Motion on both sides of a cut is necessary, and this look is what makes it sufficient.

If the clip only exists inside a web app and has not been downloaded, scan it in the page; `references/browser-scan.md` has the steps. Downloading a file needs the user's go-ahead.

### 5. Report what was measured

Tell the user the flow verdict and the cuts that failed, by time, before anything about content. Say what was not checked: sound, for one, cannot be heard from here. If the check failed, say so plainly and propose the fix; do not describe the clip as following the prompt and leave it there.

One take is not a verdict on a prompt: renders vary. A FAIL on one take with a plan that passes lint usually means re-rendering, or keeping the good opening and redoing the rest as an extension.

## Extending a clip

An extension continues from the last frame of the clip it extends. So the first clip has to end on a picture, with the fighters in frame, and not on white or black. Lint the new part against the old one, and build it the same way:

```
node <skill>/bin/fightflow.cjs lint part2.plan.json --after part1.plan.json
node <skill>/bin/fightflow.cjs build part2.plan.json --after part1.plan.json
```

Set `"join": "seamless"` in the new plan to continue the same shot, or `"join": "cut"` to start on a hard cut, which then needs a movement in flight at the end of the first clip like any other cut. If the first clip will be extended, set `"extend": true` in its plan so the linter holds its ending to that.

For anything around 30 seconds, Meta's own advice is to render one take, review it, keep the good opening and regenerate the rest as an extension, in preference to planning two halves separately.

## When the plan format does not fit

The format assumes two or more fighters in an arena. For a chase, a single performer or another model, the tool may not apply but the rules do. Hold the prompt to them by hand:

- Every cut is carried by a movement that starts before it and finishes after it, in the same screen direction.
- Each shot starts with everyone where the last shot left them. Say where that is.
- Every action has a visible result on a person before the next action starts.
- Shot lengths vary. Three similar lengths in a row reads as a slideshow.
- Framing changes across every cut.
- Flashes are rare and never sit on a cut; nothing goes to white or black inside the clip.
- Describe what should be seen. Naming what should not appear can make it appear.

The render check works on any clip, whatever wrote the prompt.

## What this cannot tell you

- The check measures how much the picture changes. It cannot tell whether the movement after a cut is related to the one before it; that is what the contact sheet is for.
- Its thresholds were set on one real render and on synthetic clips. Treat a result near a threshold as a reason to look, not as a ruling.
- Very chaotic motion can read as a cut. Dissolves are not detected as cuts.
- A picture with almost no contrast (fog, a plain sky, a very dark shot, a white-out) cannot be compared frame to frame. The check calls it blank: it reports a blank ending or a hold, and it cannot find a cut hidden inside one.
- The beat timings, rhythm limits and flash budget in the linter are judgment, to be tuned as renders come in. `references/plan-format.md` says which numbers come from where.
- A plan that passes is a well-formed fight. Whether a given model renders it well is only known after a render.

## Keeping it honest

`node <skill>/test/run.cjs` runs the tests. They include the scan of the rejected render, which must keep failing, and the prompt that produced it written as a plan, which must keep failing on the same cuts. If a change to a threshold makes either pass, the change is wrong.

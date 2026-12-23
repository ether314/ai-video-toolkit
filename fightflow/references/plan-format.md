# The fight plan format

A plan is a JSON file. `examples/zeus-poseidon-v2.plan.json` is a complete one that passes; `examples/zeus-poseidon-v1.plan.json` is the rejected prompt written the same way, kept as the counter-example.

Contents: [Top level](#top-level) · [Shots](#shots) · [Beats](#beats) · [Cuts](#cuts) · [Rules](#rules) · [Where the numbers come from](#where-the-numbers-come-from)

## Top level

| Field | Meaning |
|---|---|
| `seconds` | Whole number, 4 to 30. The shots must add up to it. |
| `aspect` | `"9:16"` (default), `"16:9"` or `"1:1"`. |
| `style` | The look, in positive terms. One short paragraph. |
| `fighters` | Two or more, keyed by an id. Each has `name`, `look`, `prop` (what they hold) and `color`. |
| `arena` | `look` (the place), `zones` (named places a fighter can be) and `axis` (which side of the frame each fighter attacks from). |
| `sound` | Ambience, effects, music, who speaks. |
| `shots` | The shots, in order. At most 16. |
| `extend` | `true` if this clip will be extended later. Its ending must then be a picture. |
| `join` | Only in a plan that extends another: `"cut"` (default) or `"seamless"`. |
| `title`, `note` | Free text for people. Not sent. |

`zones` are how the linter follows geography. Three or four are enough: where each fighter starts, and where they can be driven to.

`axis` is the screen-direction rule in words, for example: one fighter attacks from above and the other from below, so one's attacks travel down the frame and the other's up it. Fixing this is what keeps a carried movement going the same way after the cut.

## Shots

| Field | Meaning |
|---|---|
| `seconds` | Length of the shot. At least 1; under 1.5 draws a warning. |
| `frame` | `extreme-wide`, `wide`, `full`, `medium`, `close` or `extreme-close`. Must differ from the shot before. |
| `camera` | One sentence saying the framing and angle. It opens the shot in the message. |
| `where` | Each fighter's zone when the shot starts. A fighter in mid-move is written `"from>to"`. |
| `beats` | What happens, in order. |
| `cut` | How the cut *out of* this shot is carried. See [Cuts](#cuts). Not on the last shot. |

`where` describes the instant of the cut. If the previous shot ends with a fighter falling from `sky` to `sea`, this shot's `where` for that fighter is `"sky>sea"`, and its first beat lands the fall.

## Beats

Every beat has a `type`, and all but `flash` and `line` need `text`: one sentence describing what is seen.

| Type | Extra fields | Use |
|---|---|---|
| `establish` | | Set the scene. First shot only. |
| `windup` | `who` | A fighter readies something. |
| `attack` | `id`, `who`, `at`, `range` (`melee` or `ranged`), `dir`, optional `to` | A fighter attacks another. `to` is where a charging or diving attacker ends up. |
| `impact` | `of` (an attack id), `how` (`hit`, `block`, `dodge`, `clash`) | The attack lands. |
| `react` | `who` (a fighter id or `both`) | What the impact does to a fighter. |
| `move` | `id`, `who`, `to` (a zone), `dir`, optional `cause` (an attack id) | A fighter changes zone. With `cause` it is a knockback and counts as the reaction. |
| `arrive` | `of` (a move id) | Lands a move that was carried across the cut. First beat of a shot only. |
| `summon` | `who` | A fighter calls up something big: a wave, a storm. |
| `line` | `who`, `say`, optional `text` (lead-in), optional `over` | A spoken line. `say` has no quotation marks. `over: true` means it is spoken over the neighboring action and takes no time of its own. |
| `hold` | | The picture holds. Last shot only, or it warns. |
| `flash` | optional `kind` (`impact`, `white`, `black`), optional `text` | One impact frame straight after an impact. `white` and `black` are blank frames and may only be the very last beat. |

`dir` is `up`, `down`, `left`, `right`, `toward` or `away`: the way the thing crosses the frame.

A `move` that is not the last beat of its shot finishes inside the shot. An `attack` that is not the last beat needs its `impact` later in the same shot.

## Cuts

A cut is carried when the last beat of a shot launches something (`attack` or `move`) and the first beat of the next shot lands it (`impact` or `arrive` with the same id).

```json
"cut": { "carry": "bolt", "text": "the bolt is still streaking down" }
```

`text` becomes the sentence "Cut mid-motion: the bolt is still streaking down." in the message. The landing sentence in the next shot should say which way the thing enters the frame ("comes down from the top of the frame").

A cut that deliberately starts fresh:

```json
"cut": { "reset": true, "reason": "the fight moves under water" }
```

A clip gets one reset per full ten seconds, never two in a row, and the shot after it must open on action.

## Rules

Errors stop the build. Warnings do not.

| Id | Level | What it catches | Why |
|---|---|---|---|
| `uncarried-cut` | error | A cut with no movement in flight across it. | The main cause of the rejected render: shots settle into a pose, then cut. |
| `teleport` | error | A fighter's `where` does not match where the last shot left them. | Geography resetting between shots is what makes cuts feel unrelated. |
| `no-reaction` | error | A hit, block or clash with no `react` or caused `move` after it. | A blow with no result is a pose, not a fight. |
| `nothing-lands` | error | No impact in the plan is a `hit`. | If everything is blocked or cancels out, nothing is at stake. |
| `never-lands`, `late-landing`, `lands-twice`, `unknown-id`, `duplicate-id` | error | Attacks and moves that do not resolve cleanly. | |
| `out-of-reach` | error | A melee attack between fighters in different zones. | |
| `metronome` | error | Three or more shots in a row within 1.2x of each other, averaging 2s or more. | Equal shot lengths read as a slideshow. A flurry of short equal shots is allowed. |
| `jump-cut` | error | Same `frame` on both sides of a cut. | |
| `flash-budget` | error | More flash beats than one per ten seconds, rounded up. | Flashes hide the action and the cuts. |
| `blank-frames` | error | White or black frames anywhere but the last beat, or at all when `extend` is set. | An extension continues from the last frame; white gives it nothing. |
| `flash` | error | An impact frame that does not follow an impact. | |
| `no-time` | error | The shortest the beats can take is longer than the shot. | |
| `too-short` | error | A shot under 1s. | Very quick shots are often skipped. |
| `opener` | error | `establish` outside the first shot, or a non-action opening after a reset. | |
| `resets` | error | Too many reset cuts, or two in a row. | |
| `total` | error | Shots do not add up to `seconds`. | |
| `repeated-line`, `stray-quote` | error | A spoken line written twice; quotation marks in descriptions. | Quoted text is read as dialogue, and each line should appear once. |
| `too-long` | error | Built message over 4,000 characters. | The Muse app's video tool rejects it. |
| `blank-join`, `previous-plan` | error | Extending a clip that ends on blank frames; an unusable `--after` plan. | |
| `tight` | warn | Comfortable action time is over 1.25x the shot. | Expect a rushed or dropped beat. |
| `dead-air` | warn | Shot is much longer than its action. | The picture sits still before the cut. |
| `direction` | warn | The landing sentence has no direction word. | |
| `cut-sentence` | warn | A carried cut with no `cut.text`. | |
| `short-shot`, `hold`, `even-rhythm`, `slow` | warn | Rhythm and pacing. | |
| `negative` | warn | "no", "never", "without" and similar in descriptions. | Naming what you do not want can make it appear. "no speech" and "no music" are allowed. |
| `flash-words` | warn | Flash, strobe or flicker mentioned outside a flash beat. | A blanket "flash on every hit" multiplies flashes past the budget. |
| `two-voices` | warn | More than one fighter speaks. | Voices can blend within one clip. |
| `one-sided` | warn | A fighter never attacks. | |
| `long-take` | warn | 20 seconds or more. | Long single takes can drop or reorder shots. |
| `long` | warn | Message over 3,900 characters. | |

## Where the numbers come from

**Meta's Muse Video 2 documentation:** clips of 4 to 30 whole seconds; about 16 shots a request at most; very quick cuts, especially early, tend to be skipped; long takes can drop or reorder shots; describe what should be seen and prefer positive phrasing; each spoken line once, in quotation marks, with the speaker named; one speaker per clip is safer; an extension picks up from the final frame of the clip before.

**Observed in the Muse app:** its video tool rejected a 5,108-character message and accepted 3,909. The linter counts the whole message against 4,000, which is slightly stricter than the tool.

**Measured on the rejected render:** the plan rules `uncarried-cut`, `teleport`, `no-reaction`, `metronome` and `blank-frames` each correspond to something found in that clip. The test suite checks that the cuts the linter rejects in the v1 plan are the cuts the render made cold.

**Judgment, to be tuned:** how long each beat needs (the `BEATS` table in `lib/plan.cjs`), the 1.2x rhythm limit, the flash budget, the reset budget. These are reasonable starting points for 24 fps action, not measurements. When a render shows one is off, change it in `RULES` or `BEATS` and rerun the tests.

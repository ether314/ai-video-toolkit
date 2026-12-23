// Tests for fightflow. Run: node test/run.cjs   (add --show to print the reports)
'use strict';
const fs = require('fs');
const os = require('os');
const path = require('path');
const { spawnSync } = require('child_process');
const flow = require('../lib/flow.cjs');
const plans = require('../lib/plan.cjs');
const synthetic = require('./synthetic.cjs');

let passed = 0, failed = 0, skipped = 0;
function check(name, fn) {
  try {
    if (fn() === 'skip') { skipped++; console.log('skip  ' + name); return; }
    passed++; console.log('ok    ' + name);
  } catch (e) { failed++; console.log('FAIL  ' + name + '\n      ' + String(e.message).split('\n').join('\n      ')); }
}
function eq(actual, expected, what) {
  const a = JSON.stringify(actual), b = JSON.stringify(expected);
  if (a !== b) throw new Error((what || 'value') + ': expected ' + b + ', got ' + a);
}
function ok(cond, what) { if (!cond) throw new Error(what); }
const ids = list => [...new Set(list.map(x => x.id))].sort();
const readJson = rel => JSON.parse(fs.readFileSync(path.join(__dirname, rel), 'utf8'));
const v1 = () => readJson('../examples/zeus-poseidon-v1.plan.json');
const v2 = () => readJson('../examples/zeus-poseidon-v2.plan.json');
const render = () => flow.analyze(flow.unpackFeatures(readJson('fixtures/zeus-poseidon-30s.features.json')));
const hasError = (res, id, where) => res.errors.some(x => x.id === id && (!where || x.where.includes(where)));
const hasWarning = (res, id, where) => res.warnings.some(x => x.id === id && (!where || x.where.includes(where)));
function needError(res, id, where) {
  ok(hasError(res, id, where), 'expected a "' + id + '" error' + (where ? ' at ' + where : '') + ', got: ' + (res.errors.map(x => x.id + ' [' + x.where + ']').join(', ') || 'none'));
}

// ============ render checker: synthetic clips with known answers ============
const run = name => flow.analyze(synthetic.cases[name]());

check('check: varied shots cut on movement pass', () => {
  const rep = run('good');
  eq(rep.verdict, 'PASS', 'verdict');
  eq(rep.cuts.map(c => c.t), [2.17, 3.42, 6.17, 7.25, 9.08], 'cut times');
  eq(rep.cuts.map(c => c.label), ['on-action', 'on-action', 'on-action', 'on-action', 'on-action'], 'labels');
});
check('check: the same clip animated on twos passes', () => {
  const rep = run('goodOnTwos');
  eq(rep.verdict, 'PASS', 'verdict');
  eq(rep.cuts.map(c => c.t), [2.17, 3.42, 6.17, 7.25, 9.08], 'cut times');
});
check('check: equal shots that stop before every cut fail three ways', () => {
  const rep = run('vignettes');
  eq(rep.verdict, 'FAIL', 'verdict');
  eq(rep.cuts.map(c => c.label), ['cold', 'cold', 'cold', 'cold'], 'labels');
  eq(ids(rep.problems), ['cold-cuts', 'holds', 'metronome'], 'problems');
});
check('check: cuts behind white frames are reported as hidden', () => {
  const rep = run('flashCuts');
  eq(rep.verdict, 'PASS', 'verdict');
  eq(rep.cuts.map(c => c.label), ['flash', 'on-action', 'flash', 'on-action'], 'labels');
  eq(ids(rep.warnings), ['flash-cuts'], 'warnings');
});
check('check: a long stop inside a shot fails', () => {
  const rep = run('hold');
  eq(rep.verdict, 'FAIL', 'verdict');
  eq(ids(rep.problems), ['holds'], 'problems');
});
check('check: a clip that ends on white is flagged for extension', () => {
  const rep = run('endsWhite');
  eq(rep.verdict, 'PASS', 'verdict');
  eq(ids(rep.warnings), ['ends-blank'], 'warnings');
  eq(rep.blankEnd, { start: 6, secs: 0.42 }, 'blank ending');
  eq(rep.shots.map(x => x.secs), [2.08, 1.42, 2.5], 'shots leave the blank ending out');
});
// Pictures with almost no contrast cannot be compared frame to frame. They must not be counted as cuts.
check('check: a featureless ending is a blank ending, not a shot', () => {
  const rep = run('flatEnding');
  eq(rep.cuts.map(c => c.t), [2], 'cut times');
  eq(rep.shots.map(x => x.secs), [2, 1.5], 'shots');
  eq(rep.blankEnd, { start: 3.5, secs: 2.5 }, 'blank ending');
  eq(ids(rep.warnings), ['ends-blank'], 'warnings');
});
check('check: a shot that fades to nothing and back is one shot with a hold in it', () => {
  const rep = run('fadeThroughFlat');
  eq(rep.cuts.map(c => c.t), [2.5, 6.5], 'cut times');
  eq(rep.shots.map(x => x.secs), [2.5, 4, 2], 'shots');
  ok(rep.holds.some(h => h.shot === 2), 'expected a hold in shot 2, got ' + JSON.stringify(rep.holds));
  eq(rep.blankEnd, null, 'blank ending');
});
check('check: a hazy shot drifting in and out of measurable contrast is not cut up', () => {
  const rep = run('hazyEnding');
  eq(rep.cuts.map(c => c.t), [2, 3.5], 'cut times');
  eq(rep.shots.map(x => x.secs), [2, 1.5, 3], 'shots');
  eq(rep.cuts[1].stillAfter, true, 'the hazy shot reads as a still picture');
});
check('check: a saved scan survives a round trip, and damage is caught', () => {
  const feat = synthetic.cases.good(), packed = flow.packFeatures(feat), back = flow.unpackFeatures(packed);
  for (const k of ['l', 's', 'm', 'z']) eq(back[k], feat[k], k);
  eq(flow.format(flow.analyze(back)), flow.format(flow.analyze(feat)), 'report');
  const bad = JSON.parse(JSON.stringify(packed));
  bad.rows.m[1] = 'ff' + bad.rows.m[1].slice(2);
  let caught = false;
  try { flow.unpackFeatures(bad); } catch (e) { caught = true; }
  eq(caught, true, 'damage caught');
});

// ============ render checker: the real render that was rejected ============
check('check: the rejected Zeus vs. Poseidon render still fails', () => {
  const rep = render();
  eq(rep.verdict, 'FAIL', 'verdict');
  eq(ids(rep.problems), ['cold-cuts', 'holds', 'metronome'], 'problems');
  eq(rep.cuts.map(c => c.t), [2.96, 6.04, 9.04, 12.25, 15.04, 16.33, 17.54, 20.33, 22.46, 24.79], 'cut times');
  eq(rep.cuts.map(c => c.label), ['on-action', 'cold', 'cold', 'cold', 'flash', 'cold', 'cold', 'on-action', 'on-action', 'on-action'], 'labels');
  eq(rep.shots.slice(0, 5).map(s => s.secs), [2.96, 3.08, 3, 3.21, 2.79], 'first five shots');
});

// ============ plan linter ============
check('lint: the reworked fight passes with no warnings, every cut carried', () => {
  const res = plans.lint(v2());
  eq(res.errors.map(x => x.id + ' [' + x.where + ']'), [], 'errors');
  eq(res.warnings.map(x => x.id + ' [' + x.where + ']'), [], 'warnings');
  eq(res.cuts.map(c => c.by), ['bolt', 'spout', 'hammer', 'fall', 'wave'], 'carried by');
  ok(res.chars <= plans.RULES.warnChars, 'message is ' + res.chars + ' characters');
});
check('lint: the rejected prompt fails, and only its first cut is carried', () => {
  const res = plans.lint(v1());
  eq(res.ok, false, 'ok');
  eq(res.cuts.map(c => c.carried), [true, false, false, false], 'carried');
  eq(ids(res.errors), ['blank-frames', 'flash-budget', 'metronome', 'no-reaction', 'nothing-lands', 'teleport', 'uncarried-cut'], 'errors');
  eq(res.errors.filter(x => x.id === 'teleport').map(x => x.where), ['shot 3', 'shot 4', 'shot 5'], 'teleports');
  ok(!hasError(res, 'no-time'), 'the rejected prompt was not short of time; no-time should not fire');
});
check('lint and render agree: the cuts the linter rejects are the cuts the render made cold', () => {
  const res = plans.lint(v1()), m = flow.matchCuts(render(), plans.cutTimes(v1()));
  eq(m.missing, [], 'planned cuts missing from the render');
  m.rows.forEach((row, k) => eq(row.found.label, res.cuts[k].carried ? 'on-action' : 'cold', 'cut ' + (k + 1) + ' at ' + row.found.t + 's'));
});

const breaks = [
  ['a shot that ends on a pose', p => { p.shots[1].beats.pop(); }, 'uncarried-cut', 'cut 2'],
  ['a shot that opens fresh instead of landing the move', p => { p.shots[2].beats[0] = { type: 'windup', who: 'poseidon', text: 'He raises the trident.' }; }, 'uncarried-cut', 'cut 2'],
  ['a fighter who changes place between shots', p => { p.shots[3].where.poseidon = 'spire'; }, 'teleport', 'shot 4'],
  ['equal shot lengths', p => { p.shots.forEach(s => { s.seconds = 2.5; }); }, 'metronome'],
  ['a hit nobody reacts to', p => { p.shots[2].beats.splice(3, 1); }, 'no-reaction', 'shot 3'],
  ['an attack that never lands', p => { p.shots[2].beats.splice(2, 2); }, 'never-lands', 'shot 3'],
  ['a hand-to-hand strike from across the arena', p => { p.shots[1].beats.splice(2, 0, { type: 'attack', id: 'jab', who: 'poseidon', at: 'zeus', range: 'melee', dir: 'up', text: 'He jabs the trident up at Zeus.' }, { type: 'impact', of: 'jab', how: 'hit', text: 'It lands.' }, { type: 'react', who: 'zeus', text: 'Zeus reels.' }); }, 'out-of-reach', 'shot 2'],
  ['a fight where no blow lands', p => { p.shots[2].beats[2].how = 'block'; p.shots[3].beats[0].how = 'block'; }, 'nothing-lands'],
  ['more flashes than the budget', p => { p.shots[1].beats.splice(1, 0, { type: 'flash' }); p.shots[3].beats.splice(1, 0, { type: 'flash' }); }, 'flash-budget'],
  ['white frames inside the clip', p => { p.shots[5].beats.splice(4, 0, { type: 'flash', kind: 'white', text: 'The frame goes white.' }); }, 'blank-frames', 'shot 6'],
  ['a shot too short for its action', p => { p.shots[2].seconds = 1.5; p.shots[5].seconds = 5; }, 'no-time', 'shot 3'],
  ['the same framing on both sides of a cut', p => { p.shots[1].frame = 'wide'; }, 'jump-cut', 'cut 1'],
  ['an establishing beat after the first shot', p => { p.shots[4].beats.splice(1, 0, { type: 'establish', text: 'The sea stretches to the horizon.' }); }, 'opener', 'shot 5'],
  ['a spoken line written twice', p => { p.shots[2].beats.splice(4, 0, { type: 'line', who: 'zeus', say: 'Kneel, brother.' }); }, 'repeated-line'],
  ['quotation marks in a description', p => { p.shots[0].beats[0].text = 'Poseidon stands by a rock carved with the word "sea".'; }, 'stray-quote'],
  ['a message over the Muse limit', p => { p.style += ' ' + 'Rain streaks across the frame. '.repeat(8); }, 'too-long'],
  ['shots that do not add up', p => { p.shots[5].seconds = 4; }, 'total'],
  ['an ending on white when the clip will be extended', p => { p.extend = true; p.shots[5].beats.push({ type: 'flash', kind: 'white', text: 'The last frames go white.' }); }, 'blank-frames'],
];
for (const [name, mutate, id, where] of breaks) {
  check('lint refuses ' + name, () => {
    const p = v2();
    mutate(p);
    needError(plans.lint(p), id, where);
  });
}

check('lint warns about negative wording, flash wording and a landing with no direction', () => {
  const p = v2();
  p.style += ' Never 3D.';
  p.sound += ' A flash of thunder.';
  p.shots[1].beats[0].text = 'The same bolt arrives and he catches it on the prongs.';
  const res = plans.lint(p);
  eq(res.ok, true, 'still passes');
  ok(hasWarning(res, 'negative', 'style'), 'negative warning');
  ok(hasWarning(res, 'flash-words', 'sound'), 'flash-words warning');
  ok(hasWarning(res, 'direction', 'cut 1'), 'direction warning');
});
check('lint reports a broken plan instead of crashing', () => {
  for (const bad of [null, [], {}, { seconds: 15 }, { ...v2(), shots: [{}] }, { ...v2(), seconds: 45 }]) {
    const res = plans.lint(bad);
    eq(res.ok, false, 'ok');
    eq(ids(res.errors), ['shape'], 'errors');
  }
});

// ============ extending a clip ============
function part2() {
  const p = v2();
  return {
    seconds: 5, join: 'seamless', style: p.style, fighters: p.fighters, arena: p.arena, sound: p.sound,
    shots: [
      { seconds: 2, frame: 'full', camera: 'Full shot from the side.', where: { zeus: 'air', poseidon: 'air' },
        beats: [
          { type: 'attack', id: 'heave', who: 'poseidon', at: 'zeus', range: 'melee', dir: 'up', text: 'Poseidon heaves the trident up against the bolt.' },
          { type: 'impact', of: 'heave', how: 'hit', text: 'The lock breaks and the prongs slam into Zeus.' },
          { type: 'move', id: 'fling', who: 'zeus', to: 'sky', dir: 'up', cause: 'heave', text: 'Zeus is flung up toward the clouds.' },
        ],
        cut: { carry: 'fling', text: 'Zeus is still rising' } },
      { seconds: 3, frame: 'wide', camera: 'Wide shot in the clouds.', where: { zeus: 'air>sky', poseidon: 'air' },
        beats: [
          { type: 'arrive', of: 'fling', text: 'Zeus tumbles up through the clouds and catches himself.' },
          { type: 'windup', who: 'zeus', text: 'He draws a fresh bolt from the storm.' },
          { type: 'hold', text: 'He looks down at the sea, grinning.' },
        ] },
    ],
  };
}
check('extend: a seamless extension that starts where the first clip ended is accepted', () => {
  const res = plans.lint(part2(), { previous: v2() });
  for (const id of ['teleport', 'blank-join', 'previous-plan', 'uncarried-cut', 'late-landing']) ok(!hasError(res, id), 'unexpected ' + id + ': ' + JSON.stringify(res.errors));
  ok(res.message.startsWith('Please extend the clip above by 5 seconds and keep the original render.'), 'extension wording');
  ok(res.message.includes('single 20-second file'), 'joined length');
  ok(res.message.includes('Continue seamlessly from the final frame'), 'seamless wording');
});
check('extend: an extension may reuse an id that the first clip has finished with', () => {
  const p = part2();
  p.shots[0].beats[0].id = 'bolt';
  p.shots[0].beats[1].of = 'bolt';
  p.shots[0].beats[2].cause = 'bolt';
  const res = plans.lint(p, { previous: v2() });
  ok(!hasError(res, 'duplicate-id') && !hasError(res, 'lands-twice'), 'unexpected: ' + JSON.stringify(res.errors));
});
check('extend: an extension that moves a fighter at the join is refused', () => {
  const p = part2();
  p.shots[0].where.poseidon = 'sea';
  needError(plans.lint(p, { previous: v2() }), 'teleport', 'shot 1');
});
check('extend: extending a clip that ends on white is refused', () => {
  needError(plans.lint(part2(), { previous: v1() }), 'blank-join');
});
check('extend: a hard-cut join needs a movement in flight at the end of the first clip', () => {
  const p = part2();
  p.join = 'cut';
  p.shots[0].frame = 'medium';
  needError(plans.lint(p, { previous: v2() }), 'uncarried-cut', 'join');
});

// ============ builder ============
check('build: the message says each line once and names what moves at every cut', () => {
  const res = plans.lint(v2()), msg = res.message;
  ok(msg.startsWith('Make one 15-second vertical 9:16 video with Muse Video 2 as a single generation.'), 'opening');
  eq(msg.split('Zeus says: "Kneel, brother."').length - 1, 1, 'times the line appears');
  eq(msg.split('"').length - 1, 2, 'quotation marks');
  eq(msg.split('Cut mid-motion:').length - 1, 5, 'cut sentences');
  eq(msg.split('One black-and-white impact frame.').length - 1, 1, 'impact frames');
  ok(/\n\n0-2\.5s: /.test(msg) && /\n\n12-15s: /.test(msg), 'timestamps');
  eq(res.chars, msg.length, 'chars');
});

// ============ command line ============
const cli = path.join(__dirname, '..', 'bin', 'fightflow.cjs');
const ex = name => path.join(__dirname, '..', 'examples', name);
const sh = (...args) => spawnSync(process.execPath, [cli, ...args], { encoding: 'utf8', windowsHide: true });

check('cli: lint exits 0 for the reworked fight and 1 for the rejected one', () => {
  const good = sh('lint', ex('zeus-poseidon-v2.plan.json')), bad = sh('lint', ex('zeus-poseidon-v1.plan.json'));
  eq(good.status, 0, 'v2 exit code'); ok(good.stdout.includes('PLAN LINT: PASS'), 'v2 output');
  eq(bad.status, 1, 'v1 exit code'); ok(bad.stdout.includes('NOT CARRIED'), 'v1 output');
});
check('cli: build prints the message for a clean plan and nothing for a failing one', () => {
  const good = sh('build', ex('zeus-poseidon-v2.plan.json')), bad = sh('build', ex('zeus-poseidon-v1.plan.json'));
  eq(good.status, 0, 'v2 exit code');
  eq(good.stdout, plans.lint(v2()).message + '\n', 'v2 message');
  eq(bad.status, 1, 'v1 exit code');
  eq(bad.stdout, '', 'v1 message');
});
check('cli: check-features fails the rejected render and lines it up with its plan', () => {
  const r = sh('check-features', path.join(__dirname, 'fixtures', 'zeus-poseidon-30s.features.json'), '--plan', ex('zeus-poseidon-v1.plan.json'));
  eq(r.status, 1, 'exit code');
  ok(r.stdout.includes('FLOW CHECK: FAIL'), 'verdict');
  ok(r.stdout.includes('PLAN MATCH: 4 of 4 planned cuts found'), 'plan match: ' + r.stdout.split('\n').find(l => l.startsWith('PLAN MATCH')));
});
check('cli: bad input gets a usage error, exit code 2', () => {
  eq(sh('frobnicate', 'x').status, 2, 'unknown command');
  eq(sh('lint', path.join(__dirname, 'no-such-file.json')).status, 2, 'missing file');
  eq(sh('lint').status, 2, 'no file');
});
check('cli: check reads a video file with ffmpeg and finds its cuts', () => {
  if (spawnSync('ffmpeg', ['-version'], { windowsHide: true }).error) return 'skip';
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'fightflow-'));
  try {
    const video = path.join(dir, 'three-shots.mp4'), sheet = path.join(dir, 'sheet.png'), scan = path.join(dir, 'scan.json');
    // Three different moving test patterns, 2s + 1.5s + 2.5s, joined by hard cuts.
    const made = spawnSync('ffmpeg', ['-hide_banner', '-v', 'error', '-y',
      '-f', 'lavfi', '-i', 'testsrc2=size=360x640:rate=24:duration=2',
      '-f', 'lavfi', '-i', 'mandelbrot=size=360x640:rate=24:end_scale=0.05',
      // Every source here draws the same picture on every run. ffmpeg's "gradients" source does not,
      // even with a seed, and now and then draws a featureless one.
      '-f', 'lavfi', '-i', 'testsrc=size=360x640:rate=24',
      '-filter_complex', '[1:v]trim=duration=1.5,setpts=PTS-STARTPTS[b];[2:v]trim=duration=2.5,setpts=PTS-STARTPTS[c];[0:v][b][c]concat=n=3:v=1:a=0,format=yuv420p',
      '-t', '6', video], { encoding: 'utf8', windowsHide: true });
    eq(made.status, 0, 'ffmpeg made the test clip (' + String(made.stderr).trim() + ')');
    const r = sh('check', video, '--json', '--sheet', sheet, '--save', scan);
    ok(r.status === 0 || r.status === 1, 'exit code ' + r.status + ': ' + r.stderr);
    const out = JSON.parse(r.stdout);
    eq(out.report.frames, 144, 'frames');
    eq(out.report.cuts.map(c => c.t), [2, 3.5], 'cut times');
    ok(fs.statSync(sheet).size > 1000, 'contact sheet written');
    eq(flow.analyze(flow.unpackFeatures(JSON.parse(fs.readFileSync(scan, 'utf8')))).cuts.map(c => c.t), [2, 3.5], 'saved scan');
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

// The same synthetic clips, but saved as real video files and read back through ffmpeg:
// encoding, decoding and rescaling must not change what the checker concludes.
for (const name of ['good', 'goodOnTwos', 'vignettes', 'flashCuts', 'hold', 'endsWhite', 'flatEnding', 'fadeThroughFlat', 'hazyEnding']) {
  check('cli: check reaches the same conclusion on "' + name + '" after a trip through a video file', () => {
    if (spawnSync('ffmpeg', ['-version'], { windowsHide: true }).error) return 'skip';
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'fightflow-'));
    try {
      const rawFile = path.join(dir, name + '.rgb'), video = path.join(dir, name + '.mp4');
      fs.writeFileSync(rawFile, Buffer.concat(synthetic.raw[name]().map(px => Buffer.from(px))));
      const made = spawnSync('ffmpeg', ['-hide_banner', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '36x64', '-r', '24', '-i', rawFile,
        '-vf', 'scale=360:640:flags=bicubic', '-pix_fmt', 'yuv420p', '-r', '24', video], { encoding: 'utf8', windowsHide: true });
      eq(made.status, 0, 'ffmpeg made the clip (' + String(made.stderr).trim() + ')');
      const r = sh('check', video, '--json');
      ok(r.status === 0 || r.status === 1, 'exit code ' + r.status + ': ' + r.stderr);
      const got = JSON.parse(r.stdout).report, want = run(name);
      eq(got.verdict, want.verdict, 'verdict');
      eq(got.cuts.map(c => c.t + ' ' + c.label), want.cuts.map(c => c.t + ' ' + c.label), 'cuts');
      eq(ids(got.problems), ids(want.problems), 'problems');
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });
}

if (process.argv.includes('--show')) {
  console.log('\n----- the rejected render -----\n' + flow.format(render()));
  console.log('\n----- the rejected prompt -----\n' + plans.format(plans.lint(v1())));
  console.log('\n----- the reworked fight -----\n' + plans.format(plans.lint(v2())));
}

console.log('\n' + passed + ' passed, ' + failed + ' failed' + (skipped ? ', ' + skipped + ' skipped' : ''));
process.exit(failed ? 1 : 0);

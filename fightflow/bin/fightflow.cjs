#!/usr/bin/env node
// fightflow: keep AI fight scenes from cutting like a slideshow.
//   lint   a fight plan before it is sent      (lib/plan.cjs)
//   build  the message to paste into Muse      (lib/plan.cjs)
//   check  a rendered clip's cuts and rhythm   (lib/flow.cjs)
'use strict';
const fs = require('fs');
const path = require('path');
const { spawnSync } = require('child_process');
const flow = require('../lib/flow.cjs');
const plans = require('../lib/plan.cjs');

const USAGE = `fightflow ${plans.VERSION}

  node fightflow.cjs lint  <plan.json> [--after <plan.json>] [--json]
      Check a fight plan. Exit code 0 when it passes, 1 when it fails.

  node fightflow.cjs build <plan.json> [--after <plan.json>] [--out <file>]
      Print the message to paste into Muse. Refuses a plan that fails lint.

  node fightflow.cjs check <video> [--plan <plan.json>] [--sheet <file.png>] [--save <features.json>] [--json]
      Measure a rendered clip: where the cuts are, whether the picture is moving on both
      sides of each one, shot rhythm, holds and flashes. Needs ffmpeg. Exit code 1 on FAIL.
      --sheet writes a contact sheet of the frames around every cut, to look at.

  node fightflow.cjs check-features <features.json> [--plan <plan.json>] [--json]
      The same report from a scan saved earlier (for clips scanned in a browser page).

  --after names the plan of the clip being extended, so the join is checked too.`;

class UsageError extends Error {}

function parseArgs(argv) {
  const args = { _: [] };
  const takesValue = new Set(['after', 'out', 'plan', 'sheet', 'save']);
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (!a.startsWith('--')) { args._.push(a); continue; }
    const k = a.slice(2);
    if (takesValue.has(k)) {
      if (i + 1 >= argv.length) throw new UsageError('--' + k + ' needs a value.');
      args[k] = argv[++i];
    } else if (k === 'json') args.json = true;
    else throw new UsageError('Unknown option ' + a + '.');
  }
  return args;
}

function readJson(file, what) {
  let text;
  try { text = fs.readFileSync(file, 'utf8'); } catch (e) { throw new UsageError('Cannot read ' + what + ' ' + file + ': ' + e.code); }
  try { return JSON.parse(text.replace(/^\uFEFF/, '')); } catch (e) { throw new UsageError(what + ' ' + file + ' is not valid JSON: ' + e.message); }
}

function ffmpeg(args, wantOutput) {
  const r = spawnSync('ffmpeg', ['-hide_banner', '-v', 'error', ...args], { maxBuffer: 1024 * 1024 * 1024, windowsHide: true });
  if (r.error) throw new UsageError(r.error.code === 'ENOENT' ? 'ffmpeg was not found. Install it, or scan the clip in a browser page and use check-features.' : 'ffmpeg could not run: ' + r.error.message);
  if (r.status !== 0) throw new UsageError('ffmpeg failed: ' + String(r.stderr).trim().split('\n').slice(-3).join(' | '));
  return wantOutput ? r.stdout : null;
}

// Decode a clip to 24 small frames a second and measure each one.
function scanFile(file) {
  if (!fs.existsSync(file)) throw new UsageError('Cannot find ' + file + '.');
  const raw = ffmpeg(['-i', path.resolve(file), '-an', '-vf', 'fps=24,scale=' + flow.W + ':' + flow.H + ':flags=area', '-pix_fmt', 'rgb24', '-f', 'rawvideo', '-'], true);
  const size = flow.W * flow.H * 3, n = Math.floor(raw.length / size);
  if (n < 12) throw new UsageError('Only ' + n + ' frames could be read from ' + file + '.');
  const frames = [];
  for (let f = 0; f < n; f++) frames.push(flow.frameStats(raw.subarray(f * size, (f + 1) * size), 3, f ? frames[f - 1] : null));
  return flow.finishFeatures(frames, 24);
}

// One row per cut: the four frames before it and the four from it on.
function contactSheet(file, rep, out) {
  const rows = rep.cuts.slice(0, 16);
  if (!rows.length) return false;
  // Eight frames a row. Near either end of the clip the window slides instead of repeating a
  // frame, and reported cuts are at least 0.6s apart, so no frame belongs to two rows.
  const picks = [];
  for (const c of rows) {
    const start = Math.max(0, Math.min(rep.frames - 8, Math.round(c.t * 24) - 4));
    for (let k = 0; k < 8; k++) picks.push(start + k);
  }
  const select = picks.map(f => 'eq(n\\,' + f + ')').join('+');
  const filter = 'fps=24,select=' + select + ',scale=135:240,tile=8x' + rows.length + ':padding=2:margin=2';
  ffmpeg(['-y', '-i', path.resolve(file), '-an', '-vf', filter, '-frames:v', '1', '-update', '1', path.resolve(out)], false);
  return true;
}

function planReport(rep, plan) {
  const m = flow.matchCuts(rep, plans.cutTimes(plan));
  const lines = ['PLAN MATCH: ' + (m.rows.length - m.missing.length) + ' of ' + m.rows.length + ' planned cuts found' + (m.extra.length ? ', ' + m.extra.length + ' cut(s) the plan does not have' : '')];
  for (const r of m.rows) lines.push('  planned ' + String(r.planned + 's').padStart(6) + '   ' + (r.found ? 'found at ' + r.found.t + 's (' + r.found.label + ')' : 'MISSING: the shot change did not happen'));
  for (const c of m.extra) lines.push('  extra   ' + String(c.t + 's').padStart(6) + '   ' + c.label);
  return { match: m, text: lines.join('\n') };
}

function showFlow(feat, args, file) {
  const rep = flow.analyze(feat);
  const plan = args.plan ? readJson(args.plan, 'plan') : null;
  if (plan) {
    const shape = plans.checkShape(plan);
    if (shape.length) throw new UsageError('The plan given with --plan is not valid: ' + shape[0]);
  }
  const pr = plan ? planReport(rep, plan) : null;
  let sheet = null;
  if (args.sheet) {
    if (!file) throw new UsageError('--sheet needs the video file, so it only works with check.');
    sheet = contactSheet(file, rep, args.sheet) ? args.sheet : null;
  }
  if (args.json) console.log(JSON.stringify({ report: rep, plan: pr ? pr.match : null, sheet }, null, 1));
  else {
    console.log(flow.format(rep));
    if (pr) console.log(pr.text);
    if (args.sheet) console.log(sheet ? 'Contact sheet: ' + sheet + '  (one row per cut: four frames before, four after)' : 'No cuts found, so no contact sheet was written.');
    console.log('\nThis measures movement, rhythm and flashes. It cannot tell whether the movement after a cut\nis the same movement as before it, so look at the frames around each cut as well.');
  }
  return rep.verdict === 'PASS' ? 0 : 1;
}

function main(argv) {
  const cmd = argv[0], args = parseArgs(argv.slice(1));
  if (!cmd || cmd === 'help' || cmd === '--help' || cmd === '-h') { console.log(USAGE); return 0; }
  const file = args._[0];
  if (!['lint', 'build', 'check', 'check-features'].includes(cmd)) throw new UsageError('Unknown command "' + cmd + '".');
  if (!file) throw new UsageError('Give a file to ' + cmd + '.');

  if (cmd === 'lint' || cmd === 'build') {
    const plan = readJson(file, 'plan');
    const previous = args.after ? readJson(args.after, 'plan') : undefined;
    const res = plans.lint(plan, { previous });
    if (cmd === 'lint') {
      if (args.json) console.log(JSON.stringify({ ok: res.ok, errors: res.errors, warnings: res.warnings, cuts: res.cuts, budget: res.budget, chars: res.chars }, null, 1));
      else console.log(plans.format(res));
      return res.ok ? 0 : 1;
    }
    if (!res.ok) {
      console.error(plans.format(res));
      console.error('\nNot built: fix the FAIL lines first.');
      return 1;
    }
    if (args.out) { fs.writeFileSync(args.out, res.message, 'utf8'); console.error(plans.format(res)); console.error('Written to ' + args.out); }
    else console.log(res.message);
    return 0;
  }

  if (cmd === 'check') {
    const feat = scanFile(file);
    if (args.save) fs.writeFileSync(args.save, JSON.stringify(flow.packFeatures(feat)), 'utf8');
    return showFlow(feat, args, file);
  }
  return showFlow(flow.unpackFeatures(readJson(file, 'scan')), args, null);
}

try {
  process.exitCode = main(process.argv.slice(2));
} catch (e) {
  if (!(e instanceof UsageError)) throw e;
  console.error('fightflow: ' + e.message + '\n\n' + USAGE);
  process.exitCode = 2;
}

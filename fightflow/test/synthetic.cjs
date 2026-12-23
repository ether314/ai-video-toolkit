// Synthetic clips for the flow checker: built frame by frame, so the right answer is known.
'use strict';
const flow = require('../lib/flow.cjs');

function rng(seed) {
  let a = Math.imul(seed, 2654435761) >>> 0;
  return () => {
    a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// A scene: a two-color backdrop, three large shapes that stay put, and eight discs that cross the frame.
function scene(seed) {
  const r = rng(seed), color = () => [40 + r() * 200, 40 + r() * 200, 40 + r() * 200];
  // Movers alternate near-white and near-black so they stand out from any backdrop.
  const mover = i => { const a = r() * 6.28, v = i % 2 ? 235 : 15; return { x: r() * 36, y: r() * 64, rad: 6 + r() * 4, vx: Math.cos(a), vy: Math.sin(a), c: [v, v + (r() - 0.5) * 20, v + (r() - 0.5) * 20] }; };
  return {
    top: color(), bottom: color(), angle: r() * 6.28,
    fixed: Array.from({ length: 3 }, () => ({ x: r() * 36, y: r() * 64, rad: 10 + r() * 9, c: color() })),
    movers: Array.from({ length: 8 }, (_, i) => mover(i)),
  };
}

// Discs leave one edge and come back on the other, wrapping only while fully out of sight.
const wrap = (v, size) => ((v + 14) % (size + 28) + (size + 28)) % (size + 28) - 14;

function picture(sc, phase) {
  const px = new Uint8Array(36 * 64 * 3);
  const pos = sc.fixed.concat(sc.movers.map(d => ({ x: wrap(d.x + d.vx * phase, 36), y: wrap(d.y + d.vy * phase, 64), rad: d.rad, c: d.c })));
  for (let y = 0; y < 64; y++) {
    for (let x = 0; x < 36; x++) {
      const t = Math.max(0, Math.min(1, 0.5 + ((x - 18) * Math.cos(sc.angle) + (y - 32) * Math.sin(sc.angle)) / 74));
      let c = [sc.top[0] + (sc.bottom[0] - sc.top[0]) * t, sc.top[1] + (sc.bottom[1] - sc.top[1]) * t, sc.top[2] + (sc.bottom[2] - sc.top[2]) * t];
      for (const d of pos) if (Math.hypot(x - d.x, y - d.y) < d.rad) c = d.c;
      const i = (y * 36 + x) * 3;
      px[i] = c[0]; px[i + 1] = c[1]; px[i + 2] = c[2];
    }
  }
  return px;
}

/*
 * shots: [{ seed, frames, speed, still, twos }]
 *   speed  how far the discs move per drawing (1 is a brisk drift)
 *   still  [[from, to], ...] frame ranges inside the shot where nothing moves
 *   twos   hold every drawing for two frames, as hand-drawn animation does
 *   contrast  [[from, to, start, end], ...] frame ranges where the picture is flattened toward one
 *             color; 1 is the full picture, 0.02 is a featureless field
 * white: optional { shotIndex: frames } of blank white frames placed after that shot
 */
// Contrast at frame k of a shot: 1 is the full picture, 0 a flat field of the scene's middle color.
function contrastAt(sh, k) {
  for (const r of sh.contrast || []) if (k >= r[0] && k <= r[1]) return r[2] + (r[3] - r[2]) * (r[1] === r[0] ? 0 : (k - r[0]) / (r[1] - r[0]));
  return 1;
}
function flatten(px, sc, amount) {
  if (amount === 1) return px;
  const flat = [0, 1, 2].map(c => (sc.top[c] + sc.bottom[c]) / 2);
  for (let i = 0; i < px.length; i += 3) for (let c = 0; c < 3; c++) px[i + c] = flat[c] + (px[i + c] - flat[c]) * amount;
  return px;
}

// The clip as raw 36x64 RGB frames.
function rawFrames(shots, white) {
  const out = [];
  shots.forEach((sh, i) => {
    const sc = scene(sh.seed);
    let phase = 0;
    for (let k = 0; k < sh.frames; k++) {
      const stopped = (sh.still || []).some(r => k >= r[0] && k <= r[1]);
      if (!stopped && (!sh.twos || k % 2 === 0)) phase += sh.speed * 3;
      out.push(flatten(picture(sc, phase), sc, contrastAt(sh, k)));
    }
    for (let k = 0; k < ((white && white[i]) || 0); k++) out.push(new Uint8Array(36 * 64 * 3).fill(255));
  });
  return out;
}

// The clip as the checker measures it.
function clip(shots, white) {
  const frames = [];
  for (const px of rawFrames(shots, white)) frames.push(flow.frameStats(px, 3, frames.length ? frames[frames.length - 1] : null));
  return flow.finishFeatures(frames, 24);
}

const specs = {
  // Varied shot lengths, every cut in the middle of movement.
  good: [[
    { seed: 11, frames: 52, speed: 1 }, { seed: 12, frames: 30, speed: 1.3 }, { seed: 13, frames: 66, speed: 0.9 },
    { seed: 14, frames: 26, speed: 1.4 }, { seed: 15, frames: 44, speed: 1.1 }, { seed: 16, frames: 70, speed: 1 },
  ]],
  // The same, drawn on twos.
  goodOnTwos: [[
    { seed: 11, frames: 52, speed: 1.3, twos: true }, { seed: 12, frames: 30, speed: 1.5, twos: true }, { seed: 13, frames: 66, speed: 1.2, twos: true },
    { seed: 14, frames: 26, speed: 1.6, twos: true }, { seed: 15, frames: 44, speed: 1.4, twos: true }, { seed: 16, frames: 70, speed: 1.3, twos: true },
  ]],
  // Five equal three-second shots, each coming to rest before its cut and starting from rest after it.
  vignettes: [[
    { seed: 21, frames: 72, speed: 1, still: [[50, 71]] }, { seed: 22, frames: 72, speed: 1, still: [[0, 9], [50, 71]] },
    { seed: 23, frames: 72, speed: 1, still: [[0, 9], [50, 71]] }, { seed: 24, frames: 72, speed: 1, still: [[0, 9], [50, 71]] },
    { seed: 25, frames: 72, speed: 1, still: [[0, 9]] },
  ]],
  // Good cutting, but two of the cuts are hidden behind white frames.
  flashCuts: [[
    { seed: 31, frames: 52, speed: 1 }, { seed: 32, frames: 30, speed: 1.3 }, { seed: 33, frames: 66, speed: 0.9 },
    { seed: 34, frames: 26, speed: 1.4 }, { seed: 35, frames: 44, speed: 1.1 },
  ], { 0: 4, 2: 5 }],
  // Good cutting, but the second shot stops dead for a second and a half.
  hold: [[
    { seed: 41, frames: 40, speed: 1 }, { seed: 42, frames: 90, speed: 1.2, still: [[30, 66]] },
    { seed: 43, frames: 34, speed: 1 }, { seed: 44, frames: 56, speed: 1.1 },
  ]],
  // A fade to white at the very end.
  endsWhite: [[
    { seed: 51, frames: 50, speed: 1 }, { seed: 52, frames: 34, speed: 1.2 }, { seed: 53, frames: 60, speed: 1 },
  ], { 2: 10 }],
  // A hard cut into a featureless colored field that lasts to the end: fog, a plain sky.
  flatEnding: [[
    { seed: 61, frames: 48, speed: 1 }, { seed: 62, frames: 36, speed: 1.2 }, { seed: 63, frames: 60, speed: 1, contrast: [[0, 59, 0.02, 0.02]] },
  ]],
  // The middle shot fades to a featureless field and back again. Same shot throughout: two cuts, not four.
  fadeThroughFlat: [[
    { seed: 71, frames: 60, speed: 1 },
    { seed: 72, frames: 96, speed: 1, contrast: [[30, 45, 1, 0.02], [46, 60, 0.02, 0.02], [61, 76, 0.02, 1]] },
    { seed: 73, frames: 48, speed: 1 },
  ]],
  // The last shot is so hazy that its contrast drifts in and out of what can be compared.
  hazyEnding: [[
    { seed: 81, frames: 48, speed: 1 }, { seed: 82, frames: 36, speed: 1.2 },
    { seed: 83, frames: 72, speed: 1, contrast: [[0, 23, 0.2, 0.06], [24, 47, 0.06, 0.03], [48, 71, 0.03, 0.08]] },
  ]],
};

const cases = {}, raw = {};
for (const name of Object.keys(specs)) {
  cases[name] = () => clip(...specs[name]);
  raw[name] = () => rawFrames(...specs[name]);
}

module.exports = { scene, picture, clip, rawFrames, cases, raw };

if (require.main === module) {
  for (const name of Object.keys(cases)) {
    const feat = cases[name]();
    console.log('--- ' + name + '  runs: ' + JSON.stringify(feat.runs.map(r => [r.a, r.b, r.r])));
    console.log(flow.format(flow.analyze(feat)));
  }
}

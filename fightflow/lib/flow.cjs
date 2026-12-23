/*
 * fightflow / flow.cjs - does a rendered clip cut like one continuous scene?
 * Runs in Node (require) and pasted into a browser page (defines globalThis.fightflow).
 *
 * Every frame is shrunk to 36x64 and described by four numbers:
 *   l  mean brightness (0-255)          s  mean saturation (0-255)
 *   m  motion: mean brightness change from the previous frame
 *   z  likeness to the previous frame: 100 same picture, 0 unrelated, 255 blank frame
 * A "break" is a frame unlike the one before it (z under 30). Breaks a few frames
 * apart form one run. A run is a cut when the scene after it is unlike the scene
 * before it (r, the likeness of the two, under 55). Animation drawn "on twos"
 * and fast action both produce breaks inside a shot, which is why the scenes on
 * either side are compared and a single low z is not trusted on its own.
 *
 * A frame with almost no contrast (fog, a plain sky, a white-out) cannot be compared
 * with anything, so it is marked blank. Blank frames where nothing visibly jumps are
 * haze, not a cut, and blank frames that run to the end of the clip are a blank ending.
 */
(function (root, factory) {
  const api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  else root.fightflow = api;
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';
  const VERSION = '1.1.0';
  const W = 36, H = 64, N_PX = W * H, GC = 4, GR = 8, G = GC * GR;

  // Fixed at scan time: changing these means scanning the clip again.
  const SCAN = { breakZ: 30, dipZ: 70, dip: 20, gap: 4, win: 5, linkSec: 1, blankSd: 3 };

  // Applied when judging: these can be changed per call to analyze().
  const DEFAULTS = {
    sameScene: 55,                              // scenes less alike than this are different shots
    dip: 20, sameShot: 80,                      // a lone break this far below every neighbor is a cut even between look-alike shots, unless the layout is the same
    minShot: 0.6,                               // cuts closer than this (s) are one transition with an insert between
    win: 8,                                     // frames measured on each side of a cut
    stillShare: 0.45, stillMin: 6, stillMax: 10, // a side is "still" below this share of the clip's typical motion
    holdShare: 0.3, holdMin: 4, holdMax: 6,     // a hold is motion below this...
    holdSec: 0.75,                              // ...for at least this long
    holdFailSec: 1.0, holdFailShare: 0.12,
    metroRun: 4, metroSpread: 1.2, metroMinSec: 2.0, // this many shots in a row of the same length, 2s or longer
    coldShare: 1 / 3,                           // share of cuts allowed to land on a still picture
    flashPer10s: 3,
    hazeMotion: 5, hazeLuma: 8,                 // blank frames that change less than this, frame to frame and in brightness, are haze
    blankTail: 3,                               // this many blank frames at the very end are a blank ending
  };

  // How far frame f's likeness falls below the frames around it that also changed (held drawings are left out).
  function dipBelow(z, m, f) {
    let low = 100, count = 0;
    for (let g = Math.max(1, f - 8); g <= Math.min(z.length - 1, f + 8); g++) {
      if (g === f || m[g] < 1 || z[g] === 255) continue;
      count++;
      if (z[g] < low) low = z[g];
    }
    return (count < 3 ? 100 : low) - z[f];
  }

  // A break: a frame unlike the one before it, or one that cannot be compared at all.
  function isBreak(z, m, f) {
    return z[f] === 255 || z[f] < SCAN.breakZ || (z[f] < SCAN.dipZ && dipBelow(z, m, f) >= SCAN.dip);
  }

  function frameStats(px, stride, prev) {
    const luma = new Float32Array(N_PX), grid = new Float32Array(G), hist = new Float32Array(64);
    let sl = 0, sq = 0, ss = 0, sm = 0;
    for (let y = 0, j = 0, i = 0; y < H; y++) {
      for (let x = 0; x < W; x++, j++, i += stride) {
        const r = px[i], g = px[i + 1], b = px[i + 2];
        const v = 0.299 * r + 0.587 * g + 0.114 * b;
        luma[j] = v; sl += v; sq += v * v;
        ss += Math.max(r, g, b) - Math.min(r, g, b);
        grid[(y >> 3) * GC + ((x / 9) | 0)] += v / 72;
        hist[((r >> 6) << 4) | ((g >> 6) << 2) | (b >> 6)] += 1 / N_PX;
        if (prev) sm += Math.abs(v - prev.luma[j]);
      }
    }
    const mean = sl / N_PX;
    return { l: mean, s: ss / N_PX, m: prev ? sm / N_PX : 0, sd: Math.sqrt(Math.max(0, sq / N_PX - mean * mean)), luma, grid, hist };
  }

  // Likeness of two frames, -1..1, ignoring overall brightness and contrast. null if either is blank.
  function likeness(A, B) {
    if (A.sd < SCAN.blankSd || B.sd < SCAN.blankSd) return null;
    let sum = 0;
    for (let k = 0; k < N_PX; k++) sum += (A.luma[k] - A.l) * (B.luma[k] - B.l);
    return sum / N_PX / (A.sd * B.sd);
  }

  function histDist(a, b) {
    let d = 0;
    for (let i = 0; i < 64; i++) d += Math.abs(a[i] - b[i]);
    return 50 * d;
  }

  // The typical layout of frames a..b: a 4x8 grid of brightness, median per cell.
  function gridMedian(frames, a, b) {
    const out = new Float32Array(G), tmp = [];
    for (let k = 0; k < G; k++) {
      tmp.length = 0;
      for (let f = a; f <= b; f++) tmp.push(frames[f].grid[k]);
      tmp.sort((x, y) => x - y);
      const h = tmp.length >> 1;
      out[k] = tmp.length % 2 ? tmp[h] : (tmp[h - 1] + tmp[h]) / 2;
    }
    return out;
  }

  function gridLikeness(A, B) {
    let ma = 0, mb = 0;
    for (let k = 0; k < G; k++) { ma += A[k] / G; mb += B[k] / G; }
    let sa = 0, sb = 0, sab = 0;
    for (let k = 0; k < G; k++) { sa += (A[k] - ma) * (A[k] - ma); sb += (B[k] - mb) * (B[k] - mb); sab += (A[k] - ma) * (B[k] - mb); }
    const sda = Math.sqrt(sa / G), sdb = Math.sqrt(sb / G);
    return sda < 2 || sdb < 2 ? null : sab / G / (sda * sdb);
  }

  // Turn scanned frames into the compact features analyze() needs.
  function finishFeatures(frames, fps) {
    const n = frames.length, l = [], s = [], m = [], z = [], c = [];
    for (let f = 0; f < n; f++) {
      l.push(Math.round(frames[f].l)); s.push(Math.round(frames[f].s)); m.push(Math.round(frames[f].m));
      if (!f) { z.push(100); c.push(0); continue; }
      const v = likeness(frames[f], frames[f - 1]);
      z.push(v === null ? 255 : Math.round(100 * Math.max(0, v)));
      c.push(histDist(frames[f].hist, frames[f - 1].hist));
    }
    const runs = [];
    for (let f = 1; f < n; f++) {
      if (!isBreak(z, m, f)) continue;
      const last = runs[runs.length - 1];
      if (last && f - last.b <= SCAN.gap) { last.b = f; last.k.push(f); } else runs.push({ a: f, b: f, k: [f] });
    }
    // Likeness of the scene before frame a and the scene from frame b on, 0-100 (can be negative), or null.
    const bridge = (a, b) => {
      const a0 = Math.max(0, a - SCAN.win), b1 = Math.min(n - 1, b + SCAN.win - 1);
      if (a - a0 < 2 || b1 - b < 1) return null;
      const v = gridLikeness(gridMedian(frames, a0, a - 1), gridMedian(frames, b, b1));
      return v === null ? null : Math.round(100 * v);
    };
    for (const R of runs) {
      R.r = bridge(R.a, R.b);
      let at = R.k[0];
      for (const f of R.k) if (c[f] > c[at]) at = f;   // the frame where the colors change most
      R.at = at; R.n = R.k.length; delete R.k;
      R.iso = R.n === 1 && z[R.a] !== 255 ? dipBelow(z, m, R.a) : 0;   // a lone break far below its neighbors
    }
    const links = [];
    for (let i = 0; i < runs.length; i++) {
      for (let j = i + 1; j < runs.length && runs[j].a - runs[i].b <= fps * SCAN.linkSec; j++) links.push([i, j, bridge(runs[i].a, runs[j].b)]);
    }
    return { v: VERSION, fps, n, l, s, m, z, runs, links };
  }

  // Flash frames: white, black or colorless frames, and one-frame brightness spikes.
  function detectFlashes(l, s) {
    const n = l.length, flag = new Uint8Array(n);
    for (let f = 0; f < n; f++) {
      if (s[f] <= 7 || l[f] >= 235 || l[f] <= 8) { flag[f] = 1; continue; }
      if (f > 0 && f < n - 1) {
        const up = l[f] - l[f - 1], down = l[f] - l[f + 1];
        if (Math.abs(up) >= 45 && Math.abs(down) >= 45 && up * down > 0) flag[f] = 1;
      }
    }
    const merged = [];
    for (let f = 0, a = -1; f <= n; f++) {
      if (f < n && flag[f]) { if (a < 0) a = f; continue; }
      if (a < 0) continue;
      const last = merged[merged.length - 1];
      if (last && a - last.b - 1 <= 2) last.b = f - 1; else merged.push({ a, b: f - 1 });
      a = -1;
    }
    const events = [];
    flag.fill(0);
    for (const e of merged) {
      let sum = 0;
      for (let f = e.a; f <= e.b; f++) sum += l[f];
      const len = e.b - e.a + 1, mean = sum / len;
      const kind = mean >= 200 ? 'white' : mean <= 30 ? 'black' : 'flash';
      if (len > 16 && kind === 'flash') continue;   // a colorless shot, not a flash
      for (let f = e.a; f <= e.b; f++) flag[f] = 1;
      events.push({ a: e.a, b: e.b, kind });
    }
    return { flag, events };
  }

  // Strobing: brightness swinging back and forth on consecutive frames.
  function detectStrobes(l) {
    const out = [];
    let run = 0, start = 0;
    for (let f = 2; f <= l.length; f++) {
      const d1 = f < l.length ? l[f] - l[f - 1] : 0, d0 = l[f - 1] - l[f - 2];
      if (Math.abs(d1) >= 15 && Math.abs(d0) >= 15 && d1 * d0 < 0) { if (!run) start = f - 2; run++; }
      else { if (run >= 5) out.push({ a: start, b: f - 1 }); run = 0; }
    }
    return out;
  }

  function pct(arr, q) {
    const a = arr.slice().sort((x, y) => x - y);
    return a.length ? a[Math.min(a.length - 1, Math.floor(q * a.length))] : 0;
  }

  function analyze(feat, opts) {
    const T = Object.assign({}, DEFAULTS, opts || {});
    const { fps, n, l, s, m, z } = feat, runs = feat.runs || [];
    const r1 = x => Math.round(x * 10) / 10, r2 = x => Math.round(x * 100) / 100;
    const clamp = (x, lo, hi) => Math.max(lo, Math.min(hi, x));
    const fl = detectFlashes(l, s);
    const link = new Map((feat.links || []).map(x => [x[0] + ':' + x[1], x[2]]));

    // Blank frames that run to the end of the clip are a blank ending: not a shot, and not a cut into one.
    // Only frames too flat to compare count. A very bright or very dark last shot that still shows a
    // picture stays a shot, and only draws the warning.
    let tail = n;
    while (tail > 1 && z[tail - 1] === 255) tail--;
    const blankFrom = n - tail >= T.blankTail ? tail : n;
    const endEvent = fl.events.find(e => e.b === n - 1 && e.kind !== 'flash');

    // Haze: a run made only of frames too flat to compare, in which nothing visibly jumps. It is the
    // same picture drifting in and out of what can be measured, whatever the scenes on either side look like.
    const haze = R => {
      for (let f = R.a; f <= R.b; f++) {
        if (m[f] > T.hazeMotion || Math.abs(l[f] - l[R.a - 1]) > T.hazeLuma) return false;
        if (z[f] !== 255 && isBreak(z, m, f)) return false;
      }
      return true;
    };

    // 1. Runs that separate two different scenes.
    const B = [];
    runs.forEach((R, i) => {
      if (R.a >= blankFrom || haze(R)) return;
      const otherScene = R.r !== null && R.r !== undefined && R.r < T.sameScene;
      const loneDip = R.n === 1 && R.iso >= T.dip && (R.r === null || R.r === undefined || R.r < T.sameShot);   // one clean jump
      if (!otherScene && !loneDip) return;
      let hidden = false;
      for (let f = R.a; f <= R.b; f++) if (fl.flag[f] || z[f] === 255) hidden = true;
      B.push({ i, a: R.a, b: R.b, at: R.at, hidden });
    });

    // 2. Boundaries closer than minShot are one transition with an insert between them.
    const minF = T.minShot * fps, cuts = [], inserts = [];
    for (let k = 0; k < B.length;) {
      let j = k;
      while (j + 1 < B.length && B[j + 1].at - B[j].at < minF) j++;
      if (j === k) cuts.push({ f: B[k].at, from: B[k].at, to: Math.max(B[k].b, B[k].at), hidden: B[k].hidden, insert: false });
      else {
        const r = link.get(B[k].i + ':' + B[j].i);
        if (r === null || r === undefined || r < T.sameScene) cuts.push({ f: B[j].at, from: B[k].at, to: Math.max(B[j].b, B[j].at), hidden: true, insert: true });
        else inserts.push({ start: r2(B[k].at / fps), secs: r2((B[j].b - B[k].at + 1) / fps) });
      }
      k = j + 1;
    }

    // 3. Motion on each side of every cut, leaving out flash frames and the cut frames themselves.
    const cutAt = new Uint8Array(n);
    B.forEach(x => { cutAt[x.at] = 1; });
    const ok = f => f >= 1 && f < n && !fl.flag[f] && !fl.flag[f - 1] && z[f] !== 255 && !cutAt[f];
    // The clip's own action level: the upper quartile of motion, averaged over the same span that is
    // measured beside a cut, so held drawings (animation on twos) count the same way in both.
    const spans = [];
    for (let f = 1; f + T.win <= n; f++) {
      let sum = 0, k = 0;
      for (let g = f; g < f + T.win; g++) if (ok(g)) { sum += m[g]; k++; }
      if (k >= T.win / 2) spans.push(sum / k);
    }
    const ref = r1(pct(spans, 0.75));
    const stillT = clamp(T.stillShare * ref, T.stillMin, T.stillMax), holdT = clamp(T.holdShare * ref, T.holdMin, T.holdMax);
    const side = (start, dir) => {
      let sum = 0, k = 0;
      for (let f = start, steps = 0; f >= 1 && f < n && k < T.win && steps < T.win * 3; f += dir, steps++) {
        if (!ok(f)) continue;
        sum += m[f]; k++;
      }
      return k ? sum / k : 0;
    };
    for (const c of cuts) {
      c.t = r2(c.f / fps);
      c.before = r1(side(c.from - 1, -1));
      c.after = r1(side(c.to + 1, 1));
      c.stillBefore = c.before < stillT;
      c.stillAfter = c.after < stillT;
      c.label = c.hidden ? 'flash' : (c.stillBefore || c.stillAfter) ? 'cold' : 'on-action';
    }

    // 4. Shots. An insert belongs to neither neighbor, and a blank ending is not part of the last shot.
    const shots = [];
    let start = 0;
    for (const c of cuts) { shots.push({ a: start, b: c.from - 1 }); start = c.f; }
    shots.push({ a: start, b: Math.max(start, blankFrom - 1) });
    shots.forEach(sh => { sh.start = r2(sh.a / fps); sh.secs = r2((sh.b - sh.a + 1) / fps); });

    // 5. Holds: the picture nearly stops inside a shot. The last shot may settle.
    const holds = [], holdLen = Math.round(T.holdSec * fps);
    const smooth = (f, sh) => {
      let sum = 0, k = 0;
      for (let g = Math.max(sh.a + 1, f - 2); g <= Math.min(sh.b, f + 3); g++) { if (fl.flag[g]) continue; sum += m[g]; k++; }
      return k ? sum / k : Infinity;
    };
    for (let i = 0; i < shots.length - 1; i++) {
      const sh = shots[i];
      let a = -1;
      for (let f = sh.a + 1; f <= sh.b + 1; f++) {
        const low = f <= sh.b && smooth(f, sh) < holdT;
        if (low) { if (a < 0) a = f; } else if (a >= 0) { if (f - a >= holdLen) holds.push({ start: r2(a / fps), secs: r2((f - a) / fps), shot: i + 1 }); a = -1; }
      }
    }

    // 6. Rhythm: several shots in a row of the same length. Quick shots may repeat; slow ones may not.
    let metro = null;
    for (let i = 0; i + T.metroRun <= shots.length; i++) {
      let j = i, lo = shots[i].secs, hi = lo, sum = lo;
      while (j + 1 < shots.length) {
        const v = shots[j + 1].secs, nlo = Math.min(lo, v), nhi = Math.max(hi, v);
        if (nhi / nlo > T.metroSpread) break;
        lo = nlo; hi = nhi; sum += v; j++;
      }
      const count = j - i + 1;
      if (count >= T.metroRun && sum / count >= T.metroMinSec && (!metro || count > metro.count)) metro = { from: i + 1, count, lo, hi };
    }

    const strobes = detectStrobes(l).map(e => ({ start: r2(e.a / fps), secs: r2((e.b - e.a + 1) / fps) }));
    const duration = n / fps;
    const midFlashes = fl.events.filter(e => e.a > 0 && e.b < n - 1);
    const blankEnd = blankFrom < n ? { start: r2(blankFrom / fps), secs: r2((n - blankFrom) / fps) } : null;
    const real = cuts.filter(c => !c.hidden), cold = real.filter(c => c.label === 'cold'), hidden = cuts.filter(c => c.hidden);
    const holdTotal = holds.reduce((t, h) => t + h.secs, 0);
    const times = list => list.map(c => c.t + 's').join(', ');

    const problems = [], warnings = [];
    if (real.length >= 2 && cold.length / real.length > T.coldShare) problems.push({ id: 'cold-cuts', text: cold.length + ' of ' + real.length + ' cuts land on a picture that has stopped moving (limit: one in three). At ' + times(cold) + '.' });
    else if (cold.length) warnings.push({ id: 'cold-cuts', text: cold.length + ' of ' + real.length + ' cuts land on a picture that has stopped moving, at ' + times(cold) + '.' });
    if (metro) problems.push({ id: 'metronome', text: metro.count + ' shots in a row run ' + metro.lo + '-' + metro.hi + 's each, starting at shot ' + metro.from + '. A fight needs short and long shots mixed.' });
    const holdList = holds.map(h => h.start + 's for ' + h.secs + 's').join(', ');
    if (holds.some(h => h.secs >= T.holdFailSec) || holdTotal > T.holdFailShare * duration) problems.push({ id: 'holds', text: 'The picture nearly stops inside a shot for ' + r1(holdTotal) + 's in total: ' + holdList + '.' });
    else if (holds.length) warnings.push({ id: 'holds', text: 'Short holds at ' + holdList + '.' });
    if (hidden.length) warnings.push({ id: 'flash-cuts', text: hidden.length + ' cut(s) hidden behind a flash, blank frames or an impact insert, at ' + times(hidden) + '.' });
    if (midFlashes.length > T.flashPer10s * duration / 10) warnings.push({ id: 'flashes', text: midFlashes.length + ' flashes in ' + r1(duration) + 's.' });
    if (strobes.length) warnings.push({ id: 'strobe', text: 'Brightness flickers frame to frame at ' + strobes.map(e => e.start + 's for ' + e.secs + 's').join(', ') + '.' });
    if (blankEnd) warnings.push({ id: 'ends-blank', text: 'The last ' + blankEnd.secs + 's are blank or featureless frames, so an extension would have no picture to continue from.' });
    else if (endEvent) warnings.push({ id: 'ends-blank', text: 'The clip ends on nearly white or black frames, so an extension would have little picture to continue from.' });

    return {
      verdict: problems.length ? 'FAIL' : 'PASS', duration: r2(duration), frames: n,
      typicalMotion: ref, stillBelow: r1(stillT), holdBelow: r1(holdT),
      shots: shots.map(sh => ({ start: sh.start, secs: sh.secs })),
      cuts: cuts.map(c => ({ t: c.t, label: c.label, before: c.before, after: c.after, stillBefore: c.stillBefore, stillAfter: c.stillAfter, insert: c.insert, from: r2(c.from / fps) })),
      holds, inserts, strobes, blankEnd,
      flashes: fl.events.map(e => ({ start: r2(e.a / fps), frames: e.b - e.a + 1, kind: e.kind })),
      problems, warnings,
    };
  }

  function format(rep) {
    const out = [];
    out.push('FLOW CHECK: ' + rep.verdict + '  (' + rep.duration + 's, ' + rep.shots.length + ' shots, typical motion ' + rep.typicalMotion + ', still below ' + rep.stillBelow + ')');
    out.push('shots (s): ' + rep.shots.map(x => x.secs).join('  ') + (rep.blankEnd ? '  then ' + rep.blankEnd.secs + ' blank' : ''));
    for (const c of rep.cuts) {
      const why = c.label === 'flash' ? (c.insert ? 'through an insert that starts at ' + c.from + 's' : 'hidden behind a flash or blank frames')
        : c.label === 'cold' ? (c.stillBefore && c.stillAfter ? 'stopped on both sides' : c.stillBefore ? 'stopped before the cut' : 'opens on a still picture')
        : 'motion on both sides';
      out.push('  cut ' + String(c.t).padStart(6) + 's  ' + c.label.padEnd(9) + ' motion before ' + String(c.before).padStart(5) + '  after ' + String(c.after).padStart(5) + '  (' + why + ')');
    }
    for (const x of rep.problems) out.push('FAIL ' + x.id + ': ' + x.text);
    for (const x of rep.warnings) out.push('warn ' + x.id + ': ' + x.text);
    return out.join('\n');
  }

  // Compare the cuts a plan asked for (times in seconds) with the cuts the render has.
  function matchCuts(rep, planned, tol) {
    const lim = tol === undefined ? 0.6 : tol, used = new Set();
    const rows = planned.map(t => {
      let best = -1;
      rep.cuts.forEach((c, i) => { if (!used.has(i) && Math.abs(c.t - t) <= lim && (best < 0 || Math.abs(c.t - t) < Math.abs(rep.cuts[best].t - t))) best = i; });
      if (best >= 0) used.add(best);
      return { planned: t, found: best >= 0 ? rep.cuts[best] : null };
    });
    return { rows, missing: rows.filter(x => !x.found).map(x => x.planned), extra: rep.cuts.filter((c, i) => !used.has(i)) };
  }

  // Features as short text rows (24 values per row, two hex digits each, with a check value).
  const PACKED = ['l', 's', 'm', 'z'];
  function rowCheck(vals) {
    let sum = 0;
    for (let i = 0; i < vals.length; i++) sum += (i + 1) * vals[i];
    return (sum % 4093).toString(16).padStart(3, '0');
  }
  function packFeatures(feat) {
    const rows = {};
    for (const key of PACKED) {
      rows[key] = [];
      for (let a = 0; a < feat.n; a += 24) {
        const vals = feat[key].slice(a, a + 24).map(v => Math.max(0, Math.min(255, v)));
        rows[key].push(vals.map(v => v.toString(16).padStart(2, '0')).join('') + ':' + rowCheck(vals));
      }
    }
    return { v: feat.v, fps: feat.fps, n: feat.n, runs: feat.runs.map(r => [r.a, r.b, r.at, r.r, r.n, r.iso]), links: feat.links, rows };
  }
  function unpackFeatures(p) {
    const feat = { v: p.v, fps: p.fps, n: p.n, runs: p.runs.map(r => ({ a: r[0], b: r[1], at: r[2], r: r[3], n: r[4], iso: r[5] })), links: p.links };
    for (const key of PACKED) {
      feat[key] = [];
      p.rows[key].forEach((row, i) => {
        const parts = row.split(':'), vals = [];
        for (let k = 0; k < parts[0].length; k += 2) vals.push(parseInt(parts[0].slice(k, k + 2), 16));
        if (vals.some(Number.isNaN) || rowCheck(vals) !== parts[1]) throw new Error('feature row ' + key + '[' + i + '] is damaged');
        for (const v of vals) feat[key].push(v);
      });
      if (feat[key].length !== p.n) throw new Error('feature ' + key + ' has ' + feat[key].length + ' values, expected ' + p.n);
    }
    return feat;
  }

  // Browser only: read every frame of a <video> element. Call again with the
  // frames so far to continue a long clip in pieces.
  async function scanVideo(video, opts) {
    const o = opts || {}, fps = o.fps || 24;
    const total = Math.floor(video.duration * fps + 0.01);
    const frames = o.frames || [];
    const to = Math.min(o.to === undefined ? total : o.to, total);
    const canvas = document.createElement('canvas');
    canvas.width = W; canvas.height = H;
    const g = canvas.getContext('2d', { willReadFrequently: true });
    g.imageSmoothingEnabled = true; g.imageSmoothingQuality = 'high';
    const seek = t => new Promise(res => {
      let done = false;
      const fin = good => { if (done) return; done = true; video.removeEventListener('seeked', on); res(good); };
      const on = () => fin(true);
      video.addEventListener('seeked', on);
      video.currentTime = t;
      setTimeout(() => fin(false), 2500);
    });
    let missed = 0;
    for (let f = frames.length; f < to; f++) {
      if (!(await seek((f + 0.5) / fps))) missed++;
      g.drawImage(video, 0, 0, W, H);
      frames.push(frameStats(g.getImageData(0, 0, W, H).data, 4, f ? frames[f - 1] : null));
    }
    return { frames, fps, total, missed, done: frames.length >= total };
  }

  return { VERSION, W, H, SCAN, DEFAULTS, frameStats, likeness, finishFeatures, detectFlashes, detectStrobes, analyze, format, matchCuts, packFeatures, unpackFeatures, scanVideo };
});

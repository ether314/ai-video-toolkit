// fightflow: fight-plan linter and prompt builder.
//
// A fight is written as a plan: shots made of beats, where every cut is carried by a movement
// that starts before the cut and lands after it. lint() refuses the structures that produced
// cuts which did not flow; build() turns a clean plan into the message to paste into Muse.
//
// Where the numbers come from:
//   Meta's Muse Video 2 docs: 4-30 whole seconds, at most about 16 shots a request, very quick
//     early cuts tend to be skipped, long single takes can drop or reorder shots, positive phrasing.
//   Observed in the Muse app: its video tool rejects messages over 4,000 characters.
//   Judgment, to be tuned as renders come in: the seconds each beat needs, the rhythm limits,
//     the flash budget.
'use strict';

const VERSION = '1.0.0';

const FRAMES = ['extreme-wide', 'wide', 'full', 'medium', 'close', 'extreme-close'];
const HOWS = ['hit', 'block', 'dodge', 'clash'];
const FLASH_KINDS = ['impact', 'white', 'black'];
const ASPECTS = { '9:16': 'vertical 9:16', '16:9': 'widescreen 16:9', '1:1': 'square 1:1' };

// Words that tell the reader which way something crosses the frame.
const DIRS = {
  up: ['up', 'upward', 'upwards', 'rises', 'rising', 'climbs', 'climbing', 'from below', 'bottom of the frame'],
  down: ['down', 'downward', 'downwards', 'falls', 'falling', 'drops', 'dropping', 'plunges', 'plunging', 'from above', 'top of the frame'],
  left: ['left', 'leftward'],
  right: ['right', 'rightward'],
  toward: ['toward the camera', 'towards the camera', 'at the camera', 'at the lens', 'toward us', 'towards us'],
  away: ['away from the camera', 'away from us', 'into the distance'],
};

// Seconds a beat needs on screen: the least it can read in, and a comfortable length.
const BEATS = {
  establish: { min: 0.6, typ: 1.0 },
  windup: { min: 0.3, typ: 0.5 },
  attack: { min: 0.3, typ: 0.5 },
  move: { min: 0.5, typ: 0.8 },
  arrive: { min: 0.3, typ: 0.6 },
  impact: { min: 0.2, typ: 0.4 },
  react: { min: 0.4, typ: 0.7 },
  summon: { min: 0.8, typ: 1.2 },
  line: null, // from the word count
  hold: { min: 0.4, typ: 0.8 },
  flash: { min: 0.05, typ: 0.1 },
};

const NEED = {
  establish: ['text'],
  windup: ['who', 'text'],
  attack: ['id', 'who', 'at', 'range', 'dir', 'text'],
  move: ['id', 'who', 'to', 'dir', 'text'],
  arrive: ['of', 'text'],
  impact: ['of', 'how', 'text'],
  react: ['who', 'text'],
  summon: ['who', 'text'],
  line: ['who', 'say'],
  hold: ['text'],
  flash: [],
};

const RULES = {
  minSeconds: 4, maxSeconds: 30, maxShots: 16,
  minShot: 1.0, shortShot: 1.5, shortFirstShot: 2.0,
  tight: 1.25, // warn when the comfortable action time is more than this many times the shot
  slack: 1.5, slackPad: 0.5, // warn when the shot is longer than comfortable time x slack + pad
  wordsPerSecond: 2.8, linePad: 0.3,
  metroRun: 3, metroSpread: 1.2, metroMinSec: 2.0,
  mixMin: 1.5, avgShotMax: 3.0,
  flashPer10s: 1, resetsPer10s: 1,
  longTake: 20,
  maxChars: 4000, warnChars: 3900,
};

const CONTINUITY = 'The whole fight is one unbroken exchange. Every cut lands mid-movement, and the next shot opens on that same movement at the same speed and in the same screen direction. Each fighter begins a shot exactly where the previous shot left them. Every blow lands with weight and throws its target back, and both fighters keep moving throughout.';
const NO_TEXT = 'No text anywhere in the picture.';
const IMPACT_FRAME = 'One black-and-white impact frame.';

const NEG = /\b(no|not|never|without|none|nothing|nobody|nor|neither|cannot|can't|don't|doesn't|isn't|aren't|won't|avoid)\b/i;
const NEG_OK = /\bno (speech|music|dialogue)\b/gi;
const FLASHY = /\bflash(es|ed|ing)?\b|\bstrob\w*|\bflicker\w*/i;
const QUOTES = /["\u201c\u201d]/;
const NUMBERS = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten', 'eleven', 'twelve', 'thirteen', 'fourteen', 'fifteen', 'sixteen'];
const JOIN = 'the join with the previous clip';

const isStr = v => typeof v === 'string' && v.trim().length > 0;
const fmt = x => String(Math.round(x * 100) / 100);
const cap = s => s.charAt(0).toUpperCase() + s.slice(1);
const words = s => s.trim().split(/\s+/).length;
const shotCount = k => (NUMBERS[k] || String(k)) + (k === 1 ? ' shot' : ' shots');

function parseWhere(v) {
  if (!isStr(v)) return null;
  const parts = v.split('>').map(x => x.trim());
  if (parts.length === 1) return { at: parts[0], to: null };
  if (parts.length === 2 && parts[0] && parts[1]) return { at: parts[0], to: parts[1] };
  return null;
}
const showPos = p => (p.to ? 'in mid-move from "' + p.at + '" to "' + p.to + '"' : 'at "' + p.at + '"');

function hasDirWord(text, dir) {
  const low = String(text || '').toLowerCase();
  return DIRS[dir].some(w => new RegExp('(^|[^a-z])' + w.replace(/[.*+?^${}()|[\]\\]/g, '\\$&') + '([^a-z]|$)').test(low));
}

function beatSeconds(b) {
  if (b.type !== 'line') return { min: BEATS[b.type].min, typ: BEATS[b.type].typ, line: 0 };
  const d = words(b.say) / RULES.wordsPerSecond + RULES.linePad;
  return b.over ? { min: 0, typ: 0, line: d } : { min: d, typ: d, line: d };
}

function cutTimes(plan) {
  const out = [];
  let t = 0;
  plan.shots.slice(0, -1).forEach(s => { t += s.seconds; out.push(Math.round(t * 100) / 100); });
  return out;
}

// ---- is it a plan at all? ----
function checkShape(plan) {
  const bad = [];
  if (!plan || typeof plan !== 'object' || Array.isArray(plan)) return ['The plan must be a JSON object.'];
  if (!Number.isInteger(plan.seconds) || plan.seconds < RULES.minSeconds || plan.seconds > RULES.maxSeconds) bad.push('"seconds" must be a whole number from ' + RULES.minSeconds + ' to ' + RULES.maxSeconds + ', the range Muse Video 2 accepts.');
  if (plan.aspect !== undefined && !ASPECTS[plan.aspect]) bad.push('"aspect" must be one of ' + Object.keys(ASPECTS).join(', ') + '.');
  if (plan.join !== undefined && plan.join !== 'cut' && plan.join !== 'seamless') bad.push('"join" must be "cut" or "seamless".');
  if (!isStr(plan.style)) bad.push('"style" is missing.');
  if (!isStr(plan.sound)) bad.push('"sound" is missing.');
  const F = plan.fighters, A = plan.arena;
  const fightersOk = F && typeof F === 'object' && !Array.isArray(F) && Object.keys(F).length >= 2;
  if (!fightersOk) bad.push('"fighters" needs at least two entries.');
  else for (const id of Object.keys(F)) for (const k of ['name', 'look', 'prop', 'color']) {
    if (!F[id] || !isStr(F[id][k])) bad.push('fighters.' + id + '.' + k + ' is missing' + (k === 'prop' ? ': name what the fighter holds, because unnamed props can vanish from hands.' : '.'));
  }
  const arenaOk = A && isStr(A.look) && isStr(A.axis) && Array.isArray(A.zones) && A.zones.length > 0 && A.zones.every(isStr);
  if (!arenaOk) bad.push('"arena" needs "look", "axis" (which side of the frame each fighter attacks from) and a list of "zones".');
  if (!Array.isArray(plan.shots) || !plan.shots.length) bad.push('"shots" is missing.');
  else if (plan.shots.length > RULES.maxShots) bad.push('A request holds at most ' + RULES.maxShots + ' shots; this plan has ' + plan.shots.length + '.');
  if (bad.length) return bad;

  const ids = Object.keys(F), zones = new Set(A.zones);
  plan.shots.forEach((s, i) => {
    const at = 'shot ' + (i + 1);
    if (!s || typeof s !== 'object') { bad.push(at + ' is not an object.'); return; }
    if (typeof s.seconds !== 'number' || !(s.seconds > 0)) bad.push(at + ': "seconds" must be a number above zero.');
    if (!FRAMES.includes(s.frame)) bad.push(at + ': "frame" must be one of ' + FRAMES.join(', ') + '.');
    if (!isStr(s.camera)) bad.push(at + ': "camera" is missing.');
    if (!s.where || typeof s.where !== 'object') bad.push(at + ': "where" is missing. Give each fighter\'s zone when the shot starts.');
    else for (const id of ids) {
      const p = parseWhere(s.where[id]);
      if (!p || !zones.has(p.at) || (p.to && !zones.has(p.to))) bad.push(at + ': "where.' + id + '" must be a zone, or "zone>zone" for a fighter in mid-move. Zones: ' + A.zones.join(', ') + '.');
    }
    if (s.cut !== undefined) {
      const c = s.cut;
      const ok = c && typeof c === 'object' && ((c.reset === true && c.carry === undefined) || (isStr(c.carry) && c.reset === undefined));
      if (!ok) bad.push(at + ': "cut" must be {"carry": id, "text": ...} or {"reset": true, "reason": ...}.');
      else if (c.text !== undefined && !isStr(c.text)) bad.push(at + ': "cut.text" must be text.');
    }
    if (!Array.isArray(s.beats) || !s.beats.length) { bad.push(at + ': "beats" is missing.'); return; }
    s.beats.forEach((b, j) => {
      const bt = at + ', beat ' + (j + 1);
      if (!b || typeof b !== 'object' || !Object.prototype.hasOwnProperty.call(BEATS, b.type)) { bad.push(bt + ': "type" must be one of ' + Object.keys(BEATS).join(', ') + '.'); return; }
      for (const k of NEED[b.type]) {
        const v = b[k];
        let ok = isStr(v);
        if (k === 'who') ok = ids.includes(v) || (b.type === 'react' && v === 'both');
        else if (k === 'at') ok = ids.includes(v) && v !== b.who;
        else if (k === 'range') ok = v === 'melee' || v === 'ranged';
        else if (k === 'dir') ok = Object.prototype.hasOwnProperty.call(DIRS, v);
        else if (k === 'to') ok = zones.has(v);
        else if (k === 'how') ok = HOWS.includes(v);
        if (!ok) bad.push(bt + ' (' + b.type + '): "' + k + '" is missing or not valid.');
      }
      if (b.type === 'attack' && b.to !== undefined && !zones.has(b.to)) bad.push(bt + ': "to" must be a zone.');
      if (b.type === 'flash' && b.kind !== undefined && !FLASH_KINDS.includes(b.kind)) bad.push(bt + ': "kind" must be one of ' + FLASH_KINDS.join(', ') + '.');
      if (b.text !== undefined && !isStr(b.text)) bad.push(bt + ': "text" must be text.');
    });
  });
  return bad;
}

function newState() {
  return { pos: {}, started: false, launches: new Map(), pending: null, prevShot: null, cuts: [], budget: [], flashes: 0, resets: 0, hits: 0, attacks: {}, lines: [], speakers: new Set() };
}

// ---- walk the shots in order, keeping track of where everyone is and what is in flight ----
function walk(plan, st, add, tag, o) {
  const F = plan.fighters, ids = Object.keys(F);
  const name = id => (id === 'both' ? 'both fighters' : F[id].name);
  const lastIndex = plan.shots.length - 1;
  const noReaction = p => add('error', 'no-reaction', p.at, 'The ' + p.how + ' in ' + p.label + ' has no visible result on a fighter. Follow it with a "react" beat, or with a "move" that it causes (a knockback).');
  let t = 0;

  plan.shots.forEach((shot, i) => {
    const label = (tag === 'prev' ? "the previous clip's shot " : 'shot ') + (i + 1);
    const key = tag + ':' + i, beats = shot.beats, b0 = beats[0], P = st.prevShot;
    const seamless = Boolean(P) && tag === 'main' && i === 0 && o.join === 'seamless';
    let viaReset = false;

    // 1. The cut into this shot.
    if (P && !seamless) {
      const cutName = tag === 'main' && i === 0 ? JOIN : 'cut ' + i + ' at ' + fmt(t) + 's';
      const pLast = P.beats[P.beats.length - 1], cut = P.cut;
      let carried = false, by = null;
      if (cut && cut.reset) {
        viaReset = true;
        if (tag === 'main') st.resets++;
        if (!isStr(cut.reason)) add('warn', 'reset', cutName, 'Say why this cut resets the action ("reason").');
        if (!['windup', 'attack', 'move', 'summon'].includes(b0.type)) add('error', 'opener', cutName, cap(label) + ' follows a reset cut, so it must open on action: a windup, an attack, a move or a summon.');
        if (P.viaReset) add('error', 'resets', cutName, 'Two reset cuts in a row. Carry at least every other cut.');
      } else {
        const id = cut ? cut.carry : (pLast.type === 'attack' || pLast.type === 'move' ? pLast.id : null);
        const L = id ? st.launches.get(id) : null;
        const want = L && L.kind === 'attack' ? 'impact' : 'arrive';
        if (!id) {
          add('error', 'uncarried-cut', cutName, 'Nothing carries this cut: ' + P.label + ' ends on a "' + pLast.type + '" beat and ' + label + ' starts fresh. End ' + P.label + ' by launching a move or an attack, cut while it is in flight, and open ' + label + ' by landing it.');
        } else if (!L) {
          add('error', 'uncarried-cut', cutName, cap(P.label) + ' says the cut is carried by "' + id + '", but no attack or move has that id.');
        } else if (L.key !== P.key || L.j !== P.beats.length - 1) {
          add('error', 'uncarried-cut', cutName, '"' + id + '" is not the last beat of ' + P.label + ', so it is over before the cut. Make the launch the last thing that happens in the shot.');
        } else if (b0.type !== want || b0.of !== id) {
          add('error', 'uncarried-cut', cutName, '"' + id + '" is in flight when ' + P.label + ' ends, but ' + label + ' opens on a "' + b0.type + '" beat. Open it by landing "' + id + '": ' + (want === 'impact' ? 'an "impact"' : 'an "arrive"') + ' beat with "of": "' + id + '".');
        } else {
          carried = true; by = id;
          if (!hasDirWord(b0.text, L.dir)) add('warn', 'direction', cutName, '"' + id + '" leaves ' + P.label + ' moving ' + L.dir + ', but the first sentence of ' + label + ' does not say which way it enters the frame. Add a word such as "' + DIRS[L.dir][0] + '".');
          if (!cut || !isStr(cut.text)) add('warn', 'cut-sentence', cutName, 'Add "cut": {"carry": "' + id + '", "text": "..."} to ' + P.label + ' so the prompt says what is still moving at the cut.');
        }
      }
      if (shot.frame === P.frame) add('error', 'jump-cut', cutName, cap(P.label) + ' and ' + label + ' are both "' + shot.frame + '" shots, so the cut reads as a jump. Change the framing across the cut.');
      if (tag === 'main') st.cuts.push({ n: i, at: Math.round(t * 100) / 100, carried, by, reset: viaReset, join: i === 0 });
    }
    if (seamless && shot.frame !== P.frame) add('warn', 'join', JOIN, 'A seamless join continues the previous shot, which is "' + P.frame + '", but this shot says "' + shot.frame + '".');

    // 2. Is everyone where the last shot left them?
    for (const id of ids) {
      const given = parseWhere(shot.where[id]);
      if (!st.started) {
        if (given.to) add('error', 'where', label, 'The first shot cannot open with ' + name(id) + ' in mid-move.');
        st.pos[id] = { at: given.at, to: null };
        continue;
      }
      const have = st.pos[id];
      if (have.at !== given.at || (have.to || null) !== (given.to || null)) {
        add('error', 'teleport', label, cap(label) + ' opens with ' + name(id) + ' ' + showPos(given) + ', but ' + P.label + ' left ' + name(id) + ' ' + showPos(have) + '. Show the move, or start the shot where ' + name(id) + ' was.');
        st.pos[id] = given;
      }
    }
    st.started = true;

    // 3. The beats.
    let min = 0, typ = 0, lineNeed = 0;
    beats.forEach((b, j) => {
      const isLast = j === beats.length - 1, at = label + ', beat ' + (j + 1);
      const secs = beatSeconds(b);
      min += secs.min; typ += secs.typ; lineNeed = Math.max(lineNeed, secs.line);

      if (st.pending) {
        if (b.type === 'react' || (b.type === 'move' && b.cause === st.pending.id)) st.pending = null;
        else if (b.type !== 'flash') { noReaction(st.pending); st.pending = null; }
      }

      // Landing something that was launched earlier.
      const land = (L) => {
        if (L.key !== key && !(P && L.key === P.key && L.j === P.beats.length - 1 && j === 0)) {
          add('error', 'late-landing', at, '"' + L.id + '" was launched in ' + L.label + ' but lands here. Something carried across a cut must land in the first beat after it.');
        }
        L.landed = true;
      };

      if (b.type === 'establish') {
        if (i !== 0 || P) add('error', 'opener', at, 'Only the first shot may establish the scene. ' + cap(label) + ' should open on action.');
      } else if (b.type === 'attack' || b.type === 'move') {
        if (st.launches.has(b.id)) add('error', 'duplicate-id', at, 'The id "' + b.id + '" is used twice. Give every attack and move its own id.');
        const from = st.pos[b.who];
        if (b.type === 'attack') {
          if (b.to) st.pos[b.who] = { at: from.at, to: b.to };
          if (b.range === 'melee') {
            const a = st.pos[b.who], d = st.pos[b.at];
            if ((a.to || a.at) !== (d.to || d.at)) add('error', 'out-of-reach', at, name(b.who) + ' strikes ' + name(b.at) + ' hand to hand, but ' + name(b.who) + ' is ' + showPos(a) + ' and ' + name(b.at) + ' is ' + showPos(d) + '. Move one of them first, or make the attack ranged.');
          }
          if (tag === 'main') st.attacks[b.who] = (st.attacks[b.who] || 0) + 1;
        } else {
          // A move that is not the last beat finishes inside the shot.
          st.pos[b.who] = isLast ? { at: from.at, to: b.to } : { at: b.to, to: null };
        }
        st.launches.set(b.id, { kind: b.type, id: b.id, who: b.who, dir: b.dir, to: b.to || null, key, j, label, landed: b.type === 'move' && !isLast });
      } else if (b.type === 'arrive' || b.type === 'impact') {
        const L = st.launches.get(b.of), kind = b.type === 'arrive' ? 'move' : 'attack';
        if (!L || L.kind !== kind) add('error', 'unknown-id', at, '"of": "' + b.of + '" does not name ' + (kind === 'move' ? 'a move' : 'an attack') + ' launched earlier.');
        else if (L.landed) add('error', 'lands-twice', at, '"' + b.of + '" has already landed.');
        else {
          land(L);
          if (L.to) st.pos[L.who] = { at: L.to, to: null };
          if (b.type === 'impact') {
            if (b.how === 'hit' && tag === 'main') st.hits++;
            if (b.how !== 'dodge') st.pending = { id: L.id, how: b.how, label, at };
          }
        }
      } else if (b.type === 'line') {
        if (QUOTES.test(b.say)) add('error', 'stray-quote', at, 'Write the spoken line without quotation marks; the builder adds them.');
        if (tag === 'main') { st.lines.push({ say: b.say, at }); st.speakers.add(b.who); }
      } else if (b.type === 'hold') {
        if (i !== lastIndex) add('warn', 'hold', at, 'A hold in the middle of a fight reads as the action stopping. Keep holds for the last shot.');
      } else if (b.type === 'flash') {
        const kind = b.kind || 'impact';
        if (tag === 'main') st.flashes++;
        if (kind === 'impact') {
          if (j === 0 || beats[j - 1].type !== 'impact') add('error', 'flash', at, 'An impact frame must come straight after an "impact" beat.');
        } else if (!(isLast && i === lastIndex)) {
          add('error', 'blank-frames', at, 'Blank ' + kind + ' frames inside the clip hide the action and break the cut. Only the very last beat may go to ' + kind + '.');
        } else if (plan.extend) {
          add('error', 'blank-frames', at, 'This clip is marked to be extended, and an extension continues from the final frame. End on a picture, not on ' + kind + '.');
        }
      }
    });

    // 4. What the shot leaves hanging.
    for (const L of st.launches.values()) {
      if (L.key !== key || L.landed) continue;
      if (L.j !== beats.length - 1) add('error', 'never-lands', label, '"' + L.id + '" starts in ' + label + ' but never lands. Land it in this shot, or make it the last beat and carry it across the cut.');
      else if (i === lastIndex && tag === 'main' && !plan.extend) add('error', 'never-lands', label, '"' + L.id + '" is launched at the end of the last shot and never lands. Land it, or set "extend": true and land it in the extension.');
    }
    if (st.pending) { noReaction(st.pending); st.pending = null; }

    // 5. Does the action fit the time?
    const secs = shot.seconds;
    if (secs < RULES.minShot) add('error', 'too-short', label, cap(label) + ' is ' + fmt(secs) + 's. Shots under ' + RULES.minShot + 's tend to be skipped.');
    else if (secs < RULES.shortShot) add('warn', 'short-shot', label, cap(label) + ' is ' + fmt(secs) + 's. Very quick cuts are sometimes skipped.');
    else if (i === 0 && !P && secs < RULES.shortFirstShot) add('warn', 'short-shot', label, 'The opening shot is ' + fmt(secs) + 's. Quick cuts early in a clip are the ones most often skipped.');
    if (min > secs + 1e-9 || lineNeed > secs + 1e-9) add('error', 'no-time', label, cap(label) + ' is ' + fmt(secs) + 's, but its beats need at least ' + fmt(Math.max(min, lineNeed)) + 's. Give it more time or move a beat to another shot.');
    else if (typ > secs * RULES.tight) add('warn', 'tight', label, cap(label) + ' is ' + fmt(secs) + 's for about ' + fmt(typ) + 's of action. Expect the model to rush or drop a beat.');
    if (secs > typ * RULES.slack + RULES.slackPad) add('warn', 'dead-air', label, cap(label) + ' is ' + fmt(secs) + 's, but its action fills about ' + fmt(typ) + 's. The picture is likely to sit still before the cut. Shorten the shot or add a beat.');
    if (tag === 'main') st.budget.push({ n: i + 1, seconds: secs, min: Math.round(Math.max(min, lineNeed) * 100) / 100, typ: Math.round(typ * 100) / 100 });

    st.prevShot = { key, label, frame: shot.frame, beats, cut: shot.cut || null, viaReset };
    t += secs;
  });
}

function* texts(plan) {
  yield { where: 'style', text: plan.style };
  yield { where: 'sound', text: plan.sound };
  yield { where: 'arena.look', text: plan.arena.look };
  yield { where: 'arena.axis', text: plan.arena.axis };
  for (const id of Object.keys(plan.fighters)) for (const k of ['look', 'prop', 'color']) yield { where: 'fighters.' + id + '.' + k, text: plan.fighters[id][k] };
  for (let i = 0; i < plan.shots.length; i++) {
    const s = plan.shots[i];
    yield { where: 'shot ' + (i + 1) + ', camera', text: s.camera };
    for (let j = 0; j < s.beats.length; j++) if (isStr(s.beats[j].text)) yield { where: 'shot ' + (i + 1) + ', beat ' + (j + 1), text: s.beats[j].text, flash: s.beats[j].type === 'flash' };
    if (s.cut && isStr(s.cut.text)) yield { where: 'shot ' + (i + 1) + ', cut', text: s.cut.text };
  }
}

// ---- rules about the plan as a whole ----
function planChecks(plan, st, add) {
  const secs = plan.shots.map(s => s.seconds), total = secs.reduce((a, b) => a + b, 0);
  const name = id => plan.fighters[id].name;
  if (Math.abs(total - plan.seconds) > 0.01) add('error', 'total', 'plan', 'The shots add up to ' + fmt(total) + 's, but "seconds" says ' + plan.seconds + '.');

  for (let i = 0; i + RULES.metroRun <= secs.length; i++) {
    let j = i, lo = secs[i], hi = secs[i], sum = secs[i];
    while (j + 1 < secs.length && Math.max(hi, secs[j + 1]) / Math.min(lo, secs[j + 1]) <= RULES.metroSpread + 1e-9) {
      j++; lo = Math.min(lo, secs[j]); hi = Math.max(hi, secs[j]); sum += secs[j];
    }
    const count = j - i + 1;
    if (count >= RULES.metroRun && sum / count >= RULES.metroMinSec) {
      add('error', 'metronome', 'shots ' + (i + 1) + '-' + (j + 1), count + ' shots in a row run ' + (lo === hi ? fmt(lo) : fmt(lo) + '-' + fmt(hi)) + 's each. Even shot lengths read as a slideshow; mix short and long shots.');
      i = j;
    }
  }
  if (secs.length >= 3 && Math.max(...secs) / Math.min(...secs) < RULES.mixMin) add('warn', 'even-rhythm', 'plan', 'The longest shot is less than ' + RULES.mixMin + ' times the shortest. A fight wants quick shots and longer ones.');
  if (total / secs.length > RULES.avgShotMax) add('warn', 'slow', 'plan', 'Shots average ' + fmt(total / secs.length) + 's. Fights usually cut faster than ' + RULES.avgShotMax + 's a shot.');

  const maxFlashes = Math.max(1, Math.ceil(plan.seconds / 10 * RULES.flashPer10s));
  if (st.flashes > maxFlashes) add('error', 'flash-budget', 'plan', st.flashes + ' flash beats in ' + plan.seconds + 's; the limit is ' + maxFlashes + '. Flashes hide the action and the cuts, so keep them for the biggest hits.');
  const maxResets = Math.floor(plan.seconds / 10) * RULES.resetsPer10s;
  if (st.resets > maxResets) add('error', 'resets', 'plan', st.resets + ' reset cuts; a ' + plan.seconds + 's clip can afford ' + maxResets + '. Carry the others.');

  if (!st.hits) add('error', 'nothing-lands', 'plan', 'No blow lands on a fighter: every attack is blocked, dodged or cancels out. Let at least one attack hit and knock its target back.');
  for (const id of Object.keys(plan.fighters)) if (!st.attacks[id]) add('warn', 'one-sided', 'plan', name(id) + ' never attacks.');

  const seen = new Map();
  for (const l of st.lines) {
    const k = l.say.trim().toLowerCase();
    if (seen.has(k)) add('error', 'repeated-line', l.at, 'This line is also spoken in ' + seen.get(k) + '. Write each spoken line once.');
    else seen.set(k, l.at);
  }
  if (st.speakers.size > 1) add('warn', 'two-voices', 'plan', [...st.speakers].map(name).join(' and ') + ' both speak. Voices can blend in one clip, so one speaker is safer.');

  for (const x of texts(plan)) {
    if (QUOTES.test(x.text)) add('error', 'stray-quote', x.where, 'Quotation marks mark spoken lines. Take them out of descriptive text.');
    const neg = x.text.replace(NEG_OK, ' ').match(NEG);
    if (neg) add('warn', 'negative', x.where, 'Says "' + neg[0] + '". Naming what you do not want can make it appear, so describe what should be there.');
    if (!x.flash && FLASHY.test(x.text)) add('warn', 'flash-words', x.where, 'Mentions flashing. Write each flash as a "flash" beat so the budget counts it, and describe steady light everywhere else.');
  }
  if (plan.seconds >= RULES.longTake) add('warn', 'long-take', 'plan', 'At ' + plan.seconds + 's a single take can drop or reorder shots. Render it once, then keep the good opening and redo the rest as an extension.');
}

// ---- the message to paste into Muse ----
function beatText(plan, b) {
  if (b.type === 'line') return (isStr(b.text) ? b.text.trim() : plan.fighters[b.who].name + ' says:') + ' "' + b.say.trim() + '"';
  if (b.type === 'flash' && !isStr(b.text)) return IMPACT_FRAME;
  return b.text.trim();
}

function build(plan, opts) {
  const prev = opts && opts.previous ? opts.previous : null;
  const N = plan.seconds, shots = plan.shots, aspect = ASPECTS[plan.aspect || '9:16'];
  const body = [];
  body.push(prev
    ? N + ' more seconds of the same fight, ' + aspect + ', in ' + shotCount(shots.length) + ' joined by hard cuts. ' + plan.style.trim()
    : N + ' seconds, ' + aspect + ': one continuous fight in ' + shotCount(shots.length) + ' joined by hard cuts. ' + plan.style.trim());
  body.push(CONTINUITY);
  body.push(Object.keys(plan.fighters).map(id => {
    const f = plan.fighters[id];
    return f.name + ': ' + f.look.trim().replace(/\.$/, '') + '. Always holds ' + f.prop.trim().replace(/\.$/, '') + '. Color: ' + f.color.trim().replace(/\.$/, '') + '.';
  }).join(' '));
  body.push('Setting: ' + plan.arena.look.trim() + ' ' + plan.arena.axis.trim());
  let t = 0;
  shots.forEach((s, i) => {
    const parts = [];
    if (prev && i === 0) parts.push(plan.join === 'seamless' ? 'Continue seamlessly from the final frame, in the same framing.' : 'Hard cut. ' + s.camera.trim());
    else parts.push(s.camera.trim());
    for (const b of s.beats) parts.push(beatText(plan, b));
    if (i < shots.length - 1 && s.cut && isStr(s.cut.carry) && isStr(s.cut.text)) parts.push('Cut mid-motion: ' + s.cut.text.trim().replace(/\.$/, '') + '.');
    body.push(fmt(t) + '-' + fmt(t + s.seconds) + 's: ' + parts.join(' '));
    t += s.seconds;
  });
  body.push('Sound: ' + plan.sound.trim());
  body.push(NO_TEXT);

  const head = prev
    ? ['Please extend the clip above by ' + N + ' seconds and keep the original render.', '',
      '1. Keep the existing clip exactly as it is: the same frames, timing and sound.',
      '2. Generate one new ' + N + '-second clip with Muse Video 2 that continues from the existing clip\'s final frame, using the existing clip as the previous video. Use the prompt below word for word.',
      '3. Join the two into a single ' + (prev.seconds + N) + '-second file, the original first, with nothing added between them.'].join('\n')
    : 'Make one ' + N + '-second ' + aspect + ' video with Muse Video 2 as a single generation. Use the prompt below word for word: no rewrites, captions, titles or extra scenes.';
  return head + '\n\nPrompt:\n\n' + body.join('\n\n');
}

// ---- lint ----
function lint(plan, opts) {
  const o = opts || {}, issues = [];
  const add = (level, id, where, text) => issues.push({ level, id, where, text });
  const result = (st, message) => ({
    ok: !issues.some(x => x.level === 'error'),
    errors: issues.filter(x => x.level === 'error'), warnings: issues.filter(x => x.level === 'warn'),
    cuts: st ? st.cuts : [], budget: st ? st.budget : [],
    seconds: plan && plan.seconds, shots: st ? plan.shots.map(s => s.seconds) : [],
    chars: message.length, message,
  });

  const shape = checkShape(plan);
  if (shape.length) { shape.forEach(text => add('error', 'shape', 'plan', text)); return result(null, ''); }

  const st = newState();
  let prev = o.previous || null;
  if (prev) {
    const prevShape = checkShape(prev);
    if (prevShape.length) { add('error', 'previous-plan', JOIN, 'The previous plan is not valid: ' + prevShape[0]); prev = null; }
    else if (!Object.keys(plan.fighters).every(id => prev.fighters[id]) || Object.keys(prev.fighters).length !== Object.keys(plan.fighters).length) {
      add('error', 'previous-plan', JOIN, 'The previous plan has different fighters, so continuity cannot be checked.'); prev = null;
    } else {
      walk(prev, st, () => {}, 'prev', {});
      // Only what is still in flight carries over; finished moves free their ids for the new plan.
      for (const [id, L] of st.launches) if (L.landed) st.launches.delete(id);
      st.pending = null;
      const lastShot = prev.shots[prev.shots.length - 1], lastBeat = lastShot.beats[lastShot.beats.length - 1];
      if (lastBeat.type === 'flash' && lastBeat.kind && lastBeat.kind !== 'impact') {
        add('error', 'blank-join', JOIN, 'The previous clip ends on ' + lastBeat.kind + ' frames. An extension continues from the final frame, so it has no picture to continue from. Re-render the previous clip to end on a picture, or start a new clip.');
      }
    }
  }
  walk(plan, st, add, 'main', { join: plan.join === 'seamless' ? 'seamless' : 'cut' });
  planChecks(plan, st, add);

  const message = build(plan, { previous: prev });
  if (message.length > RULES.maxChars) add('error', 'too-long', 'message', 'The built message is ' + message.length + ' characters. Muse\'s video tool rejects anything over ' + RULES.maxChars + ', so cut ' + (message.length - RULES.maxChars) + '.');
  else if (message.length > RULES.warnChars) add('warn', 'long', 'message', 'The built message is ' + message.length + ' of ' + RULES.maxChars + ' characters; there is little room left.');
  return result(st, message);
}

function format(res) {
  const out = [];
  out.push('PLAN LINT: ' + (res.ok ? 'PASS' : 'FAIL') + (res.shots.length ? '  (' + res.seconds + 's, ' + res.shots.length + ' shots; message ' + res.chars + ' of ' + RULES.maxChars + ' characters)' : ''));
  for (const b of res.budget) out.push('  shot ' + String(b.n).padStart(2) + '  ' + (fmt(b.seconds) + 's').padStart(6) + '   action needs ' + fmt(b.min) + 's, fills about ' + fmt(b.typ) + 's');
  for (const c of res.cuts) out.push('  ' + (c.join ? 'join   ' : 'cut ' + String(c.n).padStart(2) + ' ') + (fmt(c.at) + 's').padStart(6) + '   ' + (c.reset ? 'reset' : c.carried ? 'carried by ' + c.by : 'NOT CARRIED'));
  for (const x of res.errors) out.push('FAIL ' + x.id + ' [' + x.where + ']: ' + x.text);
  for (const x of res.warnings) out.push('warn ' + x.id + ' [' + x.where + ']: ' + x.text);
  return out.join('\n');
}

module.exports = { VERSION, RULES, BEATS, FRAMES, DIRS, lint, build, format, cutTimes, checkShape };

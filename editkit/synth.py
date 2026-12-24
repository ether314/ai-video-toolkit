"""Original instrumental tracks composed in code, so an edit can have music nobody else owns.

Every sound is synthesized here (no samples) and every riff and drum pattern is generated from the seed; the one
borrowed tune is the chorus of "Jingle Bells" in the christmas style, long out of copyright. compose() returns the track with its exact Beats, so nothing has to be detected. The mix leaves headroom;
editkit.audio.master sets the final loudness.

A track is written in two steps: _arrange() writes the notes (in beats), then _stems() plays them.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from scipy.signal import butter, oaconvolve, resample_poly, sosfilt

from editkit.audio import SR
from editkit.beats import Beats

STYLES: dict[str, str] = {
    "phonk": "Drift phonk: cowbell riff in a minor key, distorted 808 with glides, hard kick, clap, hat rolls",
    "trap": "Half-time trap for velocity edits: bell melody, long sliding 808, clap on 3, rolling hats",
    "synthwave": "80s night drive: pumping eighth-note bass, wide pads, arpeggios, gated snare",
    "cinematic": "Trailer music: a string ostinato swells into taiko hits, sub booms and brass",
    "christmas": "Festive dance: sleigh bells and glockenspiel playing Jingle Bells, warm bass, punchy beat",
}
_BPM = {"phonk": 140.0, "trap": 145.0, "synthwave": 108.0, "cinematic": 100.0, "christmas": 128.0}
_SCALES = {                                    # semitones above the root
    "minor": (0, 2, 3, 5, 7, 8, 10),
    "harmonic minor": (0, 2, 3, 5, 7, 8, 11),
    "phrygian": (0, 1, 3, 5, 7, 8, 10),
    "dorian": (0, 2, 3, 5, 7, 9, 10),
    "major": (0, 2, 4, 5, 7, 9, 11),
}
_DROP_AT = 0.29      # where the drop lands, as a fraction of the track
_PEAK = 0.7          # -3 dBFS, headroom for audio.master
_CLIP_DB = {"phonk": 3.0, "christmas": 3.0}     # how much of the drum peaks the last clipper rounds off, so the hits sit louder


def compose(kind: str, *, bpm: float | None = None, seconds: float = 30.0, seed: int = 0) -> tuple[np.ndarray, Beats]:
    """A new track in one of STYLES, as float32 (2, n) at SR, and where its beats and drop are.

    The same arguments give the same audio; another seed gives another key, riff and drum pattern.
    """
    score = _arrange(kind, bpm, seconds, seed)
    audio = _finish(sum(_stems(score).values()), clip_db=_CLIP_DB.get(kind, 0.0))
    duration = score.samples / SR
    times = [i * score.spb for i in range(int(duration / score.spb) + 1) if i * score.spb < duration - 0.03]
    return audio, Beats(bpm=score.bpm, times=times, drop=4 * score.drop_bar, energy=_energy(audio, times),
                        duration=duration)


# --------------------------------------------------------------------------- the score
@dataclass
class _Note:
    beat: float                  # beats from the start of the track
    midi: int = 0                # 0 for drums and effects
    beats: float = 0.25          # length
    vel: float = 1.0
    slide: bool = False          # 808 only: glide here from the note before, without a new attack


@dataclass
class _Score:
    kind: str
    bpm: float
    samples: int
    seed: int
    root: int                    # pitch class of the key, 0 = C
    scale: str
    drop_bar: int
    parts: dict[str, list[_Note]] = field(default_factory=dict)

    @property
    def spb(self) -> float:
        return 60.0 / self.bpm

    @property
    def total_beats(self) -> float:
        return self.samples / SR / self.spb

    @property
    def bars(self) -> int:       # the last one may be cut short
        return int(np.ceil(self.total_beats / 4 - 1e-9))

    def add(self, part: str, beat: float, midi: int = 0, beats: float = 0.25, vel: float = 1.0,
            slide: bool = False) -> None:
        if 0 <= beat < self.total_beats - 1e-6:
            self.parts.setdefault(part, []).append(_Note(float(beat), int(midi), float(beats), float(vel), slide))

    def pitch(self, degree: int, octave: int) -> int:
        """MIDI note of a scale degree (0 = root, 7 = the root an octave up) counted from `octave` (C4 = 60)."""
        steps = _SCALES[self.scale]
        return 12 * (octave + 1) + self.root + 12 * (degree // 7) + steps[degree % 7]

    def bass(self, degree: int) -> int:
        """The degree's note folded into the range where an 808 is felt, E1 to D#2 (41 to 78 Hz)."""
        return 28 + (self.pitch(degree, 1) - 28) % 12

    def glide(self, degree: int, where: str) -> int:
        """Semitones an 808 on this degree slides by, staying in the key: "octave", "up" a fifth or "down" a fourth."""
        fifth = self.pitch(degree + 4, 1) - self.pitch(degree, 1)
        return {"octave": 12, "up": fifth, "down": fifth - 12}[where]


def _arrange(kind: str, bpm: float | None, seconds: float, seed: int) -> _Score:
    if kind not in STYLES:
        raise ValueError(f"unknown music style {kind!r}; choose from: {', '.join(STYLES)}")
    bpm = _BPM[kind] if bpm is None else float(bpm)
    if not 60.0 <= bpm <= 200.0:
        raise ValueError(f"bpm must be between 60 and 200, got {bpm:g}")
    bar = 240.0 / bpm
    if not 2 * bar <= seconds <= 600.0:
        raise ValueError(f"seconds must be between {2 * bar:.1f} (two bars at {bpm:g} BPM) and 600, got {seconds:g}")
    samples = int(round(seconds * SR))
    whole = int(samples / SR / bar + 1e-6)
    drop_bar = int(min(max(round(_DROP_AT * seconds / bar), 1), max(whole - 1, 1)))
    rng = np.random.default_rng([int(seed) % 2 ** 63, list(STYLES).index(kind)])
    scales = {"phonk": ("minor", "harmonic minor", "phrygian"), "trap": ("minor", "harmonic minor", "phrygian"),
              "synthwave": ("minor", "dorian"), "cinematic": ("minor", "harmonic minor", "phrygian"),
              "christmas": ("major",)}[kind]
    score = _Score(kind, bpm, samples, int(seed), int(rng.integers(12)), _pick(rng, scales), drop_bar)
    _WRITERS[kind](score, rng)
    return score


def _pick(rng: np.random.Generator, choices):
    return choices[int(rng.integers(len(choices)))]


# Half a bar of rhythm each, in sixteenth notes (every cell adds up to 8).
_CELLS = ((3, 3, 2), (2, 2, 2, 2), (3, 1, 2, 2), (2, 1, 1, 2, 2), (4, 2, 2), (2, 3, 3), (3, 2, 3), (1, 1, 2, 1, 1, 2),
          (2, 2, 4), (3, 3, 1, 1))


def _chord_tone(degree: int, chord: int) -> int:
    return next(degree + off for off in (0, -1, 1, -2, 2) if (degree + off - chord) % 7 in (0, 2, 4))


def _walk(rng: np.random.Generator, rhythm, chord: int, *, low: int = -3, high: int = 7,
          start: int | None = None, at: int = 0) -> list[int]:
    """One scale degree per note of `rhythm`: small steps with a few leaps, chord notes on the beats."""
    degree = chord + int(_pick(rng, (0, 2, 4))) if start is None else start
    out, step = [], at
    for index, length in enumerate(rhythm):
        if index or start is not None:
            move = int(rng.choice((-4, -2, -1, 0, 1, 2, 4), p=(0.07, 0.17, 0.23, 0.08, 0.23, 0.15, 0.07)))
            degree += move if low <= degree + move <= high else -move
        if step % 4 == 0:
            degree = _chord_tone(degree, chord)
        degree = int(min(max(degree, low), high))
        out.append(degree)
        step += length
    return out


def _phrase(rng: np.random.Generator, cells=_CELLS, *, low: int = -3, high: int = 7) -> list[list[tuple]]:
    """Four bars, A B A C, each a list of (sixteenth, length, degree): one idea, answered twice."""
    first, second = _pick(rng, cells), _pick(rng, cells)
    while first == second == (2, 2, 2, 2):
        second = _pick(rng, cells)
    rhythm = first + second
    half = len(first)
    a = _walk(rng, rhythm, 0, low=low, high=high)
    b = a[:half] + _walk(rng, second, 0, low=low, high=high, start=a[half - 1], at=8)
    c = a[:half] + _walk(rng, second, int(_pick(rng, (3, 4, 5))), low=low, high=high, start=a[half - 1], at=8)
    c[-1] = int(_pick(rng, [d for d in (0, 4, 7) if low <= d <= high]))       # come home
    starts = np.concatenate([[0], np.cumsum(rhythm)[:-1]])
    return [[(int(s), int(n), d) for s, n, d in zip(starts, rhythm, degrees)] for degrees in (a, b, a, c)]


def _lead_in(s: _Score, rng: np.random.Generator, *, hats: float = 0.45, roll: str = "clap",
             roll_vel: float = 1.0) -> None:
    """What every build shares: quiet hats, a roll that doubles twice, a riser, and the hit on the drop."""
    drop = 4 * s.drop_bar
    for eighth in range(8 * max(s.drop_bar - 2, 0), 2 * drop - 1):   # up to the gap before the drop
        s.add("hat", eighth / 2, vel=hats * (0.6 + 0.4 * (eighth % 2)))
    last = drop - 4
    hits = [0, 1, 2, 2.5, 3, 3.125, 3.25, 3.375]
    for k, beat in enumerate(hits):
        s.add(roll, last + beat, vel=roll_vel * (0.3 + 0.6 * k / len(hits)))
    start = max(drop - 8, 0)
    s.add("riser", start, beats=drop - start)
    s.add("impact", drop)
    s.add("crash", drop, beats=4)
    for bar in range(s.drop_bar + 8, s.bars, 8):                     # a smaller lift every eight bars
        s.add("crash", 4 * bar, beats=4, vel=0.6)


def _hats(s: _Score, rng: np.random.Generator, start: float, rolls: dict[float, float]) -> None:
    """A bar of eighth-note hats from beat `start`; `rolls` maps a beat of the bar to the step of a roll there."""
    for k in range(8):
        beat = k / 2
        if beat in rolls:
            step = rolls[beat]
            count = int(round(0.5 / step))
            rise = bool(rng.integers(2))
            for i in range(count):
                s.add("hat", start + beat + i * step, vel=0.45 + 0.5 * (i if rise else count - i) / count)
        else:
            s.add("hat", start + beat, vel=(1.0 if beat % 1 == 0 else 0.55) * rng.uniform(0.9, 1.0))


def _bass_bar(s: _Score, start: float, kicks, degree: int, *, glide: str | None = None) -> None:
    """808 notes under the kicks, each held to the next; `glide` makes the last one slide away (see _Score.glide)."""
    note, ends = s.bass(degree), list(kicks[1:]) + [4.0]
    for k, (beat, end) in enumerate(zip(kicks, ends)):
        length = end - beat
        if glide is not None and k == len(kicks) - 1:
            s.add("808", start + beat, note, length / 2)
            s.add("808", start + beat + length / 2, note + s.glide(degree, glide), length / 2, 0.85, slide=True)
        else:
            s.add("808", start + beat, note, length)


def _phonk(s: _Score, rng: np.random.Generator) -> None:
    if s.scale == "phrygian":
        chords = _pick(rng, ((0, 0, 1, 0), (0, 1, 0, 6), (0, 0, 6, 1), (0, 0, 0, 1)))
    else:
        chords = _pick(rng, ((0, 0, 5, 6), (0, 0, 3, 4), (0, 5, 6, 0), (0, 6, 5, 6), (0, 0, 0, 6), (0, 5, 0, 4)))
    octave = 5 if s.root < 6 else 4
    phrase = _phrase(rng)
    patterns = ((0, 1, 2, 3), (0, 0.75, 2, 3), (0, 1, 2, 3, 3.5), (0, 1, 1.75, 2, 3), (0, 0.75, 1.5, 2, 3),
                (0, 1, 2, 2.75, 3))
    main, turn = rng.choice(len(patterns), 2, replace=False)
    rolls = {float(b): float(_pick(rng, (0.125, 1 / 6))) for b in rng.choice((1.5, 2.5, 3.0, 3.5), 2, replace=False)}
    glide = _pick(rng, ("octave", "octave", "up"))
    _lead_in(s, rng, roll_vel=0.65)
    s.add("clap", 4 * s.drop_bar)                                   # the drop opens with everything at once
    for bar in range(s.bars):
        start, since = 4 * bar, bar - s.drop_bar
        lift = 12 if since >= 4 and since % 8 == 7 else 0
        for step, length, degree in phrase[since % 4]:
            if since == -1 and step >= 14:
                continue
            s.add("cowbell", start + step / 4, s.pitch(degree, octave) + lift, length / 4,
                  1.0 if step % 4 == 0 else 0.85)
        if since < 0:
            continue
        kicks = patterns[turn if since % 4 == 3 else main]
        for beat in kicks:
            s.add("kick", start + beat, vel=1.0 if beat == 0 else 0.92)
        _bass_bar(s, start, kicks, chords[since % 4], glide=glide if since % 2 else None)
        s.add("clap", start + 1)
        s.add("clap", start + 3)
        _hats(s, rng, start, rolls if since % 2 else dict(list(rolls.items())[:1]))
        if since % 4 == 2:
            s.add("openhat", start + 3.5, beats=0.5, vel=0.7)


def _trap(s: _Score, rng: np.random.Generator) -> None:
    if s.scale == "phrygian":
        chords = _pick(rng, ((0, 0, 1, 1), (0, 1, 0, 6), (0, 6, 0, 1)))
    else:
        chords = _pick(rng, ((0, 0, 5, 5), (0, 5, 3, 4), (0, 3, 0, 4), (0, 0, 3, 5), (0, 5, 0, 6)))
    cells = ((3, 3, 2), (2, 2, 4), (4, 4), (2, 3, 3), (6, 2), (2, 2, 2, 2))
    phrase = _phrase(rng, cells, low=-2, high=8)
    patterns = ((0, 0.75, 2.5), (0, 1.75, 2.25, 3.5), (0, 0.75, 1.5, 3.25), (0, 2.5, 3.25), (0, 1.25, 1.75, 3.5),
                (0, 0.5, 2.75, 3.5))
    main, turn = rng.choice(len(patterns), 2, replace=False)
    spots = rng.choice((0.5, 1.0, 1.5, 2.5, 3.0, 3.5), 3, replace=False)
    rolls = [{float(spots[0]): 1 / 6}, {float(spots[1]): 0.125}, {float(spots[0]): 0.125, float(spots[2]): 1 / 6}]
    glide = _pick(rng, ("octave", "up", "down"))
    octave = 5 if s.root < 6 else 4
    _lead_in(s, rng, hats=0.35)
    for bar in range(s.bars):
        start, since = 4 * bar, bar - s.drop_bar
        chord = chords[since % 4]
        for step, length, degree in phrase[since % 4]:
            if since == -1 and step >= 14:
                continue
            s.add("bell", start + step / 4, s.pitch(degree, octave), length / 4, 1.0 if step % 8 == 0 else 0.75)
        for k in (0, 2, 4):
            s.add("pad", start, s.pitch(chord + k, 3), 4, 0.8)
        if since < 0:
            continue
        kicks = patterns[turn if since % 2 else main]
        for beat in kicks:
            s.add("kick", start + beat)
        _bass_bar(s, start, kicks, chord, glide=glide if since % 2 else None)
        s.add("clap", start + 2)
        _hats(s, rng, start, rolls[since % 3])
        if since % 4 == 1:
            s.add("openhat", start + 1.5, beats=0.5, vel=0.6)


def _synthwave(s: _Score, rng: np.random.Generator) -> None:
    chords = _pick(rng, ((0, 5, 2, 6), (0, 6, 5, 6), (0, 3, 5, 4), (0, 5, 3, 4), (0, 2, 6, 3), (0, 6, 3, 5)))
    octaves = _pick(rng, ((0, 0, 0, 0, 0, 0, 0, 0), (0, 12, 0, 12, 0, 12, 0, 12), (0, 0, 12, 0, 0, 0, 12, 0),
                          (0, 0, 0, 12, 0, 0, 12, 12)))
    order = _pick(rng, ((0, 1, 2, 3), (3, 2, 1, 0), (0, 2, 1, 3), (0, 1, 2, 3, 2, 1), (0, 2, 3, 1, 3, 2)))
    cells = ((8,), (4, 4), (6, 2), (4, 2, 2), (3, 3, 2), (2, 6))
    phrase = _phrase(rng, cells, low=-1, high=8)
    kicks = _pick(rng, ((0, 1, 2, 3), (0, 1, 2, 2.5, 3), (0, 1, 2, 3, 3.75)))
    _lead_in(s, rng, roll="snare")
    for bar in range(s.bars):
        start, since = 4 * bar, bar - s.drop_bar
        chord = chords[since % 4]
        notes = [s.pitch(chord + k, 4) for k in (0, 2, 4, 7)]
        for k in range(3):
            s.add("pad", start, notes[k], 4)
        for k in range(16):
            if since == -1 and k >= 14:
                break
            s.add("arp", start + k / 4, notes[order[k % len(order)]] + 12, 0.25, 1.0 if k % 4 == 0 else 0.7)
        if since < 0:
            continue
        root = 36 + (s.pitch(chord, 2) - 36) % 12
        for k in range(8):
            s.add("bass", start + k / 2, root + octaves[k], 0.5, 1.0 if k % 2 == 0 else 0.7)
        for step, length, degree in phrase[since % 4]:
            s.add("lead", start + step / 4, s.pitch(degree, 5), length / 4)
        for beat in kicks:
            s.add("kick", start + beat)
        s.add("snare", start + 1)
        s.add("snare", start + 3)
        _hats(s, rng, start, {3.5: 0.25} if since % 4 == 1 else {})
        for k in range(4):
            s.add("openhat", start + k + 0.5, beats=0.25, vel=0.35)
        if since % 4 == 3:
            for k, (beat, degree) in enumerate(zip((3.0, 3.25, 3.5, 3.75), (7, 4, 2, 0))):
                s.add("tom", start + beat, s.pitch(degree, 2), vel=0.6 + 0.1 * k)


def _cinematic(s: _Score, rng: np.random.Generator) -> None:
    if s.scale == "phrygian":
        chords = _pick(rng, ((0, 1, 0, 6), (0, 0, 1, 0), (0, 5, 1, 0)))
    else:
        chords = _pick(rng, ((0, 5, 3, 4), (0, 5, 6, 0), (0, 3, 5, 4), (0, 6, 5, 4), (0, 2, 5, 4)))
    ostinato = _pick(rng, ((0, 0, 2, 0, 1, 0, 2, 0), (0, 1, 2, 1, 0, 1, 2, 3), (0, 2, 1, 2, 3, 2, 1, 2),
                           (0, 0, 1, 0, 0, 2, 0, 1), (3, 2, 0, 2, 3, 2, 0, 1)))
    drums = _pick(rng, ((0.75, 1.5, 3.5), (1.5, 2.75, 3.5), (0.5, 1.5, 3.25, 3.5), (1.75, 2.5, 3.5), (0.75, 2.75)))
    melody = _phrase(rng, ((8,), (4, 4), (6, 2), (2, 6)), low=0, high=7)
    drop = 4 * s.drop_bar
    low = 36 + s.root                                      # the drums are tuned: the root, its fifth and octave
    fifth, high = low + 7, low + 12
    s.add("riser", max(drop - 8, 0), beats=min(8, drop))
    s.add("swell", drop - 4, beats=4)
    s.add("impact", drop)
    for bar in range(s.bars):
        start, since = 4 * bar, bar - s.drop_bar
        chord = chords[since % 4]
        notes = [s.pitch(chord + k, 3) for k in (0, 2, 4, 7)]
        rise = (bar + 1) / s.drop_bar if since < 0 else 1.0
        for k in range(8 if since < 0 else 16):
            step = 0.5 if since < 0 else 0.25
            if since == -1 and k * step >= 3.5:
                break
            s.add("ostinato", start + k * step, notes[ostinato[k % 8]] + 12, step, (0.35 + 0.65 * rise)
                  * (1.0 if k % (4 if since >= 0 else 2) == 0 else 0.75))
        if since < 0:
            s.add("drone", start, s.pitch(0, 2), 3.5 if since == -1 else 4, 0.4 + 0.4 * rise)
            for beat in range(4):
                if not (since == -1 and beat >= 2):
                    s.add("tick", start + beat, vel=0.5 + 0.4 * rise)
            s.add("heart", start, low, vel=0.3 + 0.3 * rise)
            if since == -1:                                  # the roll into the drop: eighths, then sixteenths
                hits = (2, 2.5, 2.75, 3, 3.125, 3.25, 3.375)
                for k, beat in enumerate(hits):
                    s.add("taiko", start + beat, high, vel=0.25 + 0.55 * k / len(hits))
            continue
        for k in (0, 2, 4):
            s.add("brass", start, s.pitch(chord + k, 3), 4)
        for step, length, degree in melody[since % 4]:
            s.add("horn", start + step / 4, s.pitch(degree, 4), length / 4)
        s.add("braam", start, 36 + (s.pitch(chord, 2) - 36) % 12, 3.5, 1.0 if since % 2 == 0 else 0.6)
        s.add("boom", start, vel=1.0 if since % 2 == 0 else 0.75)
        for beat, hard in enumerate((1.0, 0.7, 0.9, 0.7)):
            s.add("taiko", start + beat, low, vel=hard)
        for beat in drums:
            if beat % 1:
                s.add("taiko", start + beat, fifth, vel=0.5)
        for k in range(8):
            s.add("tick", start + k / 2, vel=0.9 if k % 2 == 0 else 0.45)
        if since % 4 == 0:
            s.add("crash", start, beats=4)
        if since % 4 == 3:
            for k, beat in enumerate((3.25, 3.5, 3.75)):
                s.add("taiko", start + beat, high, vel=0.6 + 0.15 * k)


# The chorus of "Jingle Bells" (James Pierpont, 1857; public domain): a tuple per bar of (beat, beats, degree of the
# major scale), and the chord under each bar.
_JINGLE_EEE = ((0, 1, 2), (1, 1, 2), (2, 2, 2))
_JINGLE_WAY = (((0, 1, 2), (1, 1, 4), (2, 1.5, 0), (3.5, 0.5, 1)), ((0, 4, 2),))
_JINGLE_FUN = (((0, 1, 3), (1, 1, 3), (2, 1.5, 3), (3.5, 0.5, 3)),
               ((0, 1, 3), (1, 1, 2), (2, 1, 2), (3, 0.5, 2), (3.5, 0.5, 2)))
_JINGLE = (_JINGLE_EEE, _JINGLE_EEE, *_JINGLE_WAY, *_JINGLE_FUN,
           ((0, 1, 2), (1, 1, 1), (2, 1, 1), (3, 1, 2)), ((0, 2, 1), (2, 2, 4)),
           _JINGLE_EEE, _JINGLE_EEE, *_JINGLE_WAY, *_JINGLE_FUN,
           ((0, 1, 4), (1, 1, 4), (2, 1, 3), (3, 1, 1)), ((0, 4, 0),))
_JINGLE_CHORDS = (0, 0, 0, 0, 3, 0, 1, 4, 0, 0, 0, 0, 3, 0, 4, 0)


def _christmas(s: _Score, rng: np.random.Generator) -> None:
    octave = 5 if s.root < 6 else 4
    # The tune is fixed; the seed picks the key, the glockenspiel figure round it, the kick's turn and the stabs.
    figure = [int(k) for k in rng.integers(4, size=8)]
    turn = _pick(rng, ((0, 1, 2, 3, 3.5), (0, 1, 2, 2.5, 3), (0, 1, 1.75, 2, 3), (0, 1, 2, 2.75, 3.5),
                       (0, 1, 2, 3, 3.75)))
    stabs = _pick(rng, ((0.5, 1.5, 2.5, 3.5), (0.5, 1.5, 2.5, 3, 3.5), (0.5, 1.5, 2.75, 3.5), (0.75, 1.5, 2.5, 3.5)))
    bounce = int(_pick(rng, (0, 4)))                    # the bass's last note of the bar: the root or the fifth
    _lead_in(s, rng, hats=0.2, roll="sleigh", roll_vel=0.9)
    s.add("clap", 4 * s.drop_bar)
    drop_bars = int(s.total_beats / 4 + 1e-6) - s.drop_bar
    for bar in range(s.bars):
        start, since = 4 * bar, bar - s.drop_bar
        if since < 0:
            # The build sings "oh what fun it is to ride", so that the drop lands on "jingle bells".
            index = since + 8 if since >= (-8 if s.drop_bar >= 8 else -4) else None
        elif drop_bars >= 3 and since >= drop_bars - 2:
            index = (16 - (drop_bars - since)) % 16      # finish on "one horse open sleigh"
        else:
            index = since % 16
        chord = 0 if index is None else _JINGLE_CHORDS[index]
        for k in range(8):
            s.add("sleigh", start + k / 2, vel=(1.0 if k % 2 == 0 else 0.65) * (0.8 if since < 0 else 1.0))
        for degree in (chord, chord + 2, chord + 4):
            s.add("pad", start, s.pitch(degree, octave - 1), 4)
        if index is None:                                # an opening run up the chord
            for k, degree in enumerate((0, 2, 4, 7, 4, 7, 9, 11)):
                s.add("arp", start + k / 2, s.pitch(degree, octave), 0.5, 0.9)
            continue
        for beat, length, degree in _JINGLE[index]:
            s.add("melody", start + beat, s.pitch(degree, octave), length,
                  (1.0 if beat % 1 == 0 else 0.85) * (0.8 if since < 0 else 1.0))
            if since >= 0:
                s.add("brass", start + beat, s.pitch(degree, octave - 1), length)
        if since < 0:
            continue
        for k, pick in enumerate(figure):
            s.add("arp", start + k / 2 + 0.25, s.pitch(chord + (0, 2, 4, 7)[pick], octave), 0.25, 0.8)
        for beat in turn if since % 4 == 3 else (0, 1, 2, 3):
            s.add("kick", start + beat, vel=1.0 if beat % 1 == 0 else 0.85)
        s.add("clap", start + 1)
        s.add("clap", start + 3)
        for beat in (0, 1, 2, 3):
            s.add("openhat", start + beat + 0.5, beats=0.3, vel=0.75)
            s.add("hat", start + beat + 0.25, vel=0.4)
            s.add("hat", start + beat + 0.75, vel=0.5)
            s.add("bass", start + beat + 0.5, s.bass(chord + (bounce if beat == 3 else 0)), 0.38)
        for beat in stabs:
            for degree in (chord, chord + 2, chord + 4):
                s.add("stab", start + beat, s.pitch(degree, octave - 1), 0.25, 0.9)


_WRITERS = {"phonk": _phonk, "trap": _trap, "synthwave": _synthwave, "cinematic": _cinematic, "christmas": _christmas}


# --------------------------------------------------------------------------- building blocks
def _hz(midi: float) -> float:
    return 440.0 * 2.0 ** ((midi - 69) / 12)


@lru_cache(maxsize=None)
def _sos(kind: str, low: float, high: float = 0.0, order: int = 2) -> np.ndarray:
    return butter(order, [low, high] if high else low, kind, fs=SR, output="sos")


def _filter(x: np.ndarray, kind: str, low: float, high: float = 0.0, order: int = 2) -> np.ndarray:
    return sosfilt(_sos(kind, float(low), float(high), order), x)


def _time(seconds: float) -> np.ndarray:
    return np.arange(max(int(round(seconds * SR)), 2)) / SR


def _shape(x: np.ndarray, attack: float = 0.002, release: float = 0.008) -> np.ndarray:
    """Fade both ends to exactly zero, so no note or hit can click."""
    n = x.shape[-1]
    a, r = min(int(attack * SR), n // 2), min(int(release * SR), n // 2)
    out = np.array(x, dtype=float)
    out[..., :a] *= np.linspace(0.0, 1.0, a, endpoint=False)
    out[..., n - r:] *= np.linspace(1.0, 0.0, r)
    return out


_TABLE = 4096


@lru_cache(maxsize=None)
def _table(wave: str, partials: int) -> np.ndarray:
    """One cycle of a saw or square holding only the first `partials` harmonics, so it cannot alias."""
    k = np.arange(1, partials + 1, 1 if wave == "saw" else 2)
    spectrum = np.zeros(_TABLE // 2 + 1, complex)
    spectrum[k] = -0.5j * _TABLE * (2 if wave == "saw" else 4) / np.pi / k
    cycle = np.fft.irfft(spectrum, _TABLE)
    return np.append(cycle, cycle[0])


def _osc(wave: str, freq, n: int, phase: float = 0.0) -> np.ndarray:
    """A band-limited oscillator; `freq` is in Hz, one number or one per sample."""
    freq = np.broadcast_to(np.asarray(freq, dtype=float), (n,))
    table = _table(wave, int(min(max(0.45 * SR / float(freq.max()), 1), _TABLE // 4)))
    position = ((phase + (np.cumsum(freq) - freq[0]) / SR) % 1.0) * _TABLE
    index = position.astype(int)
    index = np.minimum(index, _TABLE - 1)
    return table[index] + (position - index) * (table[index + 1] - table[index])


def _saturate(x: np.ndarray, drive: float) -> np.ndarray:
    """Soft clipping at four times the sample rate, so the new harmonics do not fold back down."""
    up = resample_poly(x, 4, 1, axis=-1)
    return resample_poly(np.tanh(drive * up) / np.tanh(drive), 1, 4, axis=-1)[..., :x.shape[-1]]


def _clip(x: np.ndarray, ceiling: float) -> np.ndarray:
    """A clipper for drum peaks: untouched below 70% of `ceiling`, rounded off above it; oversampled."""
    knee = 0.7 * ceiling
    up = resample_poly(x, 4, 1, axis=-1)
    over = np.maximum(np.abs(up) - knee, 0.0)
    up = np.sign(up) * (np.minimum(np.abs(up), knee) + (ceiling - knee) * np.tanh(over / (ceiling - knee)))
    return resample_poly(up, 1, 4, axis=-1)[..., :x.shape[-1]]


# --------------------------------------------------------------------------- instruments (mono or (2, n), peak near 1)
def _kick(rng, *, base: float = 49.0, punch: float = 150.0, decay: float = 0.11, drive: float = 2.2) -> np.ndarray:
    t = _time(3.2 * decay)
    pitch = base + punch * np.exp(-t / 0.016) + 60 * np.exp(-t / 0.06)
    body = np.sin(2 * np.pi * np.cumsum(pitch) / SR) * np.exp(-t / decay)
    click = _filter(rng.standard_normal(t.size), "bandpass", 1500, 6000) * np.exp(-t / 0.003)
    return _shape(_saturate(body * np.minimum(t / 0.001, 1.0), drive) + 0.35 * click, 0.0008, 0.03)


def _clap(rng) -> np.ndarray:
    t = _time(0.32)
    env = sum(np.where(t >= at, np.exp(-np.maximum(t - at, 0) / 0.005), 0.0) * np.minimum(np.abs(t - at) / 0.0006, 1.0)
              for at in (0.0, 0.009, 0.019))
    env = env * 0.8 + np.where(t >= 0.027, np.exp(-np.maximum(t - 0.027, 0) / 0.075), 0.0) * np.clip(
        (t - 0.027) / 0.001, 0, 1)
    noise = rng.standard_normal((2, t.size))
    noise = 0.75 * noise[:1] + 0.25 * noise            # mostly centered, a little wide
    return _shape(0.55 * _filter(noise, "bandpass", 900, 4200) * env, 0.0005, 0.02)


def _phonk_kick(rng) -> np.ndarray:
    """A beater click, a knock that falls from 370 Hz, then a long driven body settling at 52 Hz."""
    t = _time(0.34)
    pitch = 52 + 110 * np.exp(-t / 0.032) + 210 * np.exp(-t / 0.006)
    level = np.exp(-np.maximum(t - 0.075, 0) / 0.085) * np.minimum(t / 0.0008, 1.0)
    body = _saturate(np.sin(2 * np.pi * np.cumsum(pitch) / SR), 2.8) * level
    click = _filter(rng.standard_normal(t.size), "bandpass", 2000, 7000) * np.exp(-t / 0.004)
    out = _shape(body + 0.6 * click, 0.0006, 0.04)
    return out / np.abs(out).max()


def _phonk_clap(rng) -> np.ndarray:
    """A clap stacked on a snare: bright wide noise over a 190 Hz thwack, driven so that it stays thick."""
    t = _time(0.36)
    env = sum(np.where(t >= at, np.exp(-np.maximum(t - at, 0) / 0.006), 0.0) * np.clip((t - at) / 0.0004, 0, 1)
              for at in (0.0, 0.01, 0.02))
    env = env + np.where(t >= 0.028, np.exp(-np.maximum(t - 0.028, 0) / 0.09), 0.0) * np.clip((t - 0.028) / 0.001, 0, 1)
    noise = rng.standard_normal((2, t.size))
    noise = 0.55 * noise[:1] + 0.45 * noise            # wide: the two sides only partly agree
    crack = _filter(noise, "bandpass", 1100, 9000) * env + 0.35 * _filter(noise, "highpass", 6000) * np.exp(-t / 0.07)
    thwack = np.sin(2 * np.pi * np.cumsum(190 + 170 * np.exp(-t / 0.008)) / SR) * np.exp(-t / 0.055)
    out = 0.8 * crack + 0.75 * thwack * np.minimum(t / 0.0006, 1.0)
    out = _filter(_saturate(out / np.abs(out).max(), 2.6), "lowpass", 12000, order=3)     # thick, not fizzy
    out = _shape(out, 0.0004, 0.05)
    return out / np.abs(out).max()


def _sleigh(rng) -> np.ndarray:
    """One shake of a strap of sleigh bells: several small bells struck a few milliseconds apart."""
    t = _time(0.2)
    out = np.zeros(t.size)
    for at in (0.0, 0.009, 0.021, 0.034):
        env = np.where(t >= at, np.exp(-np.maximum(t - at, 0) / 0.045), 0.0) * np.clip((t - at) / 0.001, 0, 1)
        for freq in (2350.0, 3140.0, 4250.0, 5600.0, 7300.0):
            out += env * np.sin(2 * np.pi * freq * rng.uniform(0.97, 1.03) * t + rng.uniform(0, 2 * np.pi))
    out += 2.0 * _filter(rng.standard_normal(t.size), "highpass", 6500) * np.exp(-t / 0.05)
    out = _shape(_filter(out, "highpass", 2000), 0.001, 0.02)
    return out / np.abs(out).max()


def _glock(freq: float, seconds: float) -> np.ndarray:
    """A struck metal bar: the note, and the two out-of-tune overtones that make it ring like a glockenspiel."""
    t = _time(min(seconds + 0.45, 1.2))
    tone = np.sin(2 * np.pi * freq * t) * np.exp(-t / 0.38)
    for ratio, level, decay in ((2.76, 0.35, 0.09), (5.4, 0.15, 0.04)):
        if ratio * freq < 0.45 * SR:
            tone += level * np.sin(2 * np.pi * ratio * freq * t) * np.exp(-t / decay)
    out = _shape(tone, 0.0012, 0.1)
    return 0.8 * out / np.abs(out).max()


def _warm_bass(freq: float, seconds: float) -> np.ndarray:
    """A round sine with a soft saw an octave up, so small speakers hear it too."""
    t = _time(seconds + 0.03)
    tone = np.sin(2 * np.pi * freq * t) + 0.45 * _filter(_osc("saw", 2 * freq, t.size), "lowpass", 700)
    return 0.7 * _shape(_saturate(tone * np.exp(-t / 0.5), 1.4), 0.006, 0.03)


def _snare(rng) -> np.ndarray:
    t = _time(0.28)
    tone = np.sin(2 * np.pi * np.cumsum(185 + 90 * np.exp(-t / 0.015)) / SR) * np.exp(-t / 0.07)
    noise = _filter(rng.standard_normal(t.size), "bandpass", 1200, 7500) * np.exp(-t / 0.085)
    return _shape(0.75 * tone + 0.55 * noise, 0.001, 0.02)


def _hat(rng, decay: float = 0.022, length: float = 0.0) -> np.ndarray:
    t = _time(length or 6 * decay)
    noise = _filter(rng.standard_normal(t.size), "bandpass", 6000, 12500, order=3)
    metal = sum(_osc("square", f, t.size, rng.random()) for f in (3150.0, 4470.0, 5260.0))
    return _shape((0.8 * noise + 0.08 * _filter(metal, "highpass", 6000)) * np.exp(-t / decay), 0.001, 0.01)


def _cowbell(freq: float, seconds: float) -> np.ndarray:
    """The drum-machine cowbell, two squares about 1.48 apart, tuned to the note."""
    t = _time(min(max(seconds, 0.12) + 0.05, 0.42))
    raw = _osc("square", freq, t.size) + 0.6 * _osc("square", freq * 800 / 540, t.size, 0.25)
    raw = _filter(raw, "bandpass", 0.8 * freq, min(5.0 * freq, 9000.0), order=1)
    env = (0.5 * np.exp(-t / 0.025) + 0.5 * np.exp(-t / 0.2)) * np.minimum(t / 0.0015, 1.0)
    return 0.8 * _shape(_saturate(raw * env, 1.8), 0.0015, 0.025)


def _bell(freq: float, seconds: float) -> np.ndarray:
    t = _time(min(seconds + 0.35, 0.9))
    depth = float(np.clip(SR / (8 * freq) - 2, 0.3, 2.2))      # high notes get fewer sidebands, to stay under Nyquist
    index = depth * np.exp(-t / 0.09) + 0.25
    tone = np.sin(2 * np.pi * freq * t + index * np.sin(2 * np.pi * 3 * freq * t))
    tone += 0.25 * np.sin(2 * np.pi * 2 * freq * t) * np.exp(-t / 0.15)
    return 0.7 * _shape(tone * np.exp(-t / 0.32), 0.002, 0.08)


def _saws(rng, freq: float, seconds: float, *, cutoff: float, attack: float, release: float,
          detune: float = 0.007) -> np.ndarray:
    """Three detuned saws a side: pads, brass and strings."""
    n = _time(seconds + release).size
    sides = [sum(_osc("saw", freq * (1 + detune * k + 0.0015 * side), n, rng.random()) for k in (-1, 0, 1))
             for side in (-1, 1)]
    return 0.3 * _shape(_filter(np.stack(sides), "lowpass", cutoff), attack, release)


def _pluck(freq: float, seconds: float, *, bright: float, dark: float, decay: float) -> np.ndarray:
    """A saw whose top end dies away faster than the note."""
    t = _time(seconds + 0.03)
    raw = _osc("saw", freq, t.size) + 0.5 * _osc("saw", freq * 1.004, t.size, 0.08)
    open_ = np.exp(-t / (decay / 2))
    tone = open_ * _filter(raw, "lowpass", bright) + (1 - open_) * _filter(raw, "lowpass", dark)
    return 0.6 * _shape(tone * np.exp(-t / decay), 0.003, 0.02)


def _lead(freq: float, seconds: float, *, cutoff: float = 3800.0, attack: float = 0.02) -> np.ndarray:
    t = _time(seconds + 0.08)
    vibrato = freq * (1 + 0.006 * np.clip((t - 0.15) / 0.25, 0, 1) * np.sin(2 * np.pi * 5.3 * t))
    raw = _osc("saw", vibrato, t.size) + 0.7 * _osc("square", vibrato * 1.003, t.size, 0.3)
    return 0.4 * _shape(_filter(raw, "lowpass", cutoff), attack, 0.08)


def _tom(rng, midi: int) -> np.ndarray:
    t = _time(0.4)
    body = np.sin(2 * np.pi * np.cumsum(_hz(midi) * (1 + 0.9 * np.exp(-t / 0.035))) / SR) * np.exp(-t / 0.13)
    return _shape(body + 0.15 * _filter(rng.standard_normal(t.size), "lowpass", 2500) * np.exp(-t / 0.03), 0.001, 0.05)


def _taiko(rng, midi: int) -> np.ndarray:
    t = _time(0.7)
    body = np.sin(2 * np.pi * np.cumsum(_hz(midi) * (1 + 0.8 * np.exp(-t / 0.025))) / SR) * np.exp(-t / 0.17)
    skin = _filter(rng.standard_normal((2, t.size)), "bandpass", 150, 2600) * np.exp(-t / 0.05)
    return _shape(_saturate(body * np.minimum(t / 0.001, 1.0), 2.0) + 0.45 * skin, 0.0008, 0.08)


def _boom(rng, freq: float) -> np.ndarray:
    """A sub hit that falls onto `freq`."""
    t = _time(1.6)
    body = np.sin(2 * np.pi * np.cumsum(freq + 90 * np.exp(-t / 0.05)) / SR) * np.exp(-t / 0.45)
    crack = _filter(rng.standard_normal(t.size), "lowpass", 3500) * np.exp(-t / 0.05)
    return _shape(_saturate(body * np.minimum(t / 0.002, 1.0), 1.8) + 0.2 * crack, 0.001, 0.25)


def _braam(rng, freq: float, seconds: float) -> np.ndarray:
    """Low brass that snarls open: detuned saws and their octave, the filter swelling, then driven."""
    t = _time(seconds)
    sides = []
    for side in (-1, 1):
        raw = sum(_osc("saw", freq * m * (1 + d + 0.002 * side), t.size, rng.random())
                  for m, d in ((1, -0.006), (1, 0.006), (2, 0.004), (3, -0.003)))
        opening = np.clip(t / 0.25, 0, 1) * np.exp(-np.maximum(t - 0.25, 0) / 0.7)
        sides.append((1 - opening) * _filter(raw, "lowpass", 260) + opening * _filter(raw, "lowpass", 2400))
    env = np.minimum(t / 0.03, 1.0) * (0.45 + 0.55 * np.exp(-t / 0.8))
    return _shape(_saturate(0.45 * np.stack(sides) * env, 2.0), 0.01, 0.15)


def _crash(rng, seconds: float) -> np.ndarray:
    t = _time(min(seconds, 2.5))
    noise = _filter(rng.standard_normal((2, t.size)), "bandpass", 3000, 15000)
    return _shape(0.7 * noise * np.exp(-t / 0.55), 0.002, 0.2)


def _riser(rng, seconds: float) -> np.ndarray:
    """Noise and a tone that climb and swell to their end."""
    t = _time(seconds)
    progress = t / t[-1]
    noise = rng.standard_normal((2, t.size))
    bands = [_filter(noise, "bandpass", low, 2.2 * low) for low in (300, 700, 1600, 3600, 6500)]
    position = progress * (len(bands) - 1)
    swept = sum(band * np.clip(1 - np.abs(position - k), 0, 1) for k, band in enumerate(bands))
    tone = _osc("saw", 110.0 * 8.0 ** progress, t.size)
    return _shape((0.6 * swept + 0.12 * _filter(tone, "lowpass", 3000)) * progress ** 2, 0.01, 0.006)


def _swell(rng, seconds: float) -> np.ndarray:
    """A cymbal played backwards."""
    t = _time(seconds)
    noise = _filter(rng.standard_normal((2, t.size)), "bandpass", 2500, 14000)
    return _shape(0.7 * noise * np.exp((t - t[-1]) / (0.22 * seconds)), 0.01, 0.008)


def _bass808(notes: list[_Note], spb: float, n: int, *, drive: float, decay: float) -> np.ndarray:
    """One continuous voice: a sine that knocks on each new note, or glides there, then gets driven."""
    freq, amp = np.full(n, 55.0), np.zeros(n)
    notes = sorted(notes, key=lambda note: note.beat)
    previous = 55.0
    for i, note in enumerate(notes):
        a = int(round(note.beat * spb * SR))
        following = notes[i + 1] if i + 1 < len(notes) else None
        b = int(round((note.beat + note.beats) * spb * SR))
        if following is not None:
            b = min(b, int(round(following.beat * spb * SR)))
        b = min(b, n)
        if b - a < 2:
            continue
        t = np.arange(b - a) / SR
        target = _hz(note.midi)
        level = amp[a - 1] if a else 0.0
        if note.slide:
            freq[a:b] = target * (previous / target) ** np.exp(-t / 0.045)
            env = level * np.exp(-t / decay)
        else:
            freq[a:b] = target * (1 + 0.7 * np.exp(-t / 0.012))
            env = note.vel * np.exp(-t / decay)
            attack = min(int(0.004 * SR), b - a)
            env[:attack] = level + (env[:attack] - level) * np.linspace(0.0, 1.0, attack, endpoint=False)
        if not (following is not None and following.slide and b < n):
            release = min(int(0.018 * SR), b - a)
            env[-release:] *= np.linspace(1.0, 0.0, release)
        amp[a:b], previous = env, target
    sine = np.sin(2 * np.pi * np.cumsum(freq) / SR)
    return _filter(_saturate(sine * amp, drive), "lowpass", 3000)


# --------------------------------------------------------------------------- effects and buses
def _play(s: _Score, part: str, voice, gain: float = 1.0, pan: float = 0.0, choke: bool = False) -> np.ndarray:
    """Every note of a part, played by `voice(note)` into a stereo bus the length of the track.

    With `choke` a hit cuts off the one still ringing, so two low drum bodies never fight each other.
    """
    out = np.zeros((2, s.samples))
    sides = gain * np.array([[1.0 - max(pan, 0.0)], [1.0 + min(pan, 0.0)]])
    notes = s.parts.get(part, [])
    if choke:
        notes = sorted(notes, key=lambda note: note.beat)
    for i, note in enumerate(notes):
        sound = np.atleast_2d(voice(note)) * note.vel
        start = int(round(note.beat * s.spb * SR))
        length = min(sound.shape[1], s.samples - start)
        if choke and i + 1 < len(notes):
            room = int(round(notes[i + 1].beat * s.spb * SR)) - start
            if room < length:
                length, fade = room, min(int(0.004 * SR), room)
                sound = np.array(sound[:, :length])
                sound[:, length - fade:] *= np.linspace(1.0, 0.0, fade)
        if length > 0:
            out[:, start:start + length] += sides * sound[:, :length]
    return out


@lru_cache(maxsize=8)
def _impulse(seconds: float, damping: float, gated: bool) -> np.ndarray:
    """A made-up room: decorrelated decaying noise. `gated` holds it level and then shuts it."""
    t = _time(seconds)
    noise = _filter(np.random.default_rng(7).standard_normal((2, t.size)), "lowpass", damping)
    if gated:
        env = np.clip((seconds - t) / 0.04, 0, 1) * np.exp(-t / (2 * seconds))
    else:
        env = np.exp(-6.9 * t / seconds)
    ir = _shape(_filter(noise, "highpass", 250) * env, 0.004, 0.02)
    ir = np.concatenate([np.zeros((2, int(0.012 * SR))), ir], axis=1)
    return ir / np.sqrt(np.sum(ir ** 2, axis=1, keepdims=True))


def _reverb(x: np.ndarray, seconds: float, wet: float, *, damping: float = 6000.0, gated: bool = False) -> np.ndarray:
    return wet * oaconvolve(x, _impulse(seconds, damping, gated), axes=-1)[:, :x.shape[1]]


def _echo(x: np.ndarray, seconds: float, level: float, repeats: int = 4) -> np.ndarray:
    """The repeats alone, bouncing from side to side."""
    out = np.zeros_like(x)
    step = int(round(seconds * SR))
    for k in range(1, repeats + 1):
        if k * step >= x.shape[1]:
            break
        out[:, k * step:] += level ** k * (x[::-1] if k % 2 else x)[:, :-k * step]
    return _filter(out, "bandpass", 300, 6000, order=1)


def _duck(s: _Score, part: str, depth: float, hold: float, release: float, attack: float = 0.004,
          gap: float = 0.0) -> np.ndarray:
    """A gain curve that gets out of the way of every hit of `part` (sidechain).

    It starts `attack` seconds early and, with `gap`, is already all the way down that long before the hit.
    """
    attack, gap = int(attack * SR), int(gap * SR)
    fall = np.linspace(1.0, 0.0, int(release * SR)) ** 2
    into = np.linspace(0.0, 1.0, attack - gap, endpoint=False)
    shape = np.concatenate([into, np.ones(gap + int(hold * SR)), fall])
    amount = np.zeros(s.samples + attack)
    for note in s.parts.get(part, []):
        start = int(round(note.beat * s.spb * SR))      # `amount` begins `attack` samples early
        piece = amount[start:start + shape.size]
        np.maximum(piece, shape[:piece.size], out=piece)
    return 1.0 - depth * amount[attack:]


def _open_up(s: _Score, x: np.ndarray, low: float, high: float, level: float = 0.85) -> np.ndarray:
    """Through the build, a low-pass that opens from `low` to `high` Hz and a little extra level; then clear."""
    end = min(int(round(4 * s.drop_bar * s.spb * SR)), s.samples)
    cutoffs = low * (high / low) ** np.linspace(0.0, 1.0, 6)
    position = np.linspace(0.0, 1.0, end, endpoint=False) * (len(cutoffs) - 1)
    swept = np.zeros((2, end))
    for k, cutoff in enumerate(cutoffs):
        swept += _filter(x[:, :end], "lowpass", round(float(cutoff)), order=4) * np.clip(1 - np.abs(position - k), 0, 1)
    swept *= np.linspace(level, 1.0, end)
    out = x.copy()
    blend = min(int(0.005 * SR), end)
    swept[:, end - blend:] += (x[:, end - blend:end] - swept[:, end - blend:]) * np.linspace(0.0, 1.0, blend)
    out[:, :end] = swept
    return out


def _gap(s: _Score, beats: float) -> np.ndarray:
    """A gain that cuts to silence for the last `beats` before the drop."""
    gain = np.ones(s.samples)
    end = min(int(round(4 * s.drop_bar * s.spb * SR)), s.samples)
    start = max(end - int(round(beats * s.spb * SR)), 0)
    fade = int(0.008 * SR)
    gain[start:end] = 0.0
    gain[start:start + fade] = np.linspace(1.0, 0.0, fade)
    back = int(0.002 * SR)
    gain[end - back:end] = np.linspace(0.0, 1.0, back, endpoint=False)
    return gain


# --------------------------------------------------------------------------- the mixes
def _stems(s: _Score) -> dict[str, np.ndarray]:
    """The track as separate (2, n) buses, already at their levels in the mix."""
    rng = np.random.default_rng([s.seed % 2 ** 63, 1])
    stems = _MIXES[s.kind](s, rng)
    gap = _gap(s, 0.25 if s.kind == "synthwave" else 0.5)
    return {name: bus * gap for name, bus in stems.items()}


def _one_shot(sound: np.ndarray):
    return lambda note: sound


def _drum_bus(s: _Score, rng, levels: dict[str, float], kick: np.ndarray | None = None,
              claps: list[np.ndarray] | None = None) -> dict[str, np.ndarray]:
    """Kick, clap or snare, and hats, which most styles share. A kick or claps of its own replace the plain ones."""
    hats = [_hat(rng) for _ in range(5)]
    own = claps is not None
    claps = claps if own else [_clap(rng) for _ in range(3)]
    buses = {
        "kick": _play(s, "kick", _one_shot(_kick(rng) if kick is None else kick), levels["kick"], choke=own),
        "clap": _play(s, "clap", lambda note: _pick(rng, claps), levels.get("clap", 0.0)),
        "hats": _play(s, "hat", lambda note: _pick(rng, hats), levels["hat"], pan=0.15)
        + _play(s, "openhat", lambda note: _hat(rng, 0.11, note.beats * s.spb), levels["hat"], pan=-0.2),
    }
    # On the drop only the crack and knock of the boom: its sub would sit on the bass's own note and cancel part of it.
    impact = _shape(_filter(_boom(rng, _hz(s.bass(0))), "highpass", 150, order=4), 0.001, 0.05)
    buses["fx"] = (_play(s, "riser", lambda note: _riser(rng, note.beats * s.spb), levels.get("riser", 0.2))
                   + _play(s, "impact", _one_shot(impact), levels.get("impact", 0.45))
                   + _play(s, "crash", lambda note: _crash(rng, note.beats * s.spb), levels.get("crash", 0.14)))
    return buses


def _mix_phonk(s: _Score, rng) -> dict[str, np.ndarray]:
    # The drums lead: the 808 lets go just before each kick and stays down while it hits, and the riff ducks under
    # both the kick and the clap.
    claps = [_phonk_clap(rng) for _ in range(3)]
    buses = _drum_bus(s, rng, {"kick": 1.0, "clap": 0.95, "hat": 0.45, "impact": 0.5, "crash": 0.18},
                      _phonk_kick(rng), claps)
    buses["clap"] = buses["clap"] + _reverb(buses["clap"], 0.35, 0.16, damping=9000)
    bass = _bass808(s.parts.get("808", []), s.spb, s.samples, drive=3.2, decay=0.9)
    buses["bass"] = 0.34 * np.stack([bass, bass]) * _duck(s, "kick", 0.98, 0.09, 0.11, attack=0.065, gap=0.03)
    bell = _play(s, "cowbell", lambda note: _cowbell(_hz(note.midi), note.beats * s.spb), 0.25)
    bell = bell + _echo(bell, 0.75 * s.spb, 0.3, 3) + _reverb(bell, 1.1, 0.16)
    buses["lead"] = (_open_up(s, bell, 900, 8000, level=0.7) * _duck(s, "kick", 0.55, 0.05, 0.12, attack=0.03, gap=0.012)
                     * _duck(s, "clap", 0.72, 0.07, 0.12, attack=0.03, gap=0.012))
    return buses


def _mix_trap(s: _Score, rng) -> dict[str, np.ndarray]:
    buses = _drum_bus(s, rng, {"kick": 0.85, "clap": 0.85, "hat": 0.36, "impact": 0.45},
                      _kick(rng, base=50.0, punch=130.0, decay=0.07, drive=1.8))
    bass = _bass808(s.parts.get("808", []), s.spb, s.samples, drive=2.4, decay=1.6)
    buses["bass"] = 0.42 * np.stack([bass, bass]) * _duck(s, "kick", 0.94, 0.065, 0.09)
    bell = _play(s, "bell", lambda note: _bell(_hz(note.midi), note.beats * s.spb), 0.27)
    bell = bell + _echo(bell, s.spb, 0.35) + _reverb(bell, 2.2, 0.3)
    pad = _play(s, "pad", lambda note: _saws(rng, _hz(note.midi), note.beats * s.spb, cutoff=1300, attack=0.08,
                                              release=0.15), 0.2)
    buses["lead"] = _open_up(s, bell, 1000, 8000)
    buses["pad"] = _open_up(s, pad + _reverb(pad, 1.8, 0.2), 600, 1800) * _duck(s, "kick", 0.5, 0.05, 0.15)
    return buses


def _mix_synthwave(s: _Score, rng) -> dict[str, np.ndarray]:
    buses = _drum_bus(s, rng, {"kick": 0.8, "hat": 0.2, "impact": 0.35},
                      _kick(rng, base=52.0, punch=110.0, decay=0.1, drive=1.5))
    snares = [_snare(rng) for _ in range(3)]
    snare = _play(s, "snare", lambda note: _pick(rng, snares), 0.48)
    snare = snare + _reverb(snare, 0.28, 0.85, gated=True)
    toms = _play(s, "tom", lambda note: _tom(rng, note.midi), 0.4)
    buses["snare"] = snare + toms + _reverb(toms, 1.0, 0.25)
    pump = _duck(s, "kick", 0.6, 0.04, 0.22)
    buses["bass"] = _play(s, "bass", lambda note: _pluck(_hz(note.midi), note.beats * s.spb, bright=1800, dark=380,
                                                         decay=0.3)
                          + 0.55 * _shape(np.sin(2 * np.pi * _hz(note.midi) * _time(note.beats * s.spb + 0.03)),
                                          0.004, 0.02), 0.4) * pump
    pad = _play(s, "pad", lambda note: _saws(rng, _hz(note.midi), note.beats * s.spb, cutoff=2600, attack=0.12,
                                              release=0.25), 0.2)
    arp = _play(s, "arp", lambda note: _pluck(_hz(note.midi), note.beats * s.spb, bright=5000, dark=900,
                                               decay=0.12), 0.4, pan=-0.2)
    lead = _play(s, "lead", lambda note: _lead(_hz(note.midi), note.beats * s.spb), 0.32, pan=0.1)
    buses["pad"] = _open_up(s, pad + _reverb(pad, 2.0, 0.25), 900, 4000, level=1.3) * pump
    buses["arp"] = _open_up(s, arp + _echo(arp, 0.75 * s.spb, 0.35), 1100, 7000, level=1.3)
    buses["lead"] = lead + _echo(lead, 0.75 * s.spb, 0.35) + _reverb(lead, 1.8, 0.22)
    return buses


def _mix_cinematic(s: _Score, rng) -> dict[str, np.ndarray]:
    taikos = {midi: [_taiko(rng, midi) for _ in range(2)] for midi in {n.midi for n in s.parts.get("taiko", [])}}
    taiko = _play(s, "taiko", lambda note: _pick(rng, taikos[note.midi]), 0.6)
    heart = _play(s, "heart", _one_shot(_tom(rng, 36 + s.root)), 0.5)
    tick = _play(s, "tick", _one_shot(_hat(rng, 0.008)), 0.14, pan=0.25)
    drums = taiko + heart + _reverb(taiko + heart, 1.8, 0.22, damping=3500) + tick + _reverb(tick, 0.9, 0.3)
    boom = sum(_play(s, part, _one_shot(_boom(rng, _hz(s.bass(0)))), 0.55) for part in ("boom", "impact"))
    ostinato = _play(s, "ostinato", lambda note: _saws(rng, _hz(note.midi), 0.7 * note.beats * s.spb, cutoff=3200,
                                                       attack=0.012, release=0.06, detune=0.005), 0.4)
    drone = _play(s, "drone", lambda note: _saws(rng, _hz(note.midi), note.beats * s.spb, cutoff=500, attack=0.4,
                                                  release=0.1), 0.25)
    brass = _play(s, "brass", lambda note: _saws(rng, _hz(note.midi), note.beats * s.spb - 0.1, cutoff=2200,
                                                  attack=0.06, release=0.15), 0.2)
    horn = _play(s, "horn", lambda note: _lead(_hz(note.midi), note.beats * s.spb, cutoff=2600, attack=0.05), 0.3)
    braam = _play(s, "braam", lambda note: _braam(rng, _hz(note.midi), note.beats * s.spb), 0.34)
    effects = (_play(s, "riser", lambda note: _riser(rng, note.beats * s.spb), 0.16)
               + _play(s, "swell", lambda note: _swell(rng, note.beats * s.spb), 0.14)
               + _play(s, "crash", lambda note: _crash(rng, note.beats * s.spb), 0.17))
    return {
        "drums": drums,
        "boom": boom,
        "strings": _open_up(s, ostinato + _reverb(ostinato, 2.0, 0.25), 1100, 7000, level=0.7),
        "drone": drone,
        "brass": brass + horn + _reverb(brass + horn, 2.4, 0.3),
        "braam": braam + _reverb(braam, 2.0, 0.2),
        "fx": effects + _reverb(effects, 2.0, 0.15),
    }


def _mix_christmas(s: _Score, rng) -> dict[str, np.ndarray]:
    claps = [_phonk_clap(rng) for _ in range(3)]
    buses = _drum_bus(s, rng, {"kick": 1.0, "clap": 0.9, "hat": 0.3, "impact": 0.35, "crash": 0.16, "riser": 0.12},
                      _phonk_kick(rng), claps)
    shakes = [_sleigh(rng) for _ in range(6)]
    buses["sleigh"] = _play(s, "sleigh", lambda note: _pick(rng, shakes), 0.6, pan=-0.15)
    tune = (_play(s, "melody", lambda note: _glock(_hz(note.midi + 12), note.beats * s.spb), 0.4)
            + _play(s, "melody", lambda note: _bell(_hz(note.midi), note.beats * s.spb), 0.45)
            + _play(s, "brass", lambda note: _lead(_hz(note.midi), note.beats * s.spb * 0.9), 0.4)
            + _play(s, "arp", lambda note: _glock(_hz(note.midi + 12), note.beats * s.spb), 0.14, pan=0.4))
    # As in phonk, everything else is already out of the way when a drum lands.
    under_clap = _duck(s, "clap", 0.55, 0.06, 0.12, attack=0.025, gap=0.01)
    buses["lead"] = ((tune + _reverb(tune, 1.2, 0.2)) * _duck(s, "kick", 0.55, 0.05, 0.11, attack=0.03, gap=0.012)
                     * under_clap)
    bass = _play(s, "bass", lambda note: _warm_bass(_hz(note.midi), note.beats * s.spb), 0.55)
    buses["bass"] = bass * _duck(s, "kick", 0.98, 0.08, 0.1, attack=0.06, gap=0.028)
    pad = _play(s, "pad", lambda note: _saws(rng, _hz(note.midi), note.beats * s.spb, cutoff=2600, attack=0.04,
                                             release=0.15), 0.16)
    stab = _play(s, "stab", lambda note: _pluck(_hz(note.midi), note.beats * s.spb, bright=7000, dark=1500,
                                                decay=0.12), 0.2)
    buses["chords"] = (_filter(pad, "highpass", 220) * _duck(s, "kick", 0.8, 0.04, 0.2, attack=0.03, gap=0.012)
                       + stab) * under_clap
    return buses


_MIXES = {"phonk": _mix_phonk, "trap": _mix_trap, "synthwave": _mix_synthwave, "cinematic": _mix_cinematic,
          "christmas": _mix_christmas}


def _finish(mix: np.ndarray, clip_db: float = 0.0) -> np.ndarray:
    """No DC or rumble, a little glue on the peaks, faded ends, and a fixed peak well under full scale."""
    out = _filter(mix, "highpass", 27)
    out = out / max(float(np.abs(out).max()), 1e-9)
    if clip_db:
        out = _clip(out, 10 ** (-clip_db / 20))
    out = _saturate(out / max(float(np.abs(out).max()), 1e-9), 1.2)
    out = _shape(out, 0.002, 0.03)
    return (out * (_PEAK / max(float(np.abs(out).max()), 1e-9))).astype(np.float32)


def _energy(audio: np.ndarray, times: list[float]) -> list[float]:
    """Loudness of each beat, 0..1, measured the way editkit.beats does it."""
    mono = audio.mean(axis=0)
    ends = times[1:] + [2 * times[-1] - times[-2] if len(times) > 1 else mono.size / SR]
    spans = (mono[int(a * SR):int(b * SR)] for a, b in zip(times, ends))
    rms = np.array([np.sqrt(np.mean(np.square(span, dtype=float))) for span in spans])
    levels = np.clip(rms / max(float(np.percentile(rms, 98)), 1e-9), 0.0, 1.0)
    return [round(float(e), 4) for e in levels]

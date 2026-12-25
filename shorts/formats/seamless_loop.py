"""Seamless loop (docs/research/platforms.md section 4, item 15): the video ends on its first frame.

    python shorts.py make seamless_loop --assets waves.mp4 --text "is how it starts again | And that,"

One video or picture (--seed picks which when several are given), and optionally a song.

A video starts a moment in (1 s, less for a short one). Near the end it fades over to its own beginning and plays up
to that moment, so the last frame is the first one. A source too short for 7 s goes round more than once. The
last 0.3 s of the source feed the fade. A picture moves out and back the same way (--seed picks the motion).

A looped video is one frame longer than its loop: the frame it began with, shown once more. The sound runs on
through that frame, so a replay hears 1/30 s twice instead of a gap, and with a song the replay period is 1/30 s
longer than the whole bars. A song that stops right at the end of the loop leaves that frame silent.

--seconds sets the length (else up to 10 s of a video, at least 7 s; 8 s for a picture). --text takes one line,
shown all the way through, or "opening | closing": the closing words should lead into the opening ones when the
video comes round, and are the one thing that differs between the last frame and the first.

With a song, the song replaces the clip's sound and, unless --seconds is given, the length moves to a whole number
of 4-beat bars so the music comes round too: meta["audio_loop"] says how many, or why it was not fitted. Without one, the
clip's own sound is used and runs on across the end. --option fit=cover|contain|blur overrides the framing.

The lengths are design guesses from the research notes, not measurements.
"""
from __future__ import annotations

import math
import random

from shorts.formats import _montage, video_format
from shorts.timeline import Clip, Text, Timeline, Track

FADE_S = 0.3                 # the renderer's "fade" lasts this long
CLOSING_S = 1.0              # how far into the source the video starts, and so how long the closing piece is
LAP_S = 10.0                 # a longer source is used only this far unless --seconds says otherwise
LEAST_S = 7.0                # a shorter source goes round until the video is this long
PICTURE_S = 8.0
PAIRS = (("zoom_in", "zoom_out"), ("zoom_out", "zoom_in"), ("pan_right", "pan_left"), ("pan_left", "pan_right"))


def _bars(found: _montage.Song | None, total: float, most: float, asked: bool) -> tuple[float, float, str]:
    """(length of the loop, where in the song it starts, what meta says about the music coming round)."""
    if found is None:
        return total, 0.0, ""
    if found.skipped:
        return total, 0.0, f"skipped: {found.skipped}"
    gaps = sorted(b - a for a, b in zip(found.beats, found.beats[1:]))
    bar = 4 * gaps[len(gaps) // 2]
    # a downbeat: the drop is one, else the first beat
    phase = found.beats.index(found.drop) % 4 if found.drop is not None else 0
    start = found.beats[phase] if phase < len(found.beats) else found.beats[0]
    if asked:
        return total, start, "length set by --seconds, not fitted to bars"
    count = min(max(1, round(total / bar)), math.floor(min(most, found.length - start) / bar + 1e-6))
    if count < 1:
        return total, start, "not a whole number of bars: a bar does not fit"
    return count * bar, start, f"{count} bars"


def _texts(options: dict, total: float) -> list[Text]:
    words = _montage.lines(options)
    if not words:
        return []
    if len(words) == 1:
        return [Text(words[0], 0.0, total, role="hook", position="upper")]
    opening, closing = min(3.0, total / 2), min(2.5, total / 2)
    return [Text(words[0], 0.0, _montage.on_frame(opening), role="hook", position="upper"),
            Text(words[1], _montage.on_frame(total - closing), round(total - _montage.on_frame(total - closing), 4),
                 role="caption", position="lower")]


def _check_song(found: _montage.Song | None, start: float, total: float) -> None:
    if found is not None and found.length - start < total - 0.05:
        raise ValueError(f"the song gives {found.length - start:.1f} s and the loop is {total:.1f} s: "
                         "use a longer song or fewer --seconds")


@video_format("seamless_loop", summary="Ends on its first frame, so replays run on without a seam")
def build(assets, options):
    shown = _montage.visuals(assets)
    if not shown:
        raise ValueError("seamless_loop needs a video or a picture")
    seed = options.get("seed", 0)
    source = _montage.footage(shown[seed % len(shown)])
    found = _montage.song(assets, seed)
    asked = _montage.number(options, "seconds")
    fit = source.fit(options)
    return (_picture if source.still else _video)(source, found, asked, fit, seed, options)


def _picture(source, found, asked, fit, seed, options) -> Timeline:
    if asked is not None and asked < 2 * FADE_S:
        raise ValueError("a loop needs at least 0.6 s")
    wanted = asked or PICTURE_S
    total, start, note = _bars(found, wanted, math.inf, asked is not None)
    total = _montage.on_frame(total)
    _check_song(found, start, total)
    pairs = PAIRS if fit == "cover" else PAIRS[:2]
    out, back = pairs[random.Random(seed).randrange(len(pairs))]
    half = _montage.on_frame(total / 2)
    clips = [Clip(source.path, 0.0, half, fit=fit, motion=out),
             Clip(source.path, half, round(total - half, 4), fit=fit, motion=back)]
    tracks = [Track(found.path, role="music", duration=total, source_in=round(start, 4))] if found else []
    return _timeline(clips, _texts(options, total), tracks, note)


def _video(source, found, asked, fit, seed, options) -> Timeline:
    usable = source.length - FADE_S
    # tenths of a second: the renderer seeks to the millisecond, and must land on this very frame
    closing = min(CLOSING_S, math.floor(usable / 2 * 10 + 1e-6) / 10)
    if closing < 0.5:
        raise ValueError(f"the clip is only {source.length:.1f} s long: too short to loop")
    if asked is not None:
        if asked < 2 * closing:
            raise ValueError(f"this loop needs at least {2 * closing:g} s")
        laps = math.ceil(asked / usable - 1e-6)
        wanted = asked
    else:
        lap = min(usable, LAP_S)
        laps = max(1, math.ceil(LEAST_S / lap - 1e-6))
        wanted = laps * lap
    total, start, note = _bars(found, wanted, laps * usable, asked is not None)
    frames = math.floor(total / laps * _montage.FPS + 1e-6)
    if frames < 2 * closing * _montage.FPS:          # short laps: keep the wanted length, not the bars
        frames = math.floor(wanted / laps * _montage.FPS + 1e-6)
        if asked is None and found is not None and not found.skipped:
            note = "not a whole number of bars: a bar does not fit"
    if frames <= round(closing * _montage.FPS):      # nothing would be left to play before the closing piece
        raise ValueError(f"--seconds {wanted:g} cannot be met by this short clip: "
                         f"ask for at most {math.floor(usable * 10 + 1e-6) / 10:g}")
    lap = frames / _montage.FPS
    loop = laps * lap
    _check_song(found, start, loop)

    pieces = [(closing, lap - closing)] + [(0.0, lap)] * (laps - 1) + [(0.0, closing)]   # (source_in, length)
    clips, tracks, at = [], [], 0.0
    for i, (source_in, length) in enumerate(pieces):
        last = i == len(pieces) - 1
        drawn = length + (1 / _montage.FPS if last else 0.0)     # one more frame: the one the video began with
        clips.append(Clip(source.path, round(at, 4), round(drawn, 4), source_in=round(source_in, 4), fit=fit,
                          transition="cut" if i == 0 else "fade"))
        if found is None and source.sound:       # the sound lasts as long as the picture, extra frame and all
            tracks.append(Track(source.path, role="source", start=round(at, 4), duration=round(drawn, 4),
                                source_in=round(source_in, 4)))
        at += length
    if found is not None:
        tracks = [Track(found.path, role="music", duration=round(loop + 1 / _montage.FPS, 4),
                        source_in=round(start, 4))]
    return _timeline(clips, _texts(options, clips[-1].start + clips[-1].duration), tracks, note)


def _timeline(clips, texts, tracks, note) -> Timeline:
    meta = {"format": "seamless_loop", **({"audio_loop": note} if note else {})}
    return Timeline(clips=clips, texts=texts, tracks=tracks, fps=_montage.FPS, meta=meta)

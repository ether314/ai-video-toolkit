"""Repairs for a video that drags: jump cuts over pauses, punch-ins on long shots, a faster pace through slow stretches.

    pacing.jump_cuts   takes out the middle of each pause. A pause is where the sound is quiet and, when the speech
                       model is there (shorts/speech/vad.py), nobody speaks: without it the level alone decides. So
                       music or effects between two sentences are kept. A file with no sound has no pauses
    pacing.punch_in    a still stretch or a long shot gets a tighter framing for every other piece of it. The sound
                       and the length stay as they are; each such stretch starts wide, and the video ends wide
    pacing.speed_up    plays still stretches, a lull in the middle and a dragging ending faster, up to
                       max_rate_sound where there is something to hear, however quiet (anything over -60 dB). The
                       pitch does not change (ffmpeg's atempo). Once per video, so the rates never multiply: the
                       file it writes says so in its comment tag. Nothing is sped up below delivery.duration's min_s

What the video's plan (the timeline in its meta) says is respected. A text of the plan is never reframed, nor is a
hook line that shorts/fixes/hook.py burned in (the file says for how long in its comment tag). Nothing is
cut or sped up before the plan's last text has left the screen, so the plan's times stay true, and not at all when
the plan has a music track: the beat would jump. A seamless loop is not cut or sped up either: its end is its seam.
Writing burned into a video with no plan is not known here: a punch-in enlarges it with the picture.

All numbers are guesses to tune on real results, overridable in platforms.json:

    pacing.jump_cuts   min_pause_s 1.0, keep_s 0.15 (quiet left on each side of a cut), quiet_db 25 (this far under
                       the loud parts is quiet), max_share 0.5 (a video that would lose more is left alone: that is
                       not a video with pauses). Nothing is cut below delivery.duration's min_s
    pacing.punch_in    zoom 1.15
    pacing.speed_up    max_rate 2.0 (stretches with nothing to hear), max_rate_sound 1.25
"""
from __future__ import annotations

import math
import re
from statistics import median

from shorts import models
from shorts.checks import pacing as checks
from shorts.fixes import fix
from shorts.media import SAMPLE_RATE
from shorts.speech import vad
from shorts.vision import shots
from vlogkit.media import run

BLOCK_S = 0.02
NO_SOUND_DB = -50.0              # a file whose loud parts are under this holds nothing to hear
SILENCE_DB = -60.0               # a stretch with no block over this may be played at max_rate
SPED_UP = "shorts-speed-up"      # in the comment tag of a video whose pace was already raised
HOOK_TEXT = "shorts-hook-text"  # "<tag>=<seconds>" in the comment tag of a video with a hook line burned into its start
SHORTEST_CUT_S = 0.2
FADE_S = 0.008                   # on each side of a join, against clicks
HDR = ("smpte2084", "arib-std-b67")


# --------------------------------------------------------------------------- what may be touched

def _records(media, key: str) -> list:
    plan = media.meta.get("timeline")
    if plan is None:
        return []
    value = plan.get(key) or [] if isinstance(plan, dict) else None
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise ValueError(f"the plan's {key} cannot be read, so the video is left as it is")
    return value


def _planned_texts(media) -> list[tuple]:
    """(start, end) of each text of the plan, and of a hook line burned in since."""
    found = [(0.0, float(seconds)) for seconds in re.findall(rf"{HOOK_TEXT}=(\d+(?:\.\d+)?)", _comment(media))]
    for text in _records(media, "texts"):
        start = float(text.get("start") or 0)
        found.append((start, start + float(text.get("duration") or 0)))
    return found


def _comment(media) -> str:
    tags = {key.lower(): value for key, value in media.probe.get("format", {}).get("tags", {}).items()}
    return str(tags.get("comment") or "")


def _retime_from(media) -> float | None:
    """The second from which time may be cut or sped up; None when it may not be at all."""
    if media.video is None or media.video.color_transfer in HDR or media.meta.get("format") == "seamless_loop":
        return None
    if any(track.get("role") == "music" for track in _records(media, "tracks")):
        return None
    return max((end for _, end in _planned_texts(media)), default=0.0)


# --------------------------------------------------------------------------- the sound

def _levels(media):
    """The level in dB of each BLOCK_S of sound; empty when there is none."""
    def make():
        import numpy as np

        sound = media.samples()
        width = round(BLOCK_S * SAMPLE_RATE)
        count = len(sound) // width
        power = (sound[:count * width].astype(np.float64) ** 2).mean(axis=1).reshape(count, width).mean(axis=1)
        return 10 * np.log10(power + 1e-12)
    return media.cached("pacing.levels", make)


def _quiet(media):
    """One flag for each BLOCK_S of sound, true where it is quiet; None when there is nothing to hear at all."""
    import numpy as np

    level = _levels(media)
    if not len(level):
        return None
    loud = np.percentile(level, 95)
    if loud < NO_SOUND_DB:
        return None
    return level < loud - media.spec.get("pacing.jump_cuts", "quiet_db", 25.0)


def _pauses(media, total: float) -> list[tuple]:
    """(start, end) of what can be taken out of each pause."""
    import numpy as np

    quiet = _quiet(media)
    if quiet is None:
        return []
    count = max(len(quiet), int(total / BLOCK_S))
    pause = np.ones(count, bool)                 # past the end of the sound there is nothing to hear
    pause[:len(quiet)] = quiet
    try:
        spoken = vad.find(media).segments
    except models.ModelUnavailable:
        spoken = ()                              # the level alone decides
    for begin, end in spoken:
        pause[int(begin / BLOCK_S):math.ceil(end / BLOCK_S)] = False

    least = media.spec.get("pacing.jump_cuts", "min_pause_s", 1.0)
    keep = media.spec.get("pacing.jump_cuts", "keep_s", 0.15)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], pause.view(np.int8), [0]])))
    found = []
    for first, after in zip(edges[::2], edges[1::2]):
        start, end = float(first) * BLOCK_S, min(float(after) * BLOCK_S, total)
        if end - start < least:
            continue
        start += keep if first else 0.0          # no breath to leave before the first sound or after the last
        end = total if after == count else end - keep
        if end - start >= SHORTEST_CUT_S:
            found.append((start, end))
    return found


# --------------------------------------------------------------------------- writing the video

def _encode(media, out, graph: str, audio: list[str]) -> None:
    run(["-i", str(media.path), "-filter_complex", graph, "-map", "[v]", *audio,
         "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-maxrate", "16M", "-bufsize", "32M",
         "-movflags", "+faststart", str(out)])


def _sound_args(codec: str) -> list[str]:
    return ["-c:a", codec, *(["-ar", str(SAMPLE_RATE), "-b:a", "192k"] if codec == "aac" else [])]


def _even(media) -> tuple:
    return media.video.width // 2 * 2, media.video.height // 2 * 2


def _either(spans: list) -> str:
    """An ffmpeg expression that is true inside any of the (start, end) `spans`. Added up in halves: ffmpeg refuses
    a sum chained more than a hundred deep."""
    if len(spans) == 1:
        return f"gte(t,{spans[0][0]:.3f})*lt(t,{spans[0][1]:.3f})"
    half = len(spans) // 2
    return f"({_either(spans[:half])}+{_either(spans[half:])})"


def _retime(media, out, parts: list[tuple], comment: str | None = None) -> None:
    """Write the `parts` (start, end, rate) of the video one after another; end None runs to the end of the file.
    Picture and sound are cut at the same frame boundaries. `comment` replaces the file's comment tag."""
    fps = media.video.fps or 30.0
    width, height = _even(media)
    heard = media.audio is not None
    frames = [(round(start * fps), None if end is None else round(end * fps), rate) for start, end, rate in parts]
    frames = [(first, last, rate) for first, last, rate in frames if last is None or last > first]
    count = len(frames)

    graph = [f"[0:v:0]fps={fps:.6f}:start_time=0,scale={width}:{height},split={count}"
             + "".join(f"[v{i}]" for i in range(count))]
    if heard:
        graph.append(f"[0:a:0]aresample={SAMPLE_RATE}:async=1:first_pts=0,asplit={count}"
                     + "".join(f"[a{i}]" for i in range(count)))
    for i, (first, last, rate) in enumerate(frames):
        stop = "" if last is None else f":end_frame={last}"
        graph.append(f"[v{i}]trim=start_frame={first}{stop},setpts=(PTS-STARTPTS)/{rate:.4f},fps={fps:.6f}[p{i}]")
        if not heard:
            continue
        chain = [f"atrim=start={first / fps:.6f}" + ("" if last is None else f":end={last / fps:.6f}"),
                 "asetpts=PTS-STARTPTS"]
        if rate != 1:
            chain.append(f"atempo={rate:.4f}")
        if i:
            chain.append(f"afade=t=in:d={FADE_S}")
        if last is not None and i < count - 1:
            chain.append(f"afade=t=out:st={max(0.0, (last - first) / fps / rate - FADE_S):.6f}:d={FADE_S}")
        graph.append(f"[a{i}]{','.join(chain)}[q{i}]")
    graph.append("".join(f"[p{i}]" + (f"[q{i}]" if heard else "") for i in range(count))
                 + f"concat=n={count}:v=1:a={int(heard)}[joined]" + ("[a]" if heard else ""))
    graph.append("[joined]format=yuv420p[v]")
    extra = ["-map", "[a]", *_sound_args("aac")] if heard else []
    if comment:
        extra += ["-metadata", f"comment={comment}"]
    _encode(media, out, ";".join(graph), extra)


# --------------------------------------------------------------------------- the fixes

@fix("pacing.jump_cuts", summary="Cut the pauses out", order=12,
     addresses=("pacing.speech_pauses", "pacing.static_stretch", "pacing.dead_ending"))
def jump_cuts(media, out):
    floor = _retime_from(media)
    if floor is None or media.audio is None:
        return False
    total = shots.duration(media)
    cuts = [(max(start, floor), end) for start, end in _pauses(media, total) if end - max(start, floor)
            >= SHORTEST_CUT_S]
    removed = sum(end - start for start, end in cuts)
    if (not cuts or removed > total * media.spec.get("pacing.jump_cuts", "max_share", 0.5)
            or total - removed < media.spec.get("delivery.duration", "min_s", 6.0)):
        return False
    parts, at = [], 0.0
    for start, end in cuts:
        if start > at:
            parts.append((at, start, 1.0))
        at = end
    if at < total:
        parts.append((at, None, 1.0))
    _retime(media, out, parts)
    return True


def _lull(media, found: list):
    """(shot, length to bring it under) of the middle shot that drags most, or None."""
    ident = "pacing.mid_lull"
    drags = [(checks._drawn_out(media, ident, found[i], found[:i] + found[i + 1:]), i)
             for i in range(1, len(found) - 1)]
    times, i = max(drags, default=(0.0, 0))
    return (found[i], _no_drag(media, ident, found[:i] + found[i + 1:])) if times else None


def _no_drag(media, ident: str, others: list) -> float:
    """The length under which a shot no longer drags among `others`."""
    typical = median(shot.length for shot in others)
    return max(checks._limit(media, ident, "min_s", 4.0), checks._limit(media, ident, "ratio", 2.5) * typical)


def _slow(media) -> list[tuple]:
    """(stretch, the longest it should last) of everything that drags."""
    found, stills = shots.shots(media), shots.stills(media)
    if not found:
        return []
    most = checks._limit(media, "pacing.static_stretch", "max_s", 5.0)
    slow = [(still, most) for still in stills if still.length > most]
    ending = checks._limit(media, "pacing.dead_ending", "max_still_s", 2.5)
    if stills[-1].length > ending:
        slow.append((stills[-1], ending))
    if len(found) >= 3:
        lull = _lull(media, found)
        if lull:
            slow.append(lull)
        if checks._drawn_out(media, "pacing.dead_ending", found[-1], found[:-1]):
            slow.append((found[-1], _no_drag(media, "pacing.dead_ending", found[:-1])))
    return slow


@fix("pacing.punch_in", summary="Punch in on long shots and still stretches", order=20,
     addresses=("pacing.shot_length", "pacing.static_stretch", "pacing.mid_lull", "pacing.dead_ending"))
def punch_in(media, out):
    if media.video is None or media.video.color_transfer in HDR:
        return False
    total = shots.duration(media)
    targets = [stretch for stretch, _ in _slow(media)]
    longest = checks._limit(media, "pacing.shot_length", "max_median_s", 4.0)
    if checks.shot_length(media).status == "warn":
        targets += [shot for shot in shots.shots(media) if shot.length > longest]

    merged: list = []
    for shot in sorted(targets, key=lambda s: (s.start, s.end)):
        if merged and shot.start < merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], shot.end)
        else:
            merged.append([shot.start, shot.end])
    piece = max(1.0, 0.75 * min(longest, checks._limit(media, "pacing.static_stretch", "max_s", 5.0)))
    texts = _planned_texts(media)
    punched = []
    for start, end in merged:
        count = max(2, math.ceil((end - start) / piece))
        if end >= total - 0.01:
            count += 1 - count % 2               # an odd number of pieces ends wide, as it began
        step = (end - start) / count
        for i in range(1, count, 2):
            near, far = start + i * step, start + (i + 1) * step
            if not any(near < stop and first < far for first, stop in texts):
                punched.append((near, far))
    if not punched:
        return False

    zoom = media.spec.get("pacing.punch_in", "zoom", 1.15)
    width, height = _even(media)
    graph = (f"[0:v:0]fps={media.video.fps or 30.0:.6f}:start_time=0,scale={width}:{height},split[wide][tight];"
             f"[tight]crop=w=iw/{zoom:g}:h=ih/{zoom:g}:x=(iw-ow)/2:y=(ih-oh)*0.4,"
             f"scale={width}:{height}:flags=lanczos,setsar=1[near];[wide]setsar=1[far];"
             f"[far][near]overlay=enable='{_either(punched)}',format=yuv420p[v]")
    sound = [] if media.audio is None else ["-map", "0:a:0",
                                            *_sound_args("copy" if media.audio.codec == "aac" else "aac")]
    _encode(media, out, graph, sound)
    return True


@fix("pacing.speed_up", summary="Play slow stretches faster, at the same pitch", order=30,
     addresses=("pacing.static_stretch", "pacing.mid_lull", "pacing.dead_ending"))
def speed_up(media, out):
    floor = _retime_from(media)
    comment = _comment(media)
    if floor is None or SPED_UP in comment:     # ffmpeg hands the tag on through later re-encodes
        return False
    total = shots.duration(media)
    levels = _levels(media)
    wanted = []
    for stretch, most in _slow(media):
        start = max(stretch.start, floor)
        if start >= stretch.end:
            continue
        silent = bool((levels[int(start / BLOCK_S):int(stretch.end / BLOCK_S)] <= SILENCE_DB).all())
        cap = media.spec.get("pacing.speed_up", "max_rate" if silent else "max_rate_sound", 2.0 if silent else 1.25)
        rate = min(cap, (stretch.end - start) / (most * 0.9))     # a little under: stretches are measured in steps
        if rate >= 1.05:
            wanted.append((start, stretch.end, rate))
    if not wanted:
        return False

    edges = sorted({0.0, total, *(edge for start, end, _ in wanted for edge in (start, end))})
    parts = [[start, end, max((rate for first, last, rate in wanted if first <= start and end <= last), default=1.0)]
             for start, end in zip(edges, edges[1:])]
    saved = sum((end - start) * (1 - 1 / rate) for start, end, rate in parts)
    if total - saved < media.spec.get("delivery.duration", "min_s", 6.0):
        return False
    parts[-1][1] = None
    _retime(media, out, [tuple(part) for part in parts], f"{comment} {SPED_UP}".strip())
    return True

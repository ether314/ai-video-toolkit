"""Repairs for a weak opening: a cold open, and the hook line as large text.

    hook.cold_open   moves the strongest second of the video to its start: the one with the most motion and sound that
                     also begins on a frame with contrast and detail. The second is moved, not copied, so the length
                     stays. Nothing is moved unless that second is clearly stronger than the present opening
    hook.burn_text   draws meta "hook" (one line, from <name>.meta.json) large, inside the platform's strict safe
                     zone, for the first 2.5 s. Needs Pillow, as the renderer does

What is left alone. A cold open changes when things happen, so it is not made when the video's plan (the timeline in
its meta) has any text, a sound track of its own (music, voice, effects) or more than one clip (the plan's times would
no longer be true), for a seamless loop, for HDR, once a hook line is burned in, or a second time. Its joins fall only
where nobody is cut off: outside the speech the model in shorts/speech/vad.py hears or, without that model, where the
sound is quiet around the join, or the picture cuts and one side of the cut is quiet. Writing and order that are in the
footage itself are not known here. When the moved second is the last one, sound running on past the picture is left
out, so that the picture does not freeze in the middle.

The hook line is not drawn when the plan already has a text in those 2.5 s, when the video is not 9:16 (the safe
zones are for that shape), for a seamless loop, for HDR, or a second time. The comment tag of the file says it is
there, so shorts/fixes/pacing.py does not cut into it, speed it up or punch in on it.

hook.text reads a plan's texts when it has any, not the picture, so it does not see a line drawn by this fix on a
video with a plan whose texts all come later: `improve` then does not keep it.

All numbers are guesses to tune on real results, overridable in platforms.json:

    hook.cold_open   seconds 1.0, min_gain 0.5 (how much higher the moved second must score than the opening, on a
                     scale of 0 to 2.5: motion 0..1 and loudness 0..1 against the video's own most, and 0..0.5 for
                     the first frame)
    hook.burn_text   seconds 2.5, max_chars 50 (read while it is up, at 20 characters a second)
"""
from __future__ import annotations

import tempfile
from pathlib import Path

from shorts import models
from shorts.checks import hook as checks
from shorts.fixes import fix, pacing
from shorts.media import SAMPLE_RATE
from shorts.speech import vad
from shorts.timeline import Text
from shorts.vision import shots
from vlogkit.media import run

COLD_OPEN = "shorts-cold-open"   # in the comment tag of a video that already has one
SECONDS = 1.0
MIN_GAIN = 0.5
TEXT_S = 2.5
MAX_CHARS = 50
FPS, WIDTH = 5.0, 270            # frames looked at; the width hook.first_frame's thresholds are for
STILL = 1.0                      # mean change (of 255) between samples under which nothing moves
_EDGE = 0.04                     # how far either side of a join is listened to
_SIDE = 0.2                      # quiet this long on one side of a picture cut: the sound changes there too


# --------------------------------------------------------------------------- the cold open

def _may_move(media) -> bool:
    comment = pacing._comment(media)
    if COLD_OPEN in comment or pacing.HOOK_TEXT in comment:
        return False
    if pacing._retime_from(media) is None:          # HDR, a seamless loop or a music track
        return False
    if pacing._records(media, "texts") or pacing._records(media, "tracks"):
        return False
    return len(pacing._records(media, "clips")) <= 1


def _picture_end(media) -> float:
    """Seconds of picture, in whole frames as pacing._retime counts them."""
    fps = media.video.fps or 30.0
    raw = media._decode(["-i", str(media.path), "-map", "0:v:0", "-vf",
                         f"fps={fps:.6f}:start_time=0,scale=16:16,format=gray", "-fps_mode", "passthrough",
                         "-f", "rawvideo", "-pix_fmt", "gray", "-"])
    return len(raw) // (16 * 16) / fps


def _clean(media, total: float):
    """A function that says whether the video may be cut at a time."""
    if media.audio is None:
        return lambda time: True
    try:
        spoken = vad.find(media).segments
    except models.ModelUnavailable:
        quiet, cuts = pacing._quiet(media), [*shots.cuts(media), total]    # the picture ends in a cut too

        def silent(begin, end):
            return bool(quiet[max(0, round(begin / pacing.BLOCK_S)):round(end / pacing.BLOCK_S)].all())

        def clean(time):
            if quiet is None or silent(time - _EDGE, time + _EDGE):
                return True
            # a picture cut alone says nothing about the sound: a voice may run on over it
            return (any(abs(time - cut) <= 0.05 for cut in cuts)
                    and (silent(time - _SIDE, time) or silent(time, time + _SIDE)))
        return clean
    return lambda time: not any(begin + _EDGE < time < end - _EDGE for begin, end in spoken)


def _strongest(media, total: float, length: float):
    """The start of the second to move to the front, or None when the opening is as good as any."""
    import cv2
    import numpy as np

    times, frames = media.frames(fps=FPS, width=WIDTH)
    if len(frames) < 2:
        return None
    grays = [cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) for frame in frames]
    change = np.array([float(cv2.absdiff(a, b).mean()) for a, b in zip(grays, grays[1:])])
    sound = media.samples()
    power = np.square(sound.astype(np.float64)).mean(axis=1) if len(sound) else np.zeros(0)

    def window(start):
        first = int(np.searchsorted(times, start - 1e-3))
        after = int(np.searchsorted(times, start + length - 1e-3))
        inside = change[first:max(first, after - 1)]             # changes within the window, not the cut into it
        heard = power[int(start * SAMPLE_RATE):int((start + length) * SAMPLE_RATE)]
        return (first, float(inside.mean()) if len(inside) else 0.0,
                float(np.sqrt(heard.mean())) if len(heard) else 0.0)

    cuts = shots.cuts(media)
    fps = media.video.fps or 30.0
    starts = {round(round(start * fps) / fps, 6) for start in
              [*times.tolist(), *cuts, *(cut - length for cut in cuts)]
              if 0 <= start <= total - length + 0.05}
    measured = {start: window(start) for start in sorted(starts | {0.0})}
    most_motion = max(motion for _, motion, _ in measured.values())
    most_sound = max(loud for _, _, loud in measured.values())

    def first_frame(index):
        gray = grays[index]
        low, high = np.percentile(gray, (2, 98))
        contrast = (high - low) / media.spec.get("hook.first_frame", "min_contrast", checks.MIN_CONTRAST)
        detail = cv2.Laplacian(gray, cv2.CV_64F).var() / media.spec.get("hook.first_frame", "min_detail",
                                                                        checks.MIN_DETAIL)
        return float(min(contrast, 1.0)), float(min(detail, 1.0))

    def score(start):
        index, motion, loud = measured[start]
        contrast, detail = first_frame(min(index, len(grays) - 1))
        value = (contrast + detail) / 4
        if most_motion >= STILL:
            value += motion / most_motion
        if most_sound > 10 ** (pacing.NO_SOUND_DB / 20):
            value += loud / most_sound
        return value, min(contrast, detail) >= 1.0

    least = score(0.0)[0] + media.spec.get("hook.cold_open", "min_gain", MIN_GAIN)
    ranked = []
    for start in measured:
        if start >= length:                                      # nearer than that, it is the opening already
            value, strong = score(start)
            if strong and value >= least:
                ranked.append((-value, start))
    clean = _clean(media, total)
    runs_on = len(sound) / SAMPLE_RATE > total + 0.05        # then the end of the picture is a join too
    for _, start in sorted(ranked):
        end = start + length
        joins_after = end < total - 0.05 or runs_on
        if clean(start) and (not joins_after or clean(min(end, total))):
            return start
    return None


@fix("hook.cold_open", summary="Move the strongest second to the start", order=10,
     addresses=("hook.first_frame", "hook.early_change", "hook.early_sound"))
def cold_open(media, out):
    if media.video is None or not _may_move(media):
        return False
    total = _picture_end(media)
    length = media.spec.get("hook.cold_open", "seconds", SECONDS)
    if total < 3 * length:
        return False
    start = _strongest(media, total, length)
    if start is None:
        return False
    end = start + length
    # only the last part may be open-ended: elsewhere it would take all the sound that runs on past the picture
    if end < total - 0.05:
        parts = [(start, end, 1.0), (0.0, start, 1.0), (end, None, 1.0)]
    else:
        parts = [(start, total, 1.0), (0.0, start, 1.0)]
    pacing._retime(media, out, parts, f"{pacing._comment(media)} {COLD_OPEN}".strip())
    return True


# --------------------------------------------------------------------------- the hook line

@fix("hook.burn_text", summary="Put the hook line on screen at the start", order=60, addresses=("hook.text",))
def burn_text(media, out):
    line = media.meta.get("hook")
    video = media.video
    if not isinstance(line, str) or not line.strip() or video is None:
        return False
    seconds = media.spec.get("hook.burn_text", "seconds", TEXT_S)
    comment = pacing._comment(media)
    if (pacing.HOOK_TEXT in comment or video.color_transfer in pacing.HDR
            or media.meta.get("format") == "seamless_loop" or abs(video.width / video.height - 9 / 16) > 0.02
            or any(start < seconds for start, _ in pacing._planned_texts(media))):
        return False
    line = " ".join(line.split())
    most = media.spec.get("hook.burn_text", "max_chars", MAX_CHARS)
    if len(line) > most:
        raise ValueError(f"the hook is {len(line)} characters; a line read at a glance has at most {most}")

    import cv2

    from shorts.render import draw

    width, height = pacing._even(media)
    fps = video.fps or 30.0
    zone = media.spec.get("safe_zone", "strict", [120, 270, 940, 1248])
    text = draw._Text(Text(line, 0.0, seconds, role="hook", position="upper"), fps, width, height, zone)
    left, top, right, bottom = text.zone
    art = draw._letters(text.words, None, text.size, (right - left, bottom - top), text.boxed, text.font)
    x = left + (right - left - art.shape[1]) // 2
    y = top + round((bottom - top - art.shape[0]) * text.height)
    graph = (f"[0:v:0]fps={fps:.6f}:start_time=0,scale={width}:{height}[picture];"
             f"[picture][1:v]overlay={x}:{y}:enable='lt(t,{seconds:g})',format=yuv420p[v]")
    sound = [] if media.audio is None else ["-map", "0:a:0",
                                            *pacing._sound_args("copy" if media.audio.codec == "aac" else "aac")]
    with tempfile.TemporaryDirectory() as folder:
        picture = Path(folder) / "hook.png"
        if not cv2.imwrite(str(picture), art):
            raise RuntimeError("the text picture could not be written")
        run(["-i", str(media.path), "-i", str(picture), "-filter_complex", graph, "-map", "[v]", *sound,
             "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-maxrate", "16M", "-bufsize", "32M",
             "-metadata", f"comment={f'{comment} {pacing.HOOK_TEXT}={seconds:g}'.strip()}",
             "-movflags", "+faststart", str(out)])
    return True

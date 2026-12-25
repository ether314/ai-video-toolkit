"""POV scene (docs/research/platforms.md section 4, item 9): one take, a "POV: ..." line, a payoff beat.

    python shorts.py make pov_caption --assets walk.mp4 --text "you open the door | it is not your house"

One video (--seed picks which when several are given) played straight through, its own sound with it. The first
line of --text (or --title) is on screen from frame 0, with "POV: " put in front when it does not start with
"POV"; words are never made up. At about 60% comes the payoff beat: a flash, a slow push in, and the second line
if there is one (else the first stays). --option payoff_at=<seconds> moves it.

--seconds sets the length, at most the clip's (else up to 15 s of it). A song is optional: it is started so that
its drop, or failing that a beat, falls on the payoff, and is turned down under the clip's own sound.
meta["payoff_beat"] says which it was, or "skipped: <why>". --option fit=cover|contain|blur overrides the framing.

The 60%, the lengths and the song's level are design guesses, not measurements.
"""
from __future__ import annotations

from shorts.formats import _montage, video_format
from shorts.timeline import Clip, Text, Timeline, Track

PAYOFF = 0.6                 # where in the video the payoff comes
LONGEST_S = 15.0
LEAST_S = 3.0
SIDE_S = 1.0                 # at least this much before and after the payoff
UNDER_DB = -8.0              # the song under the clip's own sound


def _enter_song(found: _montage.Song, payoff: float, total: float) -> tuple[float, str]:
    """Where in the song the video starts so that the drop, else a beat, falls on the payoff."""
    if found.skipped:
        return 0.0, f"skipped: {found.skipped}"
    drop = [] if found.drop is None else [(found.drop, "on the drop")]
    for beat, what in [*drop, *((beat, "on a beat") for beat in found.beats)]:
        if beat >= payoff and beat - payoff + total <= found.length + 0.05:
            return beat - payoff, what
    return 0.0, "not on a beat: the song is too short"


@video_format("pov_caption", summary="One take with a POV line and a payoff beat at about 60%", needs=("video",))
def build(assets, options):
    videos = [asset for asset in assets if asset.kind == "video"]
    words = _montage.lines(options)
    if not words:
        raise ValueError('pov_caption needs the POV line: --text "you ... | the payoff"')
    seed = options.get("seed", 0)
    source = _montage.footage(videos[seed % len(videos)])

    asked = _montage.number(options, "seconds")
    if asked is not None and asked > source.length + 0.05:
        raise ValueError(f"the clip is only {source.length:.1f} s long, not {asked:g} s")
    total = _montage.on_frame(asked or min(source.length, LONGEST_S))
    if total < LEAST_S - 1e-6:
        raise ValueError(f"pov_caption needs at least {LEAST_S:g} s, not {total:g} s")
    wanted = _montage.number(options, "payoff_at")
    if wanted is not None and not SIDE_S <= wanted <= total - SIDE_S:
        raise ValueError(f"payoff_at must be between {SIDE_S:g} and {total - SIDE_S:g} s")
    payoff = round(wanted if wanted is not None else total * PAYOFF, 1)     # a tenth: an exact seek

    fit = source.fit(options)
    rest = round(total - payoff, 4)
    clips = [Clip(source.path, 0.0, payoff, fit=fit),
             Clip(source.path, payoff, rest, source_in=payoff, fit=fit, motion="zoom_in", transition="flash")]
    line = words[0] if words[0].lower().startswith("pov") else f"POV: {words[0]}"
    texts = [Text(line, 0.0, payoff if len(words) > 1 else total, role="hook", position="upper")]
    if len(words) > 1:
        texts.append(Text(words[1], payoff, rest, role="caption", position="lower"))

    tracks = [Track(source.path, role="source", duration=total)] if source.sound else []
    meta = {"format": "pov_caption", "payoff_s": payoff}
    found = _montage.song(assets, seed)
    if found is not None:
        source_in, meta["payoff_beat"] = _enter_song(found, payoff, total)
        tracks.append(Track(found.path, role="music", duration=total, source_in=round(source_in, 4),
                            gain_db=UNDER_DB if source.sound else 0.0))
    return Timeline(clips=clips, texts=texts, tracks=tracks, fps=_montage.FPS, meta=meta)

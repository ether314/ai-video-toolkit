"""Is the spoken part of a video any good: early, without dead stretches, clear of the music, clean and whole?

Speech is found by shorts/speech/vad.py. Every check is skipped, never passed, when the model or onnxruntime is
missing, when no speech is found, and when the video's plan (the timeline in its meta) has only music and effects
tracks: words heard there are a song's. Without a plan, singing is judged as speech.

Speech quality is DNSMOS P.835 by Microsoft (https://github.com/microsoft/DNS-Challenge), licensed CC BY 4.0.

All thresholds are guesses to tune on real results, overridable in platforms.json, except voice_over_music's 12 LU,
which is the convention in docs/research/platforms.md.

    hook.speech_start        max_start_s 1.0 (later warns)
    pacing.speech_pauses     max_pause_s 2.0 (a longer gap between two stretches of speech warns)
    audio.voice_over_music   min_lu 12 (less warns), fail_below_lu 6 (less fails)
    audio.speech_quality     min_sig 3.0 (a lower DNSMOS signal score warns), min_speech_s 1.0 (less is not scored)
    audio.speech_cut         edge_db 12 (where speech runs into the start or end of the sound, sound there within
                             this of the usual speech level warns that a word may be cut off), edge_s 0.04 (how much
                             of the start and end is listened to)
"""
from __future__ import annotations

from dataclasses import replace
from functools import wraps

from shorts import models
from shorts.checks import check, failed, passed, skipped, warned
from shorts.speech import levels, quality, vad

NEAR_EDGE_S = 0.1            # speech found this close to an end of the file reaches it


def _only_music(media) -> bool:
    plan = media.meta.get("timeline")
    tracks = plan.get("tracks") if isinstance(plan, dict) else None
    return bool(tracks) and all(isinstance(t, dict) and t.get("role") in ("music", "sfx") for t in tracks)


def _with_speech(function):
    @wraps(function)
    def run(media):
        if _only_music(media):
            return skipped("the plan has only music and effects tracks: no voice to judge")
        try:
            speech = vad.find(media)
            if not speech.segments:
                return skipped("no speech found")
            result = function(media, speech)
        except models.ModelUnavailable as error:
            return skipped(str(error))
        if speech.detector == "energy":
            result = replace(result, message=f"{result.message} [energy gate, not the speech model]".strip())
        return result
    return run


@check("hook.speech_start", category="hook", summary="Speech starts early", needs=("audio",))
@_with_speech
def speech_start(media, speech):
    latest = media.spec.get("hook.speech_start", "max_start_s", 1.0)
    first = speech.segments[0][0]
    expected = f"<= {latest:g} s"
    if first > latest:
        return warned(f"the first word comes at {first:.1f}s", measured=round(first, 2), expected=expected)
    return passed(measured=round(first, 2), expected=expected)


@check("pacing.speech_pauses", category="pacing", summary="No long pauses in the speech", needs=("audio",))
@_with_speech
def speech_pauses(media, speech):
    longest = media.spec.get("pacing.speech_pauses", "max_pause_s", 2.0)
    gaps = [(before[1], after[0] - before[1]) for before, after in zip(speech.segments, speech.segments[1:])]
    worst = round(max((length for _, length in gaps), default=0.0), 2)
    expected = f"<= {longest:g} s"
    long = [f"{length:.1f}s at {start:.1f}s" for start, length in gaps if length > longest]
    if long:
        return warned(f"long pauses in the speech: {', '.join(long[:5])}", measured=worst, expected=expected)
    return passed(measured=worst, expected=expected)


@check("audio.voice_over_music", category="audio", summary="The voice stands well above what plays under it",
       needs=("audio",), weight=1.5)
@_with_speech
def voice_over_music(media, speech):
    least = media.spec.get("audio.voice_over_music", "min_lu", 12.0)
    hopeless = media.spec.get("audio.voice_over_music", "fail_below_lu", 6.0)
    found = levels.voice(media, speech.segments)
    if found is None:
        return skipped("too little speech to measure")
    margin = round(levels.margin(*found), 1)
    expected = f">= {least:g} LU"
    if margin >= least:
        return passed(measured=margin, expected=expected)
    result = failed if margin < hopeless else warned
    return result(f"the voice is only {margin:g} LU above the sound under it", measured=margin, expected=expected)


@check("audio.speech_quality", category="audio", summary="The speech sounds clean (DNSMOS)", needs=("audio",))
@_with_speech
def speech_quality(media, speech):
    least = media.spec.get("audio.speech_quality", "min_sig", 3.0)
    enough = media.spec.get("audio.speech_quality", "min_speech_s", 1.0)
    if speech.seconds < enough:
        return skipped(f"under {enough:g}s of speech: too little to score")
    scores = quality.score(media, speech)
    detail = f"DNSMOS signal {scores['sig']:g}, background {scores['bak']:g}, overall {scores['ovr']:g}"
    expected = f"signal >= {least:g} of 5"
    if scores["sig"] < least:
        return warned(f"the voice sounds distorted or muffled: {detail}", measured=scores["sig"], expected=expected)
    return passed(detail, measured=scores["sig"], expected=expected)


@check("audio.speech_cut", category="audio", summary="No word cut off at the start or end", needs=("audio",))
@_with_speech
def speech_cut(media, speech):
    below = media.spec.get("audio.speech_cut", "edge_db", 12.0)
    listen = media.spec.get("audio.speech_cut", "edge_s", 0.04)
    found = levels.voice(media, speech.segments)
    if found is None:
        return skipped("too little speech to measure")
    spoken, bed = found
    loud = max(spoken * 10 ** (-below / 10), bed * 4)        # also 6 dB over the bed, so a bed alone is not a word
    cut = []
    if speech.segments[0][0] <= NEAR_EDGE_S and levels.edge(media, listen) >= loud:
        cut.append("start")
    if speech.segments[-1][1] >= speech.duration - NEAR_EDGE_S and levels.edge(media, listen, last=True) >= loud:
        cut.append("end")
    expected = "0 cut ends"
    if cut:
        return warned(f"speech-level sound at the {' and the '.join(cut)} of the file: a word may be cut off",
                      measured=len(cut), expected=expected)
    return passed(measured=0, expected=expected)

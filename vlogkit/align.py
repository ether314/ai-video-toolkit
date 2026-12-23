"""Word timing. Lines the script up with what was actually said (speech-to-text word timestamps),
so captions, the input-photo split screen and the lip-sync report follow the real performance.

Muse performs the dialogue itself, with its own timing, so the planned timeline is only a guide.
"""
from __future__ import annotations

import difflib
import math
import re

from . import playbook as pb

_ALIASES = {"ok": "okay"}
_PHOTO_WORDS = ("photo", "photograph", "picture", "image")
_LEAD_WORDS = ("one", "a", "single", "this", "that", "the")
# A caption should not end on one of these; they read better at the start of the next one.
_WEAK_ENDINGS = {"a", "an", "the", "and", "or", "but", "of", "to", "in", "on", "at", "is", "this",
                 "that", "my", "your", "their"}


def norm(word: str) -> str:
    token = re.sub(r"[^a-z0-9]", "", word.lower())
    return _ALIASES.get(token, token)


def script_words(plan: dict) -> list[dict]:
    """Every spoken word of the script, in order, tagged with its line."""
    return [
        {"line_id": line["id"], "word": word}
        for line in plan["lines"]
        for word in pb.spoken_text(line["text"]).split()
        if norm(word)
    ]


def snap_to_sound(heard: list[dict], hop: float, levels: list[float]) -> list[dict]:
    """Pull word edges out of silence and onto the sound itself.

    Speech-to-text stamps words back to back, so a word soaks up the silence next to it: a word
    after a pause is stamped where the pause began (up to a second early), and a word before a
    pause can be stamped on the tail of the one before it. Either would put a caption on screen
    before its word is said. `levels` is the audio's loudness every `hop` seconds
    (media.sound_levels). Audio with no clear silences is returned unchanged.

    A word with no sound of its own before the next word's timestamp was swallowed by the speaker.
    It keeps its timestamp and is marked "quiet", so nothing is anchored on it and it is never
    moved onto the next word's sound.
    """
    depth = sound_depth(levels)
    if not heard or depth is None:
        return heard
    threshold = _loud(levels) - depth
    sound = [level >= threshold for level in levels]
    count = len(sound)
    bridge = 0.15   # silences shorter than this sit inside a word (a "t", a "p")

    def onset(first: int, limit: int) -> int | None:
        for j in range(max(first, 0), min(limit, count - 1)):
            if sound[j] and sound[j + 1]:
                return j
        return None

    def run_end(first: int, limit: int) -> int | None:
        last, gap = None, 0
        for j in range(max(first, 0), min(limit, count)):
            if sound[j]:
                last, gap = j, 0
            elif last is not None:
                gap += 1
                if gap * hop > bridge:
                    break
        return last

    def run_start(first: int) -> int:
        j, gap, begin = first, 0, first
        while j > 0 and gap * hop <= bridge:
            j -= 1
            if sound[j]:
                begin, gap = j, 0
            else:
                gap += 1
        return begin

    out: list[dict] = []
    previous_start = previous_end = 0.0
    for index, word in enumerate(heard):
        start = max(float(word["start"]), previous_start)
        stamped_end = max(float(word["end"]), start)
        if index + 1 < len(heard):
            stamped_end = max(stamped_end, float(heard[index + 1]["start"]))
        i = int(start / hop)
        if 0 <= i < count and sound[i]:
            last = run_end(i, count)
            later = onset(last + 1, int(stamped_end / hop) + 1) if (last + 1 - i) * hop <= 0.2 else None
            begin = run_start(i) * hop
            if later is not None:                 # stamped on the previous word's tail
                start = later * hop
            elif previous_end - 0.02 <= begin and start - begin <= 0.35:
                start = begin                     # stamped late: this whole burst of sound is the word
        else:
            j = onset(i, i + int(2.5 / hop))      # stamped in the pause before the word
            if j is not None and index + 1 < len(heard) and j * hop >= float(heard[index + 1]["start"]) - 0.05:
                end = min(start + 0.05, max(stamped_end, start + 0.01))     # that sound is the next word's
                out.append({"word": word["word"], "start": round(start, 3), "end": round(end, 3), "quiet": True})
                previous_start, previous_end = start, end
                continue
            if j is not None:
                start = j * hop
        limit = int(max(stamped_end, start + 0.05) / hop) + 1 if index + 1 < len(heard) else int((start + 1.5) / hop)
        last = run_end(int(start / hop), limit)
        end = max((last + 1) * hop if last is not None else 0.0, start + 0.05)
        out.append({"word": word["word"], "start": round(start, 3), "end": round(end, 3)})
        previous_start, previous_end = start, end
    return out


def _fill(words: list[dict]) -> None:
    """Give unheard words times by spreading them evenly between their heard neighbors."""
    count, i = len(words), 0
    while i < count:
        if "start" in words[i]:
            i += 1
            continue
        j = i
        while j < count and "start" not in words[j]:
            j += 1
        left = words[i - 1]["end"] if i > 0 else None
        right = words[j]["start"] if j < count else None
        gap = j - i
        if left is None:
            left = max(0.0, right - 0.3 * gap)
        if right is None:
            right = left + 0.3 * gap
        step = max(right - left, 0.0) / gap
        for k in range(gap):
            words[i + k].update(start=left + k * step, end=left + (k + 1) * step, heard=False)
        i = j


def align(plan: dict, heard: list[dict]) -> tuple[list[dict], float]:
    """Script words with start/end seconds taken from `heard`, plus the share that was matched."""
    words = script_words(plan)
    heard = [h for h in heard if norm(h["word"])]
    matcher = difflib.SequenceMatcher(
        a=[norm(w["word"]) for w in words], b=[norm(h["word"]) for h in heard], autojunk=False
    )
    hits = 0
    for block in matcher.get_matching_blocks():
        for k in range(block.size):
            word, got = words[block.a + k], heard[block.b + k]
            word.update(start=float(got["start"]), end=max(float(got["end"]), float(got["start"]) + 0.05),
                        heard=not got.get("quiet", False))
            hits += 1
    if hits:
        _fill(words)
    return words, hits / max(len(words), 1)


def restore_pauses(words: list[dict], reference: list[dict], hop: float, levels: list[float]) -> list[dict]:
    """Repair a word that speech-to-text put on the tail of a held word before a pause.

    "And... cut." is the case: "And" is held, then comes a pause, then "cut". The transcript can
    stamp "cut" inside the held "And", a second before it is said, and a caption or a voice placed
    there would be a second early. `reference` is another performance of the same script (the voice
    track for the video, the video for the voice track). Where the reference pauses between two
    words, this performance shows no pause, and a burst of sound that no word claims follows before
    the next word, that burst is the word. Returns a corrected copy.
    """
    depth = sound_depth(levels)
    if depth is None or len(words) != len(reference):
        return words
    runs = sound_runs(hop, levels, bridge=0.15, below=depth)
    out = [dict(word) for word in words]
    for k in range(1, len(out)):
        prev, word, ref_prev, ref = out[k - 1], out[k], reference[k - 1], reference[k]
        if word["line_id"] != prev["line_id"] or not all(w.get("heard") for w in (prev, word, ref_prev, ref)):
            continue
        if ref["start"] - ref_prev["end"] < 0.25 or word["start"] - prev["end"] >= 0.1:
            continue
        here = next((i for i, (a, b) in enumerate(runs) if a - 0.02 <= word["start"] < b), None)
        if here is None or here + 1 >= len(runs) or runs[here][0] > prev["start"] + 0.05:
            continue
        (_, b), (a2, b2) = runs[here], runs[here + 1]
        following = out[k + 1]["start"] if k + 1 < len(out) else float("inf")
        if a2 - b < 0.25 or a2 - word["start"] > 2.5 or b2 - a2 < 0.06 or a2 + 0.05 >= following:
            continue
        prev["end"] = max(prev["end"], min(b, a2))
        word["start"], word["end"] = a2, max(min(b2, following), a2 + 0.05)
    return out


def planned_words(plan: dict, spans: list[dict]) -> list[dict]:
    """Fallback timing: spread each line's words across its planned span by length."""
    by_id = {span["id"]: span for span in spans}
    out: list[dict] = []
    for line in plan["lines"]:
        span = by_id.get(line["id"])
        words = [w for w in pb.spoken_text(line["text"]).split() if norm(w)]
        if not span or not words:
            continue
        weights = [len(norm(w)) + 1 + (3 if w[-1] in ".?!" else 1 if w[-1] in ",;:" else 0) for w in words]
        total, t = sum(weights), span["start"]
        for word, weight in zip(words, weights):
            slot = (span["end"] - span["start"]) * weight / total
            said = slot * (len(norm(word)) + 1) / weight
            out.append({"line_id": line["id"], "word": word, "start": t, "end": t + said, "heard": False})
            t += slot
    return out


def line_spans(words: list[dict]) -> dict[int, tuple[float, float]]:
    spans: dict[int, tuple[float, float]] = {}
    for word in words:
        start, end = spans.get(word["line_id"], (word["start"], word["end"]))
        spans[word["line_id"]] = (min(start, word["start"]), max(end, word["end"]))
    return spans


# --------------------------------------------------------------------------- captions
def _chunks(words: list[dict], max_chars: int = 20, max_words: int = 4) -> list[list[dict]]:
    """Short caption groups a phone viewer can read at a glance.

    A sentence end closes a group, and so does a comma after two or more words. A group that fills
    up hands its trailing link words
    ("and", "in", "this") to the next one, so captions break where a person would pause.
    """
    groups: list[list[dict]] = []
    current: list[dict] = []
    for word in words:
        trial = current + [word]
        too_long = len(" ".join(w["word"] for w in trial)) > max_chars or len(trial) > max_words
        if current and too_long:
            carried: list[dict] = []
            while len(current) > 1 and norm(current[-1]["word"]) in _WEAK_ENDINGS:
                carried.insert(0, current.pop())
            groups.append(current)
            current = carried + [word]
        else:
            current = trial
        if word["word"][-1] in ".?!" or (word["word"][-1] in ",;:" and len(current) > 1):
            groups.append(current)
            current = []
    if current:
        groups.append(current)
    return groups


def caption_events(plan: dict, words: list[dict], *, mode: str, duration: float) -> list[tuple[float, float, str, str]]:
    """(start, end, text, style). style "cap" is a spoken phrase, "punch" is a big emphasis card.

    mode "full": every spoken phrase, with the plan's punch captions replacing their own lines.
    mode "punch": only the plan's punch captions.  mode "none": nothing.
    """
    if mode == "none":
        return []
    spans = line_spans(words)
    events: list[list] = []
    punched: set[int] = set()
    for cap in plan.get("captions", []):
        if cap["line_id"] in spans:
            # A card pops on its own first word: "CUT." waits for "cut", not for "And...".
            keys = {norm(part) for part in cap["text"].split()}
            said = [w for w in words if w["line_id"] == cap["line_id"]]
            start = next((w["start"] for w in said if norm(w["word"]) in keys), spans[cap["line_id"]][0])
            events.append([start, start + cap["hold_s"], cap["text"], "punch"])
            punched.add(cap["line_id"])
    if mode == "full":
        for line in plan["lines"]:
            if line["id"] in punched:
                continue
            for group in _chunks([w for w in words if w["line_id"] == line["id"]]):
                text = " ".join(w["word"] for w in group).rstrip(".,;:")
                events.append([group[0]["start"], group[-1]["end"] + 0.6, text, "cap"])
    events.sort(key=lambda event: event[0])
    for event in events:
        event[0] = round(max(0.0, event[0] - 0.05), 2)     # a hair early reads as on time
    out = []
    for index, (start, end, text, style) in enumerate(events):
        limit = events[index + 1][0] if index + 1 < len(events) else duration
        end = round(min(end, limit, duration), 2)           # never two captions at once
        if start < duration - 0.3 and end > start:
            out.append((start, end, text, style))
    return out


# --------------------------------------------------------------------------- markers
def badge_time(plan: dict, words: list[dict], mode: str) -> float:
    """When the AI badge appears: from frame one, or from the admission (the last "turn" line;
    failing that, the first line of the proof)."""
    if mode == "start":
        return 0.0
    spans = line_spans(words)
    turns = [line["id"] for line in plan["lines"] if line["beat"] == "turn" and line["id"] in spans]
    proof = [line["id"] for line in plan["lines"] if line["beat"] in pb.PROOF_BEATS and line["id"] in spans]
    first = turns[-1] if turns else proof[0] if proof else None
    return max(0.0, spans[first][0] - 0.1) if first is not None else 0.0


def receipt_window(plan: dict, words: list[dict], duration: float) -> tuple[float, float] | None:
    """When to show the input-photo split screen: from the moment the speaker names the photo
    until the next line starts (or the end of the video)."""
    spans = line_spans(words)
    lines = plan["lines"]
    for index, line in enumerate(lines):
        if line["beat"] != "origin":
            continue
        said = [w for w in words if w["line_id"] == line["id"]]
        if not said:
            return None
        at = next((i for i, w in enumerate(said) if norm(w["word"]) in _PHOTO_WORDS), None)
        if at is None:
            at = 0
        elif at > 0 and norm(said[at - 1]["word"]) in _LEAD_WORDS:
            at -= 1
        start = max(0.0, said[at]["start"] - 0.1)
        later = [spans[l["id"]][0] for l in lines[index + 1:] if l["id"] in spans]
        end = max(later[0] - 0.1, start) if later else duration
        return (round(start, 2), round(min(end, duration), 2))
    return None


def sync_report(plan: dict, native: list[dict], reference: list[dict]) -> list[dict]:
    """Per line: how far the video's own speech sits from the reference voice track."""
    here, there = line_spans(native), line_spans(reference)
    rows = []
    for line in plan["lines"]:
        if line["id"] in here and line["id"] in there:
            (ns, ne), (rs, re_) = here[line["id"]], there[line["id"]]
            rows.append({
                "line_id": line["id"], "text": pb.spoken_text(line["text"]),
                "video_start": round(ns, 2), "track_start": round(rs, 2), "offset": round(ns - rs, 2),
                "video_length": round(ne - ns, 2), "track_length": round(re_ - rs, 2),
            })
    return rows


# --------------------------------------------------------------------------- voice fit
# How far one phrase of the voice may be sped up or slowed down (at the same pitch) to sit on the lips.
FIT_TEMPO = (0.75, 1.4)


def sound_runs(hop: float, levels: list[float], bridge: float = 0.12, below: float = 28.0) -> list[tuple[float, float]]:
    """Stretches of sound as (start, end) seconds, split wherever it is quiet for longer than `bridge`."""
    if not levels:
        return []
    threshold = _loud(levels) - below
    runs: list[list[float]] = []
    for i, level in enumerate(levels):
        if level < threshold:
            continue
        t = i * hop
        if runs and t - runs[-1][1] <= bridge:
            runs[-1][1] = t + hop
        else:
            runs.append([t, t + hop])
    return [(round(a, 3), round(b, 3)) for a, b in runs]


def _loud(levels: list[float]) -> float:
    ranked = sorted(levels)
    return ranked[int(len(ranked) * 0.95)] if ranked else -120.0


def sound_depth(levels: list[float]) -> float | None:
    """How many decibels below its loud level a sound stops counting as speech. Clean speech: 24.
    Over background noise the line sits higher, 0.4 of the way up from the noise to the loud
    level, so the noise is never taken for speech. None when there are no clear silences at all."""
    if len(levels) < 20:
        return None
    ranked = sorted(levels)
    quiet, loud = ranked[int(len(ranked) * 0.15)], ranked[int(len(ranked) * 0.95)]
    if loud - quiet < 12:
        return None
    return min(0.6 * (loud - quiet), 24.0)


def _compare_depth(video_levels: list[float]) -> float:
    """How far below their loud levels two sounds are compared when one has background noise.
    Whatever is quieter than that noise is level ground in both: otherwise the noise's flutter on
    one side and the voice's soft edges on the other would count as differences between them."""
    ranked = sorted(video_levels)
    if len(ranked) < 20:
        return 35.0
    contrast = ranked[int(len(ranked) * 0.95)] - ranked[int(len(ranked) * 0.15)]
    return min(max(contrast - 4.0, 10.0), 35.0)


def level_gap(video_levels: list[float], voice_levels: list[float], limit: float = 18.0) -> float:
    """Decibels to add to the voice so it is as loud as the video's own voice was."""
    return round(min(max(_loud(video_levels) - _loud(voice_levels), -limit), limit), 2)


def _correlation(a: list[float], b: list[float]) -> float:
    n = min(len(a), len(b))
    if n < 8:
        return 0.0
    mean_a, mean_b = sum(a[:n]) / n, sum(b[:n]) / n
    da, db = [x - mean_a for x in a[:n]], [y - mean_b for y in b[:n]]
    var_a, var_b = sum(x * x for x in da), sum(y * y for y in db)
    if var_a <= 1e-9 or var_b <= 1e-9:
        return 0.0
    return sum(x * y for x, y in zip(da, db)) / math.sqrt(var_a * var_b)


def _slide(window: list[float], first: int, video: list[float], floor: float, hop: float,
           reach: float) -> tuple[float, float, float]:
    """Slide a stretch of the voice's loudness along the video's loudness (both one value every
    `hop` seconds; `window` starts at index `first` of the video's clock).

    Returns (lag, match, match at zero): positive lag means the video's sound comes later than the
    voice's. A match is a correlation from -1 to 1. Ties go to the smaller move.
    """
    steps = int(round(reach / hop))
    best_shift, best, zero = 0, -2.0, 0.0
    for shift in sorted(range(-steps, steps + 1), key=abs):
        lo = first + shift
        usable = min(len(window), len(video) - lo)      # near the end of the clip, compare what there is
        if lo < 0 or usable < max(8, 0.6 * len(window)):
            continue
        score = _correlation(window[:usable], [max(level, floor) for level in video[lo:lo + usable]])
        if shift == 0:
            zero = score
        if score > best + 1e-6:
            best_shift, best = shift, score
    return best_shift * hop, max(best, -1.0), zero


def fit_voice(
    plan: dict,
    track_words: list[dict],
    video_words: list[dict],
    spans: list[dict],
    track_sound: tuple[float, list[float]],
    video_sound: tuple[float, list[float]] | None = None,
    duration: float | None = None,
) -> tuple[list[dict], list[dict]]:
    """How to rebuild the voice track so that every phrase sits on the video's own speech.

    The video model speaks the lines with its own timing, so the voice track cannot simply be laid
    over the picture: the lips would be somewhere else. Each phrase is anchored where the video
    says its first word (lips start moving exactly when the voice does), played a little faster or
    slower so it ends where the video's phrase ends, and never allowed to run into the next phrase.
    A sound the voice makes around its words (a laugh, a "hmm") travels with its phrase and gives
    way when the video left no room for it; one that follows the line after a pause (a "brr") is a
    piece of its own, never stretched, put where the video makes a sound like it if it does.

    The two are compared like for like. The video's words were found over its background noise, so
    only their louder part counted as sound; the voice's phrases are measured at that same depth
    below their own loud level. Measured at their soft edges instead, every phrase would start
    late and be squeezed to fit.

    `track_words` and `video_words` are the script's words timed in the voice track and in the
    video (see `align`); `spans` are the exact line positions in the voice track; `track_sound`
    and `video_sound` are loudness traces (media.sound_levels) on those two clocks.

    Returns (pieces, words). A piece is a cut of the voice track, "src_start" to "src_end", played
    at "tempo" from second "at"; "heard_at" is where its first word becomes as loud as the video's
    words were when they were found. `words` are the script's words timed in the rebuilt track.
    """
    hop, levels = track_sound
    runs = sound_runs(hop, levels)          # everything audible in the voice track: where it may be cut
    depth = sound_depth(video_sound[1]) if video_sound else None
    firm = sound_runs(hop, levels, bridge=0.04, below=depth) if depth is not None and depth < 23.5 else runs
    bursts = [(a, b) for a, b in sound_runs(hop, levels, bridge=0.04, below=min(depth or 24.0, 24.0)) if b - a >= 0.05]
    by_id = {span["id"]: span for span in spans}

    def first_sound(start: float, end: float, of: list[tuple[float, float]] = runs) -> float | None:
        return next((max(a, start) for a, b in of if b > start and a < end), None)

    def last_sound(start: float, end: float, of: list[tuple[float, float]] = runs) -> float | None:
        ends = [min(b, end) for a, b in of if a < end and b > start]
        return max(ends) if ends else None

    def quiet_after(t: float) -> bool:    # no sound as loud as speech right after t (a vowel dying away is not a laugh)
        return not any(a < t + 0.1 and b > t + 0.03 for a, b in firm)

    # 1. Phrases: split where the voice pauses, where the video pauses, and around the voice's own sounds.
    segments: list[dict] = []
    for line in plan["lines"]:
        span = by_id.get(line["id"])
        tw = [dict(w) for w in track_words if w["line_id"] == line["id"]]
        vw = [w for w in video_words if w["line_id"] == line["id"]]
        if not span or not tw or len(tw) != len(vw):
            continue
        ls, le = float(span["start"]), float(span["end"])
        for w in tw:
            w["start"] = min(max(float(w["start"]), ls), max(le - 0.03, ls))
            w["end"] = min(max(float(w["end"]), w["start"] + 0.03), le)
        cues = pb.voiced_cue_slots(line["text"])
        for i in sorted(c for c in cues if 0 < c < len(tw)):
            # A transcript gives a laugh to the word after it. That word really starts at the burst
            # of sound, inside its own timestamp, that follows the longest gap.
            best = None
            for (_, before), (begin, _) in zip(bursts, bursts[1:]):
                if tw[i]["start"] + 0.05 < begin <= tw[i]["end"] - 0.08 and begin - before >= 0.06:
                    if best is None or begin - before > best[0]:
                        best = (begin - before, begin)
            if best:
                tw[i]["start"] = best[1]
        if 0 not in cues:                 # the clip opens on its first word: that is exact, no transcript needed
            tw[0]["start"] = min(first_sound(ls, le) or ls, tw[0]["end"] - 0.03)
        if len(tw) not in cues:
            tw[-1]["end"] = max(last_sound(tw[-1]["start"], le) or le, tw[-1]["start"] + 0.03)
        first = 0
        for i in range(1, len(tw) + 1):
            if i < len(tw):
                both = vw[i - 1].get("heard") and vw[i].get("heard")
                if not (
                    i in cues
                    or tw[i]["start"] - tw[i - 1]["end"] >= 0.12
                    or (both and vw[i]["start"] - vw[i - 1]["end"] >= 0.25)
                ):
                    continue
            ja, jb = tw[first]["start"], tw[i - 1]["end"]
            lead = first_sound(ls, ja - 0.08) if first == 0 else None
            if first == 0:
                src_start = max(ls, lead - 0.01) if lead is not None else max(ls, ja - 0.02)
            else:
                src_start = ja - min(0.02, max(ja - tw[first - 1]["end"], 0.0) / 2)
            if i < len(tw):
                src_end = tw[i]["start"] - min(0.02, max(tw[i]["start"] - tw[i - 1]["end"], 0.0) / 2)
            else:
                src_end = le
            fa, fb = first_sound(ja, jb, firm), last_sound(ja, jb, firm)
            fa = fa if fa is not None and fa < jb - 0.03 else ja
            segments.append({
                "line_id": line["id"], "tw": tw[first:i], "vw": vw[first:i], "ja": ja, "jb": jb,
                "fa": fa, "fb": fb if fb is not None and fb > fa + 0.03 else jb,
                "src_start": src_start, "src_end": max(src_end, ja + 0.03), "lead": lead is not None,
                "clean_end": i not in cues or quiet_after(tw[i - 1]["end"]),
            })
            first = i
        if len(tw) in cues and segments and segments[-1]["line_id"] == line["id"]:
            # A sound after the last word (a shivery "brr") that is set apart from it by a pause is
            # its own piece. Tied to its phrase it would be stretched with it and land wherever
            # the stretch put it.
            words_seg = segments[-1]
            said_until = max((b for a, b in runs if a <= words_seg["jb"] and b > words_seg["ja"]), default=words_seg["jb"])
            after = next(((a, b) for a, b in runs if a >= said_until + 0.1 and a < le - 0.05), None)
            if after:
                words_seg.update(src_end=max(after[0] - 0.03, words_seg["jb"]), clean_end=True)
                tail = {
                    "line_id": line["id"], "tw": [], "vw": [], "ja": after[0], "jb": last_sound(after[0], le) or after[1],
                    "fa": after[0], "fb": after[1], "src_start": max(after[0] - 0.01, said_until), "src_end": le,
                    "lead": False, "clean_end": True, "cue": True, "gap": after[0] - said_until,
                }
                words_seg.update(tail=tail, said_until=said_until)
                segments.append(tail)

    # 2. Anchor each phrase on the video's first word, and match its length to the video's.
    for seg in segments:
        if seg.get("cue"):                # placed below, once its words are
            continue
        tw, vw = seg["tw"], seg["vw"]
        heard = [k for k, w in enumerate(vw) if w.get("heard")]
        tempo, onset = 1.0, float(vw[0]["start"])
        if heard:
            h0, h1 = heard[0], heard[-1]

            def said(k: int) -> float:            # where word k of the phrase starts, like for like with the video
                return seg["fa"] if k == 0 else tw[k]["start"]

            ends = seg["fb"] if h1 == len(tw) - 1 else tw[h1]["end"]
            sure = h1 < len(tw) - 1 or seg["clean_end"]
            spoken, shown = ends - said(h0), vw[h1]["end"] - vw[h0]["start"]
            if not sure and h1 > h0:      # a laugh hangs on the last word: measure first word to last word instead
                spoken, shown = tw[h1]["start"] - said(h0), vw[h1]["start"] - vw[h0]["start"]
                sure = spoken >= 0.6
            if sure and spoken >= 0.15 and shown >= 0.15 and abs(spoken - shown) >= 0.08:
                tempo = min(max(spoken / shown, FIT_TEMPO[0]), FIT_TEMPO[1])
            onset = float(vw[h0]["start"]) - (said(h0) - seg["ja"]) / tempo
            if len(heard) >= 4:           # one wrong timestamp on the first word must not move the whole phrase
                others = sorted(float(vw[k]["start"]) - (said(k) - seg["ja"]) / tempo for k in heard[1:])
                middle = others[len(others) // 2]
                if abs(onset - middle) > 0.15:
                    onset = middle
        seg.update(tempo=tempo, onset=max(onset, 0.0), guessed=not heard, lag=0.0, match=None)
        if seg.get("tail"):               # as long after its words as it is in the voice track, at its own speed
            seg["tail"].update(
                tempo=1.0, guessed=True, lag=0.0, match=None,
                onset=seg["onset"] + (seg["said_until"] - seg["ja"]) / tempo + seg["tail"]["gap"],
            )

    # 3. Fine placement by ear: slide the start of each phrase's loudness along the video's own sound.
    if video_sound and segments:
        _, video_levels = video_sound
        deep = _compare_depth(video_levels)
        video_floor, voice_floor = _loud(video_levels) - deep, _loud(levels) - deep
        for seg in segments:
            # Only the first part of a phrase is compared. Two people never say a long phrase with
            # the same rhythm, and sliding the whole of it would trade a first word that is on the
            # lips for a middle that is on average.
            length = min((seg["jb"] - seg["ja"]) / seg["tempo"], 0.6)
            first = max(int((seg["onset"] - 0.1) / hop), 0)
            window = []
            for n in range(int((length + 0.2) / hop)):
                source = seg["ja"] + ((first + n) * hop - seg["onset"]) * seg["tempo"]
                index = int(source / hop)
                inside = seg["src_start"] <= source < seg["src_end"] and 0 <= index < len(levels)
                window.append(max(levels[index], voice_floor) if inside else voice_floor)
            reach, need = (0.4, 0.5) if seg["guessed"] else (0.12, 0.4)
            lag, match, zero = _slide(window, first, video_levels, video_floor, hop, reach)
            seg["match"] = round(match, 2)
            if lag and match >= need and match - zero >= 0.04:
                seg["onset"], seg["lag"] = max(seg["onset"] + lag, 0.0), round(lag, 2)
                if seg.get("tail"):
                    seg["tail"]["onset"] += lag

    # 4. Lay the phrases out: first words on time, nothing running into the next phrase.
    for k in range(1, len(segments)):
        segments[k]["onset"] = max(segments[k]["onset"], segments[k - 1]["onset"] + 0.08)
    pieces: list[dict] = []
    words: list[dict] = []
    sound_until = 0.0
    for k, seg in enumerate(segments):
        ja, tempo, onset = seg["ja"], seg["tempo"], seg["onset"]
        limit = segments[k + 1]["onset"] - 0.02 if k + 1 < len(segments) else (duration if duration else float("inf"))
        room = max(limit - onset, 0.05)
        if (seg["jb"] - ja) / tempo > room:           # the video says it faster: speed up as far as is allowed
            tempo = min(FIT_TEMPO[1], (seg["jb"] - ja) / room)
        length = min((seg["src_end"] - ja) / tempo, room)
        src_end = ja + length * tempo
        sound_end = min(last_sound(ja, seg["src_end"]) or seg["jb"], seg["src_end"])
        cut = max(0.0, sound_end - src_end) / tempo   # seconds of sound that did not fit before the next phrase
        src_start, lead_dropped = seg["src_start"], False
        earliest = sound_until + 0.03 if pieces else 0.0
        if onset - (ja - src_start) / tempo < earliest:
            keep_from = ja - max(onset - earliest, 0.0) * tempo
            if seg["lead"]:
                lead_from, lead_to = first_sound(seg["src_start"], ja) or ja, last_sound(seg["src_start"], ja - 0.02) or ja
                if keep_from > lead_from + 0.4 * max(lead_to - lead_from, 0.0):
                    keep_from, lead_dropped = max(keep_from, ja - 0.02), True
            src_start = min(max(keep_from, seg["src_start"]), ja)
        at = max(onset - (ja - src_start) / tempo, 0.0)
        sound_until = onset + (min(sound_end, src_end) - ja) / tempo
        pieces.append({
            "line_id": seg["line_id"], "text": " ".join(w["word"] for w in seg["tw"]) or "(the sound after the line)",
            "cue": bool(seg.get("cue")),
            "src_start": round(src_start, 3), "src_end": round(src_end, 3), "tempo": round(tempo, 4),
            "at": round(at, 3), "onset": round(onset, 3), "heard_at": round(onset + (seg["fa"] - ja) / tempo, 3),
            "sound_end": round(sound_until, 3), "words_s": round(seg["jb"] - ja, 3),
            "moved": round(onset - ja, 2), "lag": seg["lag"], "match": seg["match"],
            "cut": round(cut, 2), "fade_out": 0.04 if cut > 0.01 else 0.012,
            "guessed": seg["guessed"], "lead_dropped": lead_dropped,
        })
        for w in seg["tw"]:
            start = onset + (w["start"] - ja) / tempo
            end = min(onset + (w["end"] - ja) / tempo, onset + length)
            words.append({
                "line_id": seg["line_id"], "word": w["word"], "start": round(start, 3),
                "end": round(max(end, start + 0.05), 3), "heard": True,
            })
    return pieces, words


def duck_windows(pieces: list[dict], video_words: list[dict], merge: float = 0.45) -> list[tuple[float, float]]:
    """The stretches where a line is being spoken, by the video's own voice or by the rebuilt one.
    The video's own sound is turned down for these, and windows closer than `merge` are joined so
    the background does not flutter in and out between phrases."""
    spans = [(w["start"], w["end"]) for w in video_words if w.get("heard")]
    spans += [(piece["at"], piece["sound_end"]) for piece in pieces]
    windows: list[list[float]] = []
    for start, end in sorted(spans):
        if windows and start - windows[-1][1] <= merge:
            windows[-1][1] = max(windows[-1][1], end)
        else:
            windows.append([start, end])
    return [(round(max(a, 0.0), 3), round(b, 3)) for a, b in windows if b > a]


def voice_match(plan: dict, words: list[dict], voice_sound: tuple[float, list[float]],
                video_sound: tuple[float, list[float]], reach: float = 0.25,
                pieces: list[dict] | None = None) -> list[dict]:
    """Per line: how far the rebuilt voice sits from the video's own speech, measured on the two
    sounds themselves. Positive offset: the video's speech comes later than the voice. With
    `pieces`, each phrase of half a second or more in a line of several phrases is measured as
    well ("phrases"), because a line can match as a whole while one phrase in it is off."""
    hop, voice = voice_sound
    video = video_sound[1]
    deep = _compare_depth(video)
    voice_floor, video_floor = _loud(voice) - deep, _loud(video) - deep

    def measure(start: float, end: float) -> tuple[float, float]:
        first = max(int((start - 0.15) / hop), 0)
        last = min(int((end + 0.15) / hop), len(voice))
        lag, match, _ = _slide([max(x, voice_floor) for x in voice[first:last]], first, video, video_floor, hop, reach)
        return round(lag, 2), round(match, 2)

    spans = line_spans(words)
    rows = []
    for line in plan["lines"]:
        if line["id"] not in spans:
            continue
        start, end = spans[line["id"]]
        offset, match = measure(start, end)
        row = {
            "line_id": line["id"], "text": pb.spoken_text(line["text"]), "start": round(start, 2),
            "offset": offset, "match": match,
        }
        mine = [piece for piece in pieces or [] if piece["line_id"] == line["id"]]
        if len(mine) > 1:
            row["phrases"] = [
                dict(zip(("offset", "match"), measure(piece["onset"], piece["sound_end"])), text=piece["text"])
                for piece in mine if piece["sound_end"] - piece["onset"] >= 0.5
            ]
        rows.append(row)
    return rows


def trusted_offsets(rows: list[dict], floor: float) -> list[tuple[int, float]]:
    """(line, offset) for every measurement in voice_match's rows whose two sounds were alike
    enough for the offset to mean something."""
    out = []
    for row in rows:
        if row["match"] >= floor:
            out.append((row["line_id"], row["offset"]))
        out += [(row["line_id"], phrase["offset"]) for phrase in row.get("phrases", []) if phrase["match"] >= floor]
    return out


def pace_is_measurable(levels: list[float]) -> bool:
    """Whether word lengths taken from this sound can be trusted. With clear silences, word edges
    are pulled onto the sound (snap_to_sound); without them a transcript's words soak up the
    pauses around them and look longer than they are."""
    ranked = sorted(levels)
    return len(ranked) >= 20 and ranked[int(len(ranked) * 0.95)] - ranked[int(len(ranked) * 0.15)] >= 12


def line_pace(pieces: list[dict]) -> dict[int, float]:
    """Per line: how much faster (above 1) or slower (below 1) the video speaks it than the voice
    track does, read off the speeds its phrases needed to sit on the lips (fit_voice). Phrases
    count by the length of their words; a phrase whose place was a guess does not count."""
    said: dict[int, float] = {}
    shown: dict[int, float] = {}
    for piece in pieces:
        if piece["guessed"] or piece["words_s"] <= 0:
            continue
        said[piece["line_id"]] = said.get(piece["line_id"], 0.0) + piece["words_s"]
        shown[piece["line_id"]] = shown.get(piece["line_id"], 0.0) + piece["words_s"] / piece["tempo"]
    return {line_id: round(said[line_id] / shown[line_id], 3) for line_id in said}


def strain(pieces: list[dict]) -> float:
    """How much the phrases had to be sped up or slowed down in all: seconds of words times the
    size of the change. Lower is a more natural-sounding fit."""
    return sum(piece["words_s"] * abs(math.log(piece["tempo"])) for piece in pieces)


def ambience_gain(video_levels: list[float], steady_levels: list[float], windows: list[tuple[float, float]],
                  hop: float, limit: float = 14.0) -> float | None:
    """Decibels to add to the video's steady background (media.ambience) so that, under a spoken
    line, it is as loud as the real background is between lines. None when that background still
    carries the voice (it rises when a line starts); it is then left out."""
    count = min(len(video_levels), len(steady_levels))
    spoken = [False] * count
    for start, end in windows:
        for i in range(max(int((start - 0.05) / hop), 0), min(int((end + 0.15) / hop) + 1, count)):
            spoken[i] = True
    rises = []
    for start, end in windows:
        a0, a1 = int((start - 0.35) / hop), int((start - 0.05) / hop)
        b0, b1 = int((start + 0.05) / hop), min(int(end / hop), count)
        if a0 >= 0 and a1 - a0 >= 10 and b1 - b0 >= 10:
            before, inside = sorted(steady_levels[a0:a1]), sorted(steady_levels[b0:b1])
            rises.append(inside[len(inside) // 2] - before[len(before) // 2])
    rises.sort()
    if rises and rises[len(rises) // 2] > 6:
        return None
    audible = _loud(video_levels) - 45
    gaps = sorted(video_levels[i] - steady_levels[i] for i in range(count) if not spoken[i] and video_levels[i] > audible)
    if len(gaps) < 20:
        return 0.0
    return round(min(max(gaps[len(gaps) // 2], 0.0), limit), 2)


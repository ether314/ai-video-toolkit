"""Creative + prompting knowledge shared by every step.

MUSE_RULES distills what works for Muse Video 2 (vendor model page, Higgsfield's public Muse 2
launch notes and prompting guides, and our own probes, Dec 2026) in our own words. REVEALS are the
"proof it's fake" presets, ordered by how likely the video model is to pull them off.

Scripts may carry nonverbal cues in square brackets, e.g. "That pigeon? [laughter] He's a little
suspicious." See CUES: the voice model performs the ones it can (a laugh, a "hmm", a "brr"), and
every cue becomes a stage direction for the video model, which performs the lines itself.
"""
from __future__ import annotations

import copy
import math
import re

DEFAULT_BRIEF = (
    "A golden-hour rooftop selfie filmed on a phone opens with a game: one thing in this video is "
    "fake, spot it. For about twelve seconds everything looks boringly real. Then the speaker "
    "admits the fake thing is them, and proves it by giving the world three short commands that it "
    "obeys instantly. The whole thing started as a single photo of a face, and the last word snaps "
    "the world back to the first frame so the video loops."
)

EMOTIONS = [
    "neutral", "happy", "excited", "enthusiastic", "curious", "content", "calm", "amazed",
    "surprised", "sarcastic", "ironic", "confident", "skeptical", "contemplative", "determined",
    "proud", "mysterious", "anticipation",
]
BEATS = ["hook", "realism", "turn", "command", "reveal", "origin", "punch"]
PROOF_BEATS = ("command", "reveal", "origin", "punch")   # everything after the admission

# --------------------------------------------------------------------------- nonverbal cues
# Written in the script as [cue]. Every cue becomes a stage direction for Muse; the ones in
# TTS_CUES are also performed by the voice model.
CUES = {
    "laughter": "a short, breathy laugh",
    "chuckle": "a quiet chuckle through the nose",
    "inhale": "a quick, audible breath in",
    "exhale": "a slow breath out through the nose",
    "sigh": "a small sigh",
    "hm": 'a low, amused "hmm"',
    "click": "a soft tongue click",
    "sniff": "a quick sniff",
    "shiver": 'a shivery "brr"',
    "swallow": "a visible swallow",
    "scoff": "a quiet scoff",
}
# What the voice model is sent in place of a cue. [laughter] is the one nonverbal tag Cartesia
# documents. "Hmm." and "Brr." are plain interjections that Sonic voices as sounds (checked by
# transcribing its output, Dec 2026). Every other cue is left to the video model.
TTS_CUES = {"laughter": "[laughter]", "chuckle": "[laughter]", "hm": "Hmm.", "shiver": "Brr."}
_CUE = re.compile(r"\[\s*([A-Za-z][A-Za-z ]{0,18}?)\s*\]")


def spoken_text(text: str) -> str:
    """The words only: what captions show and what the word budget counts."""
    return re.sub(r"\s+", " ", _CUE.sub(" ", text)).strip()


def tts_text(text: str) -> str:
    """What the voice model receives: the words plus the nonverbal tags it can really perform."""
    out = _CUE.sub(lambda m: f" {TTS_CUES.get(m.group(1).lower(), '')} ", text)
    out = re.sub(r"\s+", " ", out).strip()
    return re.sub(r"\s+([,.?!])", r"\1", out)


def leads_with_unvoiced_cue(text: str) -> bool:
    """True when a line opens with a sound only the video model performs (a breath, a sigh), so
    the voice track has no room for it and the timeline has to make some."""
    match = _CUE.match(text.strip())
    return bool(match) and match.group(1).lower() in CUES and match.group(1).lower() not in TTS_CUES


def muse_dialogue(text: str) -> str:
    """Quoted speech, with each nonverbal cue as a parenthetical stage direction between quotes."""
    parts, pos = [], 0
    for match in _CUE.finditer(text):
        words = text[pos:match.start()].strip()
        if words:
            parts.append(f'"{words}"')
        cue = CUES.get(match.group(1).lower())
        if cue:
            parts.append(f"({cue})")
        pos = match.end()
    tail = text[pos:].strip()
    if tail:
        parts.append(f'"{tail}"')
    return " ".join(parts)


def voiced_cue_slots(text: str) -> set[int]:
    """Where in a line the voice model makes a sound of its own (a laugh, a "hmm"), as word
    positions: 0 is before the first word, the word count is after the last one."""
    slots: set[int] = set()
    pos = count = 0
    for match in _CUE.finditer(text):
        count += sum(1 for word in text[pos:match.start()].split() if re.sub(r"[^A-Za-z0-9]", "", word))
        if match.group(1).lower() in TTS_CUES:
            slots.add(count)
        pos = match.end()
    return slots


# --------------------------------------------------------------------------- reveal presets
REVEALS = {
    "director": {
        "risk": "medium",
        "summary": "The world obeys spoken commands: the sun switches off, it snows in summer, the "
                   "whole set is deleted to an empty void, and the last word snaps everything back "
                   "so the video loops.",
        "direction": (
            "The first half looks boringly real, with no glitches at all. After the speaker "
            "admits they are the fake, they give the world three short spoken commands, and each "
            "one is obeyed instantly, inside the same unbroken take, while the speaker stays in "
            "real time in the same framing. First command: the sun switches off like a lamp and "
            "within half a second it is full night, with lit windows, glowing string bulbs and "
            "phone-at-night grain. Second command: thick, slow snow falls in the summer night, "
            "settles in the speaker's hair and on their shoulders, and their breath shows. Both "
            "of these states stay completely photoreal: impossible, but filmed like a real phone "
            "video. Third command: the whole set is deleted in a single frame, leaving an endless "
            "seamless pale-gray void with flat, shadowless light, in which only the speaker "
            "remains, snow still melting in their hair. Finally, on the very last word of the "
            "video, the opening scene returns in a single frame exactly as it was in the first "
            "second, so the video loops seamlessly. Each change lands exactly on its word. The "
            "speaker's face, clothes and position never change, and nothing is done with hands."
        ),
    },
    "lidar": {
        "risk": "low",
        "summary": "The world is scanned away (point cloud, then wireframe, then void) and the "
                   "speaker flattens into the source photo.",
        "direction": (
            "On the line where the speaker says none of it is real, the environment behind and "
            "around the speaker is 'scanned away': photographic texture dissolves into a glowing "
            "point cloud, then thin white wireframe on a dark grid. Living details keep moving as "
            "wireframe (the pigeon keeps flapping as a wireframe bird). The speaker stays "
            "photoreal, framed identically, still looking at the lens. Then the wireframe world "
            "fades to an empty seamless gray void with a faint grid floor, and the speaker's image "
            "flattens into a still photographic print (the reference photo) floating at center "
            "with a thin white border and soft shadow, while fine digital noise falls like rain. "
            "Nothing is touched by hands. All spectacle is in the environment."
        ),
    },
    "selfception": {
        "risk": "medium",
        "summary": "The camera pulls back: the vlogger is a video on a phone held by an identical "
                   "vlogger, who is also a video on a phone... an infinite, glitching regress.",
        "direction": (
            "On the reveal line the camera slowly pulls back out of the selfie. The 'person' is "
            "revealed to be a video playing on a phone held by an identical person, who is "
            "themselves a video on a phone held by another identical person, receding into an "
            "infinite tunnel, each level a little more glitched and low-resolution. Keep each "
            "level static and symmetrical. Hands appear only as silhouettes holding the phones."
        ),
    },
    "peel": {
        "risk": "high",
        "summary": "The speaker pinches the corner of reality and peels the whole scene away like "
                   "a sticker, revealing the source photo beneath.",
        "direction": (
            "On the reveal line the speaker reaches toward the lens, pinches the corner of the "
            "frame and peels the entire scene away like a sticker, revealing the original "
            "reference photo underneath on a gray backing. Needs hand-object contact, which "
            "Muse Video 2 handles least reliably; expect to need several takes."
        ),
    },
}
DEFAULT_REVEAL = "director"

# --------------------------------------------------------------------------- house look
PHONE_LOOK = (
    "raw, unedited front-camera footage from a current flagship phone, not a film camera. Wide "
    "selfie lens at arm's length with a slight wide-angle perspective. Deep focus: the background "
    "is only gently soft, with no cinematic bokeh. Phone HDR color: natural and slightly warm, "
    "mild sharpening, highlights near the sun a little hot, no color grade, no vignette, no beauty "
    "filter. Real skin: visible pores, individual stubble hairs, a slight shine on the forehead "
    "and nose, natural under-eye texture, small asymmetries. Loose flyaway hairs catch the light. "
    "Handheld: a tiny constant float and micro-jitter from a tiring arm, softened by electronic "
    "stabilization; never tripod-still, never gimbal-smooth, and a degree or two off level. "
    "Auto-exposure and white balance breathe whenever the light changes."
)
PERFORMANCE = (
    "the speaker behaves like someone filming themselves, not presenting. Eyes mostly on the lens, "
    "with quick glances at their own image on the screen just below it and back. Irregular natural "
    "blinks. Small nods on stressed words, eyebrow flashes on questions, a visible breath before "
    "each new thought (shoulders rise slightly), lips pressing or parting in the pauses. Head "
    "turns are small and slow, and the mouth stays unobstructed. Every emotion is shown through a "
    "visible action."
)
VOICE_RULES = (
    "Close, casual and slightly dry, with phone-microphone quality rather than studio polish. "
    "Each quoted line is spoken once, at its timecode, with the lips in sync, at the relaxed, "
    "conversational pace of the reference voice: each line takes the time given for it and is "
    "never hurried. The sounds written "
    "in parentheses between the quotes (a breath in, a short laugh, a breath out, a shivery "
    "\"brr\", a low \"hmm\") are performed out loud and seen on the face at exactly that point, "
    "as sounds a person makes, not as scripted words."
)


def framing(aspect: str) -> str:
    shape = {"9:16": "vertical 9:16", "3:4": "vertical 3:4", "1:1": "square 1:1"}.get(aspect, f"horizontal {aspect}")
    return (
        f"{shape}, composed for a phone screen. Medium close-up: head and shoulders, eyes about one "
        f"third from the top of the frame, chin a little above the middle, shirt and chest filling "
        f"the lower third. The face stays centered. Everything that matters happens in the upper "
        f"two thirds of the frame and away from the far right edge. The camera keeps the same "
        f"height and distance for the whole take and ends in the framing it started with."
    )


# --------------------------------------------------------------------------- prompting rules
MUSE_RULES = """\
Rules for Muse Video 2 (they come from testing; follow them as constraints, not suggestions):
1. Write the prompt like a shooting script a crew could follow, not one dense paragraph: scene lock,
   framing, look, performance, voice and sound, then a timecoded timeline with ONE clear action per
   beat, each described as a start state and an end state.
2. Lock the cast. A reference image fixes appearance only. Say the person matches the reference
   exactly (face, hair, skin tone, clothing) and is identical in every second. Everything about
   motion, light and camera must still be written out.
3. Close every open choice: light source, direction, time of day, lens, distance, where the camera
   ends up. Whatever you leave open, the model decides differently on every run.
4. Tie emotion to a visible action (a raised eyebrow, a half-smile, a held beat, a glance over the
   shoulder and back to the lens), never to an emotion word alone.
5. Strengths: acting, expressions, natural dialogue, physically plausible camera, relighting,
   weather. Weaknesses: action, object handling, faces and bodies drifting. So: exactly one person,
   no hands in frame, no props handled, slow head movement, mouth unobstructed, facing the lens. All
   spectacle happens in the environment and the light, never through hands or objects.
6. Motion reads as real when two distinct states have a clear transition: a boringly normal first
   half, then fast, unmistakable changes. Impossible states should still be photoreal (instant
   night, summer snow) so the proof is that it happened in one take, not that it looks like CGI.
7. Phone-native, never cinematic: raw front-camera footage, deep focus, real skin texture, a
   handheld float, exposure that breathes. Polished lighting and shallow depth of field read as fake.
8. Compose for a phone screen: eyes a third from the top, face centered, the action in the upper
   two thirds and away from the far right edge. Frame one is already in motion and the first word
   lands within half a second, because viewers decide whether to keep watching almost immediately.
9. Voice: the model performs the quoted lines itself, so an attached voice track is a voice
   reference, not a soundtrack. Name it as the speaker's voice, quote every line exactly, and write
   nonverbal sounds (breath in, short laugh, breath out, "hmm") in parentheses between the quotes so
   they are heard and seen. Describe the ambience for each state, including where it stops. No music.
10. There is no negative-prompt field. State what must hold ("no hands are visible") instead of
    what to avoid.
11. Do not rely on text rendered inside the video. Captions and labels are added in post.
12. Pacing: about 2 spoken words per second including pauses. Give every visual change at least a
    second of silence to land before the next line.
13. Vertical platforms replay a video automatically, so end where you began: the last second
    returns to the opening state and the final frame matches the first. A selfie loops naturally
    on the eyes: it opens with them lifting from the screen to the lens and ends with them dropping
    back to the screen.
"""

TAG_NOTE = (
    "Reference tags: @Image1 is the face reference photo. @Audio1 is the voice reference (when "
    "attached): the speaker's own voice performing the lines."
)

CUE_NOTE = (
    "Nonverbal cues: put them in the line text in square brackets, exactly where they happen. "
    f"Allowed: {', '.join('[' + cue + ']' for cue in CUES)}. Use two to five across the script, "
    "where a real person would make that sound: a breath in before the first word, a laugh at their "
    "own joke, a breath out before a confession. The video model performs all of them, on camera. "
    "The voice model performs [laughter], [chuckle], [hm] and [shiver] too, so prefer those where "
    "the sound matters most. Cues are not counted as words."
)

# --------------------------------------------------------------------------- schemas
LINE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["id", "beat", "text", "emotion", "speed", "pause_after", "visual"],
    "properties": {
        "id": {"type": "integer"},
        "beat": {"type": "string", "enum": BEATS},
        "text": {"type": "string"},
        "emotion": {"type": "string", "enum": EMOTIONS},
        "speed": {"type": "number"},
        "pause_after": {"type": "number"},
        "visual": {"type": "string"},
    },
}

PLAN_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["title", "logline", "reveal", "cast_lock", "setting", "lines", "captions", "sfx"],
    "properties": {
        "title": {"type": "string"},
        "logline": {"type": "string"},
        "reveal": {"type": "string", "enum": list(REVEALS)},
        "cast_lock": {"type": "string"},
        "setting": {"type": "string"},
        "lines": {"type": "array", "items": LINE_SCHEMA},
        "captions": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["text", "line_id", "hold_s"],
                "properties": {
                    "text": {"type": "string"},
                    "line_id": {"type": "integer"},
                    "hold_s": {"type": "number"},
                },
            },
        },
        "sfx": {"type": "string"},
    },
}

TRIM_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["lines", "rationale"],
    "properties": {"lines": {"type": "array", "items": LINE_SCHEMA}, "rationale": {"type": "string"}},
}

DIRECT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["video_prompt", "frame_checks"],
    "properties": {
        "video_prompt": {"type": "string"},
        "frame_checks": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["t", "expect"],
                "properties": {"t": {"type": "number"}, "expect": {"type": "string"}},
            },
        },
    },
}

CRITIQUE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["scores", "verdict", "problems", "prompt_fixes", "revised_video_prompt"],
    "properties": {
        "scores": {
            "type": "object",
            "additionalProperties": False,
            "required": ["opening_realism", "reveal_clarity", "identity_consistency", "framing"],
            "properties": {
                "opening_realism": {"type": "integer"},
                "reveal_clarity": {"type": "integer"},
                "identity_consistency": {"type": "integer"},
                "framing": {"type": "integer"},
            },
        },
        "verdict": {"type": "string"},
        "problems": {"type": "array", "items": {"type": "string"}},
        "prompt_fixes": {"type": "array", "items": {"type": "string"}},
        "revised_video_prompt": {"type": "string"},
    },
}


def word_budget(duration: int) -> int:
    """Spoken words that fit while leaving silent beats for the visual changes to land."""
    return max(8, int((duration - 5.0) * 2.0))


# --------------------------------------------------------------------------- house plan
SAMPLE_PLAN = {
    "title": "Spot the Fake",
    "logline": "A golden-hour rooftop selfie dares you to find the one fake thing in it, then "
               "admits it is the speaker, who proves it by switching off the sun, making it snow "
               "and deleting the set.",
    "reveal": "director",
    "cast_lock": (
        "the person in @Image1: match face, hairstyle, skin tone, facial hair, glasses and "
        "clothing exactly as in the reference, identical in every second"
    ),
    "setting": (
        "a city rooftop in late summer, about twenty minutes before sunset. The low sun sits at "
        "frame-right just behind the speaker's shoulder, so their hair is rim-lit and one cheek is "
        "warm orange while the rest of the face is in soft open shade. Behind them: a waist-high "
        "brick parapet, a clothesline with a white bedsheet and two dish towels, a string of "
        "unlit café bulbs along the parapet, one gray city pigeon standing on the parapet at "
        "frame-left, a small water tower and a soft apartment skyline. A light, gusty breeze"
    ),
    "lines": [
        {
            "id": 1, "beat": "hook", "emotion": "happy", "speed": 1.0, "pause_after": 0.3,
            "text": "[inhale] Okay, one thing in this video is fake. Spot it.",
            "visual": "Frame one is already moving: the phone is settling at arm's length and "
                      "steadies within half a second, while the speaker's eyes lift from their own "
                      "image on the screen to the lens. A quick breath in through the nose, a "
                      "small conspiratorial smile, and they start talking at once. Eyebrows flick "
                      "up on 'fake'; a tiny nod on 'Spot it.'",
        },
        {
            "id": 2, "beat": "realism", "emotion": "curious", "speed": 1.0, "pause_after": 0.3,
            "text": "The sunset? The laundry?",
            "visual": "On 'sunset' they tip their head toward the low sun at frame-right, and its "
                      "flare washes the lens for a moment while the exposure dips and recovers. On "
                      "'laundry' they glance back over their shoulder as a gust fills the bedsheet "
                      "on the line; the same gust moves their collar and hair. Eyes return to the "
                      "lens.",
        },
        {
            "id": 3, "beat": "realism", "emotion": "happy", "speed": 1.0, "pause_after": 0.45,
            "text": "That pigeon? [laughter] He's a little suspicious.",
            "visual": "They look across at the pigeon on the parapet at frame-left. It cocks its "
                      "head and stares straight into the camera. The speaker laughs once, "
                      "shoulders bouncing, then turns back to the lens with narrowed eyes and a "
                      "crooked smile on 'suspicious'.",
        },
        {
            "id": 4, "beat": "turn", "emotion": "curious", "speed": 1.0, "pause_after": 0.7,
            "text": "Give up?",
            "visual": "Eyebrows up, chin dipped, a patient half-smile held on the lens. One "
                      "natural blink. Behind them everything carries on as normal.",
        },
        {
            "id": 5, "beat": "turn", "emotion": "calm", "speed": 0.8, "pause_after": 0.7,
            "text": "[exhale] It's me.",
            "visual": "The smile drains to a calm deadpan. A slow breath out through the nose, "
                      "then they say it quietly without blinking. As they say it the breeze dies: "
                      "the sheet hangs limp, the hair settles, the street noise thins out. They "
                      "hold eye contact.",
        },
        {
            "id": 6, "beat": "command", "emotion": "confident", "speed": 1.0, "pause_after": 0.4,
            "text": "Watch this.",
            "visual": "A small lean toward the lens and one raised eyebrow. The world is still "
                      "completely normal and photographic.",
        },
        {
            "id": 7, "beat": "command", "emotion": "confident", "speed": 0.9, "pause_after": 1.3,
            "text": "Lights out.",
            "visual": "Exactly on 'out' the sun switches off like a lamp. Within half a second it "
                      "is full night: deep navy sky, lit windows across the skyline, the string of "
                      "bulbs along the parapet now glowing warm. The camera reacts like a phone at "
                      "night: the exposure jumps, fine low-light grain appears and detail softens "
                      "slightly. The speaker, in the same position and framing, is lit by the warm "
                      "bulbs from frame-left and the cool glow of the phone screen. They glance up "
                      "at the dark sky and back with a small satisfied smirk.",
        },
        {
            "id": 8, "beat": "command", "emotion": "happy", "speed": 1.0, "pause_after": 1.0,
            "text": "Let it snow. [shiver]",
            "visual": "On 'snow' thick, slow snowflakes begin to fall through the bulb light. They "
                      "land and stay in the speaker's hair and on their shoulders, and their "
                      "breath shows as vapor. They look up, blink as a flake lands on their "
                      "lashes, let out a shivery 'brr' that fogs in the air, and grin in disbelief "
                      "back at the lens.",
        },
        {
            "id": 9, "beat": "command", "emotion": "calm", "speed": 0.9, "pause_after": 0.9,
            "text": "And... cut.",
            "visual": "They close their eyes on 'And'. Exactly on 'cut' the whole set is deleted "
                      "in a single frame: roof, bulbs, skyline, sky and falling snow are gone, "
                      "replaced by an endless seamless pale-gray void with flat, shadowless light. "
                      "Only the speaker remains, in the same framing, a few snowflakes still "
                      "melting in their hair. They open their eyes. Every background sound has "
                      "stopped.",
        },
        {
            "id": 10, "beat": "origin", "emotion": "calm", "speed": 1.0, "pause_after": 0.5,
            "text": "No roof, no camera. Just one photo and an AI voice.",
            "visual": "In the empty void they speak plainly to the lens: a tiny shake of the head "
                      "on each 'no', raised eyebrows on 'one photo'. The last snowflakes in their "
                      "hair melt away. No background, no horizon, no shadows.",
        },
        {
            "id": 11, "beat": "punch", "emotion": "confident", "speed": 0.95, "pause_after": 0.0,
            "text": "[hm] Looks real? Look again.",
            "visual": "A low, amused 'hmm' with a slow one-sided smile, then one raised eyebrow on "
                      "'Looks real?'. Exactly on 'again' the rooftop is back in a single frame, "
                      "exactly as it was in the first second: golden hour, the low sun at "
                      "frame-right, the sheet lifting on the line, the pigeon on the parapet. The "
                      "speaker holds a small conspiratorial smile on the lens for a beat, then "
                      "their eyes drop to their own image on the screen, which is exactly where "
                      "the video began, so the last frame matches the first.",
        },
    ],
    "captions": [
        {"text": "IT'S ME.", "line_id": 5, "hold_s": 1.4},
        {"text": "LIGHTS OUT", "line_id": 7, "hold_s": 1.6},
        {"text": "LET IT SNOW", "line_id": 8, "hold_s": 1.6},
        {"text": "CUT.", "line_id": 9, "hold_s": 1.4},
        {"text": "LOOKS REAL?\nLOOK AGAIN.", "line_id": 11, "hold_s": 2.6},
    ],
    "sfx": "Recorded on the phone's own microphone. Rooftop at golden hour: a gusty breeze that "
           "buffets the mic softly, the bedsheet and towels flapping, distant traffic, a far-off "
           "siren, the pigeon's claws ticking on brick. On 'It's me' the breeze and the street "
           "thin to a hush. On 'Lights out' a soft electrical click, then the faint hum of the "
           "bulbs and a quieter night-time city. On 'Let it snow' the sound closes in the way "
           "snow deadens a street, and the speaker's breathing is audible. On 'cut' every ambient "
           "sound stops at once: dead silence, then only the close, dry voice with no room tone "
           "at all. On 'again' the golden-hour rooftop sound is back at once: breeze, flapping "
           "sheet, distant traffic.",
}


def sample_plan() -> dict:
    return copy.deepcopy(SAMPLE_PLAN)


# --------------------------------------------------------------------------- validation
def _clean_cues(text: str, notes: list[str], index: int) -> str:
    def keep(match: re.Match) -> str:
        cue = match.group(1).lower()
        if cue in CUES:
            return f"[{cue}]"
        notes.append(f"line {index}: dropped unknown cue [{match.group(1)}]")
        return " "
    return re.sub(r"\s+", " ", _CUE.sub(keep, text)).strip()


def _lines_of(plan: dict) -> list[dict]:
    """The plan's lines, after checking that the plan, its lines and its captions are the right kind of thing."""
    if not isinstance(plan, dict):
        raise ValueError("it must be a JSON object")
    lines = plan.get("lines")
    if not isinstance(lines, list) or not lines:
        raise ValueError("plan has no lines")
    for index, line in enumerate(lines, 1):
        if not isinstance(line, dict):
            raise ValueError(f'line {index} must be an object with a "text"')
    captions = plan.get("captions", [])
    if not isinstance(captions, list) or not all(isinstance(c, dict) for c in captions):
        raise ValueError('"captions" must be a list of objects')
    return lines


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value)      # json reads NaN and Infinity too


def readable_plan(plan: dict) -> dict:
    """A plan.json as the later steps read it: as written, with what is optional filled in. It may have been
    edited by hand, so ValueError names anything the steps could not work with."""
    lines = _lines_of(plan)
    ids: set[int] = set()
    for index, line in enumerate(lines, 1):
        if not isinstance(line.get("text"), str) or not spoken_text(line["text"]):
            raise ValueError(f'line {index} has no spoken words in "text"')
        number = line.setdefault("id", index)
        if not isinstance(number, int) or number in ids:
            raise ValueError(f'line {index} needs a whole-number "id" of its own')
        ids.add(number)
        for key, default in (("speed", 1.0), ("pause_after", 0.5)):
            if not _is_number(line.setdefault(key, default)):
                raise ValueError(f'line {index}: "{key}" must be a number')
        for key, default in (("emotion", "neutral"), ("beat", "realism"), ("visual", "")):
            if not isinstance(line.setdefault(key, default), str):
                raise ValueError(f'line {index}: "{key}" must be text')
    for caption in plan.setdefault("captions", []):
        if not (isinstance(caption.get("text"), str) and isinstance(caption.get("line_id"), int)
                and _is_number(caption.setdefault("hold_s", 2.5))):
            raise ValueError('each caption needs "text", a "line_id" number and, if given, a "hold_s" number')
    if plan.get("reveal") not in list(REVEALS):
        plan["reveal"] = DEFAULT_REVEAL
    return plan


def check_scene(plan: dict) -> None:
    """The video prompt is written from these as well as from the lines."""
    for key in ("cast_lock", "setting", "sfx"):
        if not isinstance(plan.get(key), str):
            raise ValueError(f'it has no "{key}" text (examples/sample_plan.json shows the shape)')


def validate_plan(plan: dict) -> tuple[dict, list[str]]:
    """Clean a plan in place and return (plan, warnings). Raises ValueError if unusable."""
    notes: list[str] = []
    lines = _lines_of(plan)
    old_ids = {}
    for index, line in enumerate(lines, 1):
        old_ids[line.get("id")] = index
        line["id"] = index
        text = str(line.get("text", "")).replace("<", "").replace(">", "").strip()
        text = _clean_cues(text, notes, index)
        if not spoken_text(text):
            raise ValueError(f"line {index} has no spoken words")
        line["text"] = text
        speed = float(line.get("speed", 1.0))
        line["speed"] = min(1.25, max(0.75, speed))
        pause = float(line.get("pause_after", 0.5))
        line["pause_after"] = min(2.0, max(0.0, pause)) if index < len(lines) else 0.0
        if line.get("emotion") not in EMOTIONS:
            line["emotion"] = "neutral"
        if line.get("beat") not in BEATS:
            line["beat"] = "realism"
        line.setdefault("visual", "")
    valid_ids = {line["id"] for line in lines}
    kept = []
    for caption in plan.get("captions", []):
        caption["line_id"] = old_ids.get(caption.get("line_id"), caption.get("line_id"))
        if caption.get("line_id") in valid_ids and str(caption.get("text", "")).strip():
            caption["hold_s"] = min(5.0, max(1.0, float(caption.get("hold_s", 2.5))))
            kept.append(caption)
        else:
            notes.append(f"dropped caption {caption.get('text')!r}: unknown line_id")
    plan["captions"] = kept
    if plan.get("reveal") not in REVEALS:
        notes.append(f"unknown reveal {plan.get('reveal')!r}; using {DEFAULT_REVEAL!r}")
        plan["reveal"] = DEFAULT_REVEAL
    return plan, notes


def word_count(plan: dict) -> int:
    return sum(len(spoken_text(line["text"]).split()) for line in plan["lines"])


# --------------------------------------------------------------------------- fallback prompt
def _first_sentences(text: str, count: int) -> str:
    return " ".join(re.split(r"(?<=[.!?])\s+", text.strip())[:count])


def fallback_video_prompt(
    plan: dict,
    spans: list[dict],
    *,
    duration: int,
    aspect: str = "9:16",
    audio_ref: bool = True,
    only_first_line: bool = False,
) -> str:
    """Deterministic Muse prompt in house style. Used as the baseline Claude improves on, and as
    the fallback when Claude is unavailable. `spans` are measured: [{id,start,end,text}]."""
    by_id = {line["id"]: line for line in plan["lines"]}
    use = spans[:1] if only_first_line else spans

    def row_start(index: int) -> float:
        """A row starts on its first word, or a little earlier when the line opens with a sound
        the voice track does not contain (a breath before a confession needs its own moment)."""
        if index == 0:
            return 0.0
        start = use[index]["start"]
        if leads_with_unvoiced_cue(by_id[use[index]["id"]]["text"]):
            start = max(use[index - 1]["end"] + 0.1, start - 0.6)
        return start

    rows = []
    for index, span in enumerate(use):
        line = by_id[span["id"]]
        begin = row_start(index)
        end = duration if index == len(use) - 1 else row_start(index + 1)
        words_at = ""
        if index == 0:
            words_at = f"The first word lands at {span['start']:.1f}s. "
        elif begin < span["start"] - 0.05:
            words_at = f"The words begin at {span['start']:.1f}s. "
        rows.append(
            f"{begin:.1f}-{end:.1f}s: {line['visual']} {words_at}"
            f"The speaker says, over about {max(span['end'] - span['start'], 0.3):.1f}s, lips in sync: "
            f"{muse_dialogue(line['text'])}"
        )
    if audio_ref:
        voice = (
            "the speaker's voice is the voice in @Audio1: the same timbre, pitch, accent, "
            "unhurried pace and small human sounds. "
        )
    else:
        voice = "a natural, casual adult voice that fits the speaker. "
    ambience = _first_sentences(plan["sfx"], 2) if only_first_line else plan["sfx"]
    reveal_note = "" if only_first_line else f"REVEAL DIRECTION: {REVEALS[plan['reveal']]['direction']}\n"
    loop = "" if only_first_line else " The last frame matches the first, so the video loops."
    return (
        f"FORMAT: {duration}-second selfie video filmed on a phone. One continuous take in real "
        f"time: the camera and the speaker never cut, jump, zoom or change speed; only the world "
        f"around them changes. No on-screen text or graphics.{loop}\n"
        f"CAST (locked): {plan['cast_lock']}. Exactly one person in frame. The phone-holding arm "
        f"and the free hand stay out of frame; no hands are visible and no props are handled.\n"
        f"SETTING: {plan['setting']}.\n"
        f"FRAMING: {framing(aspect)}\n"
        f"LOOK: {PHONE_LOOK}\n"
        f"PERFORMANCE: {PERFORMANCE}\n"
        f"VOICE AND SOUND: {voice}{VOICE_RULES} Ambience: {ambience} No music.\n"
        f"{reveal_note}"
        f"TIMELINE:\n" + "\n".join(rows)
    )

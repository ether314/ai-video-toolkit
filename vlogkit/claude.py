"""Claude as writer, script doctor, director and QA, called through OpenRouter chat completions.

One OpenRouter key drives both Claude and Muse. Every call asks for schema-constrained JSON.
"""
from __future__ import annotations

import base64
import json
import re
from pathlib import Path

from . import http, playbook as pb
from .config import Settings

_MIME = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}


def data_url(path: Path) -> str:
    mime = _MIME.get(path.suffix.lower(), "image/jpeg")
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"


def _parse_json(text: str) -> dict:
    text = text.strip()
    fenced = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.S)
    if fenced:
        text = fenced.group(1)
    try:
        return json.loads(text)
    except ValueError:
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 < end:
            return json.loads(text[start : end + 1])
        raise


def chat_json(
    st: Settings,
    *,
    system: str,
    user: str,
    schema: dict,
    name: str,
    images: list[Path] | None = None,
    max_tokens: int = 8000,
) -> dict:
    content: list[dict] = [{"type": "text", "text": user}]
    for image in images or []:
        content.append({"type": "image_url", "image_url": {"url": data_url(image)}})
    payload = {
        "model": st.claude_model,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": content},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": name, "strict": True, "schema": schema},
        },
    }
    headers = {"Authorization": f"Bearer {st.openrouter()}", "Content-Type": "application/json"}
    url = f"{st.openrouter_origin}/api/v1/chat/completions"
    for attempt in (1, 2):
        reply = http.call("OpenRouter (Claude)", "POST", url, headers=headers, json=payload, timeout=300)
        message = (reply.json().get("choices") or [{}])[0].get("message", {})
        text = message.get("content") or ""
        try:
            return _parse_json(text)
        except ValueError:
            if attempt == 2:
                break
            payload["messages"] += [
                {"role": "assistant", "content": text or "(empty)"},
                {"role": "user", "content": "That was not valid JSON for the schema. Reply with the JSON object only."},
            ]
    raise http.ApiError("OpenRouter (Claude)", 200, "model did not return valid JSON twice")


# --------------------------------------------------------------------------- 1. writer's room
def plan_episode(
    st: Settings,
    *,
    brief: str,
    reveal: str,
    name: str,
    duration: int,
    face: Path | None,
) -> dict:
    max_words = pb.word_budget(duration)
    system = f"""You are the writer-director of a {duration}-second, single-take selfie video made for phone screens, whose whole point is a playful "this is not real" reveal. You write for two machines: Cartesia Sonic (a reference performance in the speaker's synthetic voice) and Meta Muse Video 2 (picture and sound; it performs the lines itself, on camera).

THE SHAPE, in this order:
- hook (the first four seconds): the first word lands within half a second and gives the viewer a reason to stay, such as a dare or an open question. Casual, mid-activity.
- realism (about 25%): the audience should genuinely believe this. Point at small, specific, human details a faker would skip: light on skin, something unscripted happening behind the speaker, a joke at their own expense. One laugh.
- turn (about 10%): a short deadpan admission to camera with a held pause before it. The audience should feel the floor tilt.
- proof (about 30%): lines tagged "command" or "reveal". Something impossible happens in the ENVIRONMENT around the speaker, never through hands or props, inside the same unbroken take. For the "director" preset the speaker gives two or three very short spoken commands and the world obeys each one instantly; give each command its own line and at least a second of pause_after so the change can land.
- origin (about 15%): one plain line, tagged "origin", saying what this was really made from: one photo and an AI voice. It must say out loud that the voice is synthetic, and it must contain the word "photo".
- punch (about 10%): the takeaway in a few words. On its very last word the opening scene snaps back exactly as it was in the first second, so the video loops; say so in that line's `visual`.

{pb.MUSE_RULES}
{pb.TAG_NOTE}
{pb.CUE_NOTE}

WORDS: at most {max_words} spoken words in total (cues do not count). Short sentences, contractions, written the way a person would actually say them out loud. Prefer complete short phrases to single words. Each line gets one emotion from the allowed list, a speed (0.9 to 1.1 normally), a pause_after in seconds (0.3 to 1.6; it is real silence between this line's last sound and the next line's first, so give 0.8 or more wherever the picture has to change), and a `visual` describing exactly what the camera sees during that line, following the Muse rules. In `visual`, call the person "the speaker" and "they".

The speaker is called {name}; write in first person. Never claim the voice or face belongs to anyone else.

If a reference photo is attached, fill `cast_lock` from what is VISIBLE only (apparent age range, hair, skin tone, facial hair, glasses, clothing). Do not identify the person or infer anything not visible. Always begin `cast_lock` with "the person in @Image1:" and end with "identical in every second". Without a photo, write a neutral placeholder in that same form.

`setting` closes every choice: place, time of day, where the light comes from, and what is behind the speaker on which side of the frame. `sfx` describes the ambience for each state of the video, including the moment it stops.

Captions are added in post. Every spoken phrase is captioned automatically, so `captions` is only for 3 to 5 short ALL-CAPS emphasis cards. Each one replaces the automatic caption of one short, punchy line (the admission, each command, the last line) and is tied to that line_id with a hold in seconds.

Return only JSON matching the schema."""
    user = (
        f"BRIEF: {brief}\n\nREVEAL PRESET ({reveal}, risk {pb.REVEALS[reveal]['risk']}): "
        f"{pb.REVEALS[reveal]['direction']}\n\nDURATION: {duration}s. WORD BUDGET: {max_words}. "
        f"SPEAKER NAME: {name}.\n\nHere is a reference sample of the house style (do NOT copy it; write "
        f"a fresh episode with a different setting, jokes and incidental details):\n"
        f"{json.dumps(pb.SAMPLE_PLAN, indent=1)}"
    )
    plan = chat_json(
        st, system=system, user=user, schema=pb.PLAN_SCHEMA, name="plan", images=[face] if face else None
    )
    plan["reveal"] = reveal
    return plan


# --------------------------------------------------------------------------- 2. script doctor
def trim_script(
    st: Settings,
    *,
    plan: dict,
    spans: list[dict],
    budget_s: float,
    duration: int,
) -> list[dict]:
    system = f"""You are a script doctor. The synthetic voice track was rendered and measured; it runs too long for a {duration}-second video. Tighten the script so the speech ends by {budget_s:.1f}s while keeping every beat in order (hook, realism, turn, the proof lines, origin, punch), the origin line's admission that the voice is AI and its word "photo", and the punchline. Cut adjectives and asides first, then compress the realism beat; never cut the turn or a command. Keep the nonverbal cues in square brackets where they still fit. Keep ids ascending from 1 and keep each line's `visual` consistent with its new text. Return only JSON matching the schema."""
    measured = [
        {"id": s["id"], "start": round(s["start"], 2), "end": round(s["end"], 2), "text": s["text"]}
        for s in spans
    ]
    user = (
        f"Measured speech ends at {spans[-1]['end']:.1f}s; target {budget_s:.1f}s.\n"
        f"Measured timings:\n{json.dumps(measured, indent=1)}\n\nCurrent plan lines:\n"
        f"{json.dumps(plan['lines'], indent=1)}"
    )
    result = chat_json(st, system=system, user=user, schema=pb.TRIM_SCHEMA, name="trim")
    return result["lines"]


# --------------------------------------------------------------------------- 3. director
def direct_video(
    st: Settings,
    *,
    plan: dict,
    spans: list[dict],
    duration: int,
    aspect: str,
    audio_ref: bool,
    baseline: str,
) -> dict:
    system = f"""You are the director writing the final Muse Video 2 prompt. A baseline prompt in house style is provided with the measured voice-track timecodes already filled in. Improve it: sharpen the visuals, close open choices (light direction, lens, where the camera ends), make every emotion a visible action, keep the first half looking like raw phone footage, and make each change in the proof land fast and exactly on its word. Keep the section labels (FORMAT, CAST, SETTING, FRAMING, LOOK, PERFORMANCE, VOICE AND SOUND, REVEAL DIRECTION, TIMELINE), keep every spoken line quoted exactly together with its parenthetical nonverbal sounds, keep the measured timecodes, and keep it under 12000 characters.

{pb.MUSE_RULES}
{pb.TAG_NOTE}

Also return 6 to 8 `frame_checks`: single timestamps (seconds) with one sentence on what a keyframe at that moment must show, covering the realistic opening, the turn, each state of the proof and the final frame. A reviewer will use them to grade the render. Return only JSON matching the schema."""
    user = (
        f"Duration {duration}s, aspect {aspect}, voice track attached as @Audio1: {audio_ref}.\n\n"
        f"BASELINE PROMPT:\n{baseline}"
    )
    return chat_json(st, system=system, user=user, schema=pb.DIRECT_SCHEMA, name="direct")


# --------------------------------------------------------------------------- 4. QA
def critique_video(
    st: Settings,
    *,
    plan: dict,
    video_prompt: str,
    frames: list[tuple[float, Path]],
    frame_checks: list[dict],
) -> dict:
    system = """You are QA for an AI-generated vlog. You are given keyframes from the render (in time order, each labeled) plus what each moment was supposed to show. Grade honestly: opening_realism (does the first half pass for raw phone footage, or does it look lit, graded or smoothed?), reveal_clarity, identity_consistency (same face and clothing across frames) and framing (face centered with the eyes about a third from the top, no hands, one person), each 1-10. Name concrete problems you can see, give prompt fixes as short imperative edits, and return a revised full prompt that applies them without changing the dialogue. Return only JSON matching the schema."""
    labels = "\n".join(f"Frame {i + 1}: t={t:.1f}s" for i, (t, _) in enumerate(frames))
    user = (
        f"Frames (in order):\n{labels}\n\nExpected moments:\n{json.dumps(frame_checks, indent=1)}\n\n"
        f"Prompt used:\n{video_prompt}"
    )
    return chat_json(
        st,
        system=system,
        user=user,
        schema=pb.CRITIQUE_SCHEMA,
        name="critique",
        images=[path for _, path in frames],
    )

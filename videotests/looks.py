"""The paid test cases: Claude looks at sampled frames for what measuring cannot see.

It goes through the same OpenRouter call as the rest of the pipeline. It only runs when asked for,
after showing an estimate. It judges stills, so motion that only looks wrong in playback can slip by.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

from vlogkit import claude, media
from vlogkit.config import Settings

from .checks import FAIL, PASS, SKIP, WARN, result

DEFECTS = {
    "body": "Arms, legs and body look right",
    "hands": "Hands look right",
    "teeth": "Teeth and mouth look right",
    "face": "Faces look right",
    "identity": "Same person or character throughout",
    "text": "No garbled text",
    "morphing": "Nothing melts or morphs",
    "objects": "Nothing pops in, vanishes, multiplies or is missing parts",
    "blur": "No part turns soft or smeared",
    "physics": "Contact and physics make sense",
}
MAX_FRAMES = 12
# US dollars per million tokens for the default model (Claude Sonnet), used only for the estimate.
PRICE_IN, PRICE_OUT = 2.0, 10.0

SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["findings", "summary"],
    "properties": {
        "findings": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["defect", "severity", "frame", "what"],
                "properties": {
                    "defect": {"type": "string", "enum": list(DEFECTS)},
                    "severity": {"type": "string", "enum": ["minor", "major"]},
                    "frame": {"type": "integer"},
                    "what": {"type": "string"},
                },
            },
        },
        "summary": {"type": "string"},
    },
}

SYSTEM = """You review still frames from an AI-generated video before it is posted. Report only defects you can actually see in a frame, each with the frame number. "major" means an ordinary viewer scrolling on a phone would notice it; "minor" means only a careful look finds it. "body" covers extra, missing, merged or impossibly bent limbs. Do not report style choices, motion blur, or a change the creator asked for (listed under "intended"). "objects" covers people, things and background items that appear, disappear, duplicate, split, or change shape or color with no visible cause, or lack parts they should have: compare neighboring frames and give the first frame where it differs. "blur" is a face, hand or other part that turns soft or smeared in some frames while sharp in others, without moving fast enough to explain it. For "identity", compare how the subject looks from frame to frame and against the reference picture if one is given: hair, facial features, clothing and proportions. Never say or guess who anyone is. An empty findings list is a good answer when the frames are clean."""


def frame_times(duration: float, count: int = MAX_FRAMES) -> list[float]:
    count = max(4, min(count, MAX_FRAMES))
    return [round(min(0.3 + i * (duration - 0.5) / (count - 1), max(duration - 0.2, 0.0)), 2) for i in range(count)]


def estimate_usd(duration: float, *, reference: bool = False) -> float:
    images = len(frame_times(duration)) + (1 if reference else 0)
    tokens_in = images * 750 + 1200
    return round((tokens_in * PRICE_IN + 4000 * PRICE_OUT) / 1_000_000, 2)


def judge(st: Settings, video: Path, *, duration: float, reference: Path | None = None,
          intended: str = "", known_defects: list[str] | None = None) -> tuple[list[dict], str]:
    """(one result per defect kind, the reviewer's summary)."""
    with tempfile.TemporaryDirectory() as tmp:
        frames = media.extract_frames(Path(video).resolve(), frame_times(duration), Path(tmp))
        images = [path for _, path in frames]
        labels = "\n".join(f"Frame {i + 1}: t={t:.1f}s" for i, (t, _) in enumerate(frames))
        if reference and Path(reference).is_file():
            images.append(Path(reference))
            labels += f"\nImage {len(images)}: the reference picture of the subject."
        user = f"Frames, in order:\n{labels}\n\nIntended: {intended or 'nothing special'}"
        if known_defects:
            user += "\nThis format often goes wrong like this, so look for it: " + json.dumps(known_defects)
        reply = claude.chat_json(st, system=SYSTEM, user=user, schema=SCHEMA, name="video_looks", images=images,
                                 max_tokens=16000)
    return to_results(reply, [t for t, _ in frames]), str(reply.get("summary", ""))[:600]


def placeholders() -> list[dict]:
    """One skipped result per defect kind, so that a person can mark what they saw without paying for a look."""
    return [result(f"looks_{kind}", "looks", title, SKIP, "not checked: ask for a look, or mark what you see")
            for kind, title in DEFECTS.items()]


def to_results(reply: dict, times: list[float]) -> list[dict]:
    """Turn the reviewer's findings into one test result per defect kind."""
    results = []
    findings = [f for f in reply.get("findings") or [] if isinstance(f, dict)]
    for kind, title in DEFECTS.items():
        mine = [f for f in findings if f.get("defect") == kind]
        status = FAIL if any(f.get("severity") == "major" for f in mine) else WARN if mine else PASS
        spans = []
        for finding in mine:
            index = finding.get("frame")
            if isinstance(index, int) and 1 <= index <= len(times):
                spans.append((max(times[index - 1] - 0.2, 0.0), times[index - 1] + 0.2))
        detail = "; ".join(str(f.get("what", ""))[:160] for f in mine[:3]) or "nothing seen in the sampled frames"
        results.append(result(f"looks_{kind}", "looks", title, status, detail, spans))
    return results

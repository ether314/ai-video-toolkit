"""Turn a theme into the two things the generators take: a vlog brief and a video prompt.

Theme text comes from outside (articles, pasted rows), so it is used only as a description of
what to make and always shown to you to edit before anything is rendered.
"""
from __future__ import annotations


def seconds_for(theme: dict) -> int:
    """The theme's usual length, kept inside what Muse Video 2 renders in one take."""
    return max(4, min(int(theme.get("typical_seconds") or 12), 30))


def vlog_brief(theme: dict) -> str:
    """For `vlog.py plan --brief`."""
    parts = [
        f"A selfie video that plays on the current short-video trend \"{theme['name']}\".",
        theme.get("description", ""),
        f"Opening beat: {theme['hook'].rstrip('.!? ')}." if theme.get("hook") else "",
        "Keep the speaker honest about being AI-generated, and keep one continuous take.",
    ]
    return " ".join(p.strip() for p in parts if p.strip())


def clip_prompt(theme: dict, *, seconds: int | None = None) -> str:
    """A starting prompt for a clip with no script: edit it before rendering."""
    seconds = seconds or seconds_for(theme)
    hook = theme.get("hook") or "something is already moving in the very first frame"
    return (
        f"FORMAT: {seconds}-second vertical 9:16 video for a phone screen. One continuous take.\n"
        f"IDEA (from the trend \"{theme['name']}\"): {theme.get('description') or theme['name']}\n"
        f"FIRST SECOND: {hook}. The picture is in motion from frame one.\n"
        "PEOPLE: original, adult, fictional people or characters only. Nobody real is depicted.\n"
        "FRAMING: subject centered, important action in the upper two thirds, clear of the right edge.\n"
        "LOOK: raw phone footage, natural light, deep focus, real textures.\n"
        "SOUND: natural ambience and effects. No music (add a licensed sound in the app when posting).\n"
        "ENDING: the last second returns to the opening picture, so the video loops."
    )

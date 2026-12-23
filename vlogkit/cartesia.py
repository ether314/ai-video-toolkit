"""Cartesia: Sonic text-to-speech one line at a time (so every line's timing is measurable), and
Ink speech-to-text with word timestamps (so captions follow what was actually said)."""
from __future__ import annotations

import re
from pathlib import Path

from . import http, playbook as pb
from .config import ConfigError, Settings


def _headers(st: Settings) -> dict:
    return {
        "Authorization": f"Bearer {st.cartesia()}",
        "Cartesia-Version": st.cartesia_version,
        "Content-Type": "application/json",
    }


def list_voices(st: Settings, query: str | None = None, limit: int = 100) -> list[dict]:
    params = {"limit": limit}
    if query:
        params["q"] = query
    reply = http.call(
        "Cartesia", "GET", f"{st.cartesia_origin}/voices", headers=_headers(st), params=params
    )
    body = reply.json()
    return body["data"] if isinstance(body, dict) else body


def resolve_voice_id(st: Settings) -> str:
    """Use CARTESIA_VOICE_ID if set; otherwise look the voice up by CARTESIA_VOICE_NAME."""
    if st.cartesia_voice_id:
        return st.cartesia_voice_id
    name = st.cartesia_voice_name
    voices = list_voices(st, query=name)
    exact = [v for v in voices if str(v.get("name", "")).strip().lower() == name.strip().lower()]
    pool = exact or voices
    if not pool:
        raise ConfigError(
            f"No Cartesia voice matches {name!r}. Run `python vlog.py voices` to see what your key "
            f"can use, then set CARTESIA_VOICE_ID in .env."
        )
    owned = [v for v in pool if v.get("is_owner")]
    chosen = (owned or pool)[0]
    if len(exact) > 1 or not exact:
        print(f"  note: using voice {chosen.get('name')!r} ({chosen['id']}); pin it with CARTESIA_VOICE_ID.")
    return chosen["id"]


def synth(
    st: Settings,
    text: str,
    voice_id: str,
    *,
    emotion: str | None = None,
    speed: float = 1.0,
    language: str = "en",
    sample_rate: int = 44100,
) -> bytes:
    """Return WAV (pcm_s16le) bytes for one line.

    Script cues such as [inhale] are stage directions for the video model. Only the nonverbal tags
    Cartesia documents (currently [laughter]) are passed through; the rest are removed here.
    """
    clean = re.sub(r"[<>]", "", pb.tts_text(text)).strip()
    config: dict = {"speed": speed, "volume": 1.0}
    if emotion:
        config["emotion"] = emotion
    payload = {
        "model_id": st.cartesia_model,
        "transcript": clean,
        "voice": voice_id,
        "language": language,
        "output_format": {"container": "wav", "encoding": "pcm_s16le", "sample_rate": sample_rate},
        "generation_config": config,
    }
    url = f"{st.cartesia_origin}/tts/bytes"
    try:
        reply = http.call("Cartesia", "POST", url, headers=_headers(st), json=payload)
    except http.ApiError as err:
        if err.status not in (400, 422):
            raise
        # Older API versions want the voice as an object instead of a bare id.
        payload["voice"] = {"mode": "id", "id": voice_id}
        reply = http.call("Cartesia", "POST", url, headers=_headers(st), json=payload)
    if not reply.content.startswith(b"RIFF"):
        raise http.ApiError("Cartesia", 200, "response was not a WAV file")
    return reply.content


def transcribe(st: Settings, audio: Path, language: str = "en") -> dict:
    """Batch speech-to-text with word timestamps: {"text": str, "words": [{"word","start","end"}]}."""
    headers = {"Authorization": f"Bearer {st.cartesia()}", "Cartesia-Version": st.cartesia_version}
    reply = http.call(
        "Cartesia", "POST", f"{st.cartesia_origin}/stt", headers=headers, timeout=300,
        files={"file": (audio.name, audio.read_bytes(), "audio/wav")},
        data={"model": st.cartesia_stt_model, "language": language, "timestamp_granularities[]": "word"},
    )
    body = reply.json()
    words = [
        {"word": str(w["word"]), "start": float(w["start"]), "end": float(w["end"])}
        for w in body.get("words") or []
        if isinstance(w, dict) and "start" in w and "end" in w
    ]
    return {"text": str(body.get("text", "")), "words": words}

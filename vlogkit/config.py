"""Settings and a tiny .env loader (no third-party dependencies)."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = Path(os.environ.get("VLOG_RUNS_DIR") or ROOT / "runs")

OPENROUTER_ORIGINS = {
    "https://openrouter.ai",
    "https://eu.openrouter.ai",
    "https://us.openrouter.ai",
}
CARTESIA_ORIGINS = {"https://api.cartesia.ai"}
_LOCALHOST = re.compile(r"^http://127\.0\.0\.1:\d{2,5}$")


class ConfigError(SystemExit):
    """A setup problem. Exits with a readable message instead of a traceback."""

    def __init__(self, message: str):
        super().__init__(f"\nSetup problem: {message}\n")


def load_env(path: Path | None = None) -> None:
    """Load KEY=VALUE lines from .env without overriding real environment variables.

    VLOG_ENV_FILE points at a different file (the tests use it so they never read your real .env).
    """
    path = path or Path(os.environ.get("VLOG_ENV_FILE") or ROOT / ".env")
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        os.environ.setdefault(key.strip(), value)


def _origin(env_name: str, default: str, allowed: set[str]) -> str:
    """API keys are only ever sent to a fixed allowlist (plus localhost in test mode)."""
    value = os.environ.get(env_name, default).rstrip("/")
    if value in allowed:
        return value
    if os.environ.get("VLOG_TEST_MODE") == "1" and _LOCALHOST.match(value):
        return value
    raise ConfigError(
        f"{env_name}={value!r} is not an allowed origin. "
        f"API keys are only ever sent to: {', '.join(sorted(allowed))}."
    )


def require(value: str, name: str, hint: str) -> str:
    if not value:
        raise ConfigError(f"{name} is not set. {hint}")
    return value


@dataclass(frozen=True)
class Settings:
    openrouter_key: str
    openrouter_origin: str
    cartesia_key: str
    cartesia_origin: str
    cartesia_version: str
    cartesia_model: str
    cartesia_voice_id: str
    cartesia_voice_name: str
    cartesia_stt_model: str
    claude_model: str
    muse_model: str
    poll_interval: float

    @staticmethod
    def from_env() -> "Settings":
        load_env()
        env = os.environ.get
        return Settings(
            openrouter_key=env("OPENROUTER_API_KEY", ""),
            openrouter_origin=_origin("OPENROUTER_API_ORIGIN", "https://openrouter.ai", OPENROUTER_ORIGINS),
            cartesia_key=env("CARTESIA_API_KEY", ""),
            cartesia_origin=_origin("CARTESIA_API_ORIGIN", "https://api.cartesia.ai", CARTESIA_ORIGINS),
            cartesia_version=env("CARTESIA_VERSION", "2026-08-14"),
            cartesia_model=env("CARTESIA_MODEL", "sonic-3.6"),
            cartesia_voice_id=env("CARTESIA_VOICE_ID", ""),
            cartesia_voice_name=env("CARTESIA_VOICE_NAME", "joe"),
            cartesia_stt_model=env("CARTESIA_STT_MODEL", "ink-whisper"),
            claude_model=env("CLAUDE_MODEL", "anthropic/claude-sonnet-5.5"),
            muse_model=env("MUSE_MODEL", "meta/muse-video-2"),
            poll_interval=float(env("VLOG_POLL_INTERVAL", "10")),
        )

    def openrouter(self) -> str:
        return require(
            self.openrouter_key,
            "OPENROUTER_API_KEY",
            "Create a key at https://openrouter.ai/keys and put it in .env (see .env.example).",
        )

    def cartesia(self) -> str:
        return require(
            self.cartesia_key,
            "CARTESIA_API_KEY",
            "Create a key at https://play.cartesia.ai/keys and put it in .env (see .env.example).",
        )

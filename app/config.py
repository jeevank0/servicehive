from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


def _load_dotenv_file() -> None:
    """Load key=value pairs from a local .env file if it exists."""
    env_path = Path(__file__).resolve().parents[1] / ".env"
    if not env_path.exists():
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")

        # Do not override values already provided by the runtime environment.
        os.environ.setdefault(key, value)


@dataclass(frozen=True)
class Settings:
    grok_api_key: str
    model_name: str


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return validated application settings from environment variables."""
    _load_dotenv_file()

    grok_api_key = os.getenv("GROK_API_KEY", "").strip()
    model_name = os.getenv("MODEL_NAME", "grok-2-latest").strip()

    if not grok_api_key:
        raise ValueError(
            "Missing GROK_API_KEY. Set it in environment variables or in a local .env file."
        )

    return Settings(grok_api_key=grok_api_key, model_name=model_name)

from __future__ import annotations

from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=64)
def load_prompt(file_path: str) -> str:
    """Load a prompt template from disk.

    Accepts absolute paths or paths relative to the repository root.
    """
    path = Path(file_path)
    if not path.is_absolute():
        repo_root = Path(__file__).resolve().parents[1]
        path = repo_root / path

    if not path.exists():
        raise FileNotFoundError(f"Prompt file not found: {path}")

    return path.read_text(encoding="utf-8").strip()

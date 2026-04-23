from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Protocol
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from app.config import get_settings


class TextGenerator(Protocol):
    """Contract for pluggable text generation providers."""

    def generate(self, prompt: str) -> str:
        ...


@dataclass(frozen=True)
class GrokClient:
    """Minimal Grok API client implementation."""

    api_key: str
    model_name: str
    endpoint: str = "https://api.x.ai/v1/chat/completions"

    def generate(self, prompt: str) -> str:
        payload = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2,
        }

        request = Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )

        try:
            with urlopen(request, timeout=30) as response:
                body = response.read().decode("utf-8")
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore")
            raise RuntimeError(
                f"Grok API HTTP error: {exc.code} {detail}") from exc
        except URLError as exc:
            raise RuntimeError(
                f"Grok API connection error: {exc.reason}") from exc

        parsed = json.loads(body)
        choices = parsed.get("choices", [])
        if not choices:
            raise RuntimeError("Grok API returned no choices.")

        message = choices[0].get("message", {})
        content = message.get("content", "").strip()
        if not content:
            raise RuntimeError("Grok API returned an empty response.")

        return content


class OpenAIClient:
    """Placeholder for future OpenAI implementation."""

    def generate(self, prompt: str) -> str:
        raise NotImplementedError("OpenAI backend is not implemented yet.")


class LLMProvider:
    """Abstraction layer that delegates generation to a selected backend client."""

    def __init__(self, backend: str = "grok") -> None:
        settings = get_settings()

        clients: dict[str, TextGenerator] = {
            "grok": GrokClient(api_key=settings.grok_api_key, model_name=settings.model_name),
            "openai": OpenAIClient(),
        }

        if backend not in clients:
            raise ValueError(
                f"Unsupported backend '{backend}'. Supported backends: {', '.join(clients.keys())}."
            )

        self._client = clients[backend]

    def generate(self, prompt: str) -> str:
        if not prompt or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        return self._client.generate(prompt.strip())

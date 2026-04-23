from __future__ import annotations

import json
import re
from typing import Literal

from app.llm.provider import LLMProvider
from app.prompt_utils import load_prompt


Intent = Literal["greeting", "product_query", "high_intent"]
ALLOWED_INTENTS: set[str] = {"greeting", "product_query", "high_intent"}
_ROUTER_PROMPT_TEMPLATE = load_prompt("prompts/router_prompt.txt")


class IntentClassifier:
    """Classify user input into greeting, product_query, or high_intent."""

    def __init__(self, llm_backend: str = "grok") -> None:
        self.llm = LLMProvider(backend=llm_backend)

    def classify(self, user_input: str) -> dict[str, str]:
        if not user_input or not user_input.strip():
            return {"intent": "greeting"}

        prompt = self._build_prompt(user_input.strip())

        try:
            raw = self.llm.generate(prompt)
            parsed = self._parse_json(raw)
            intent = parsed.get("intent", "").strip()
            if intent in ALLOWED_INTENTS:
                return {"intent": intent}
        except Exception:
            # Intentionally fall through to deterministic fallback.
            pass

        return {"intent": self._fallback_intent(user_input)}

    @staticmethod
    def _build_prompt(user_input: str) -> str:
        return _ROUTER_PROMPT_TEMPLATE.replace("{user_input}", user_input)

    @staticmethod
    def _parse_json(raw_text: str) -> dict[str, str]:
        text = raw_text.strip()

        # Handle models that wrap JSON in markdown fences.
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*", "", text)
            text = re.sub(r"\s*```$", "", text)

        return json.loads(text)

    @staticmethod
    def _fallback_intent(user_input: str) -> str:
        text = user_input.lower()

        high_intent_terms = [
            "buy",
            "purchase",
            "subscribe",
            "subscription",
            "book a demo",
            "schedule a demo",
            "talk to sales",
            "contact sales",
            "trial",
            "start now",
        ]
        greeting_terms = ["hi", "hello", "hey", "good morning", "good evening"]

        if any(term in text for term in high_intent_terms):
            return "high_intent"

        if any(term in text for term in greeting_terms) and len(text.split()) <= 5:
            return "greeting"

        return "product_query"


if __name__ == "__main__":
    classifier = IntentClassifier()
    print(classifier.classify("Can I book a demo this week?"))

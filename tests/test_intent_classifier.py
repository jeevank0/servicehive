from __future__ import annotations

from nlu.intent_classifier import IntentClassifier


class _FakeLLM:
    def __init__(self, output: str) -> None:
        self.output = output

    def generate(self, prompt: str) -> str:
        return self.output


def test_intent_classifier_returns_model_json_intent() -> None:
    classifier = IntentClassifier.__new__(IntentClassifier)
    classifier.llm = _FakeLLM('{"intent":"product_query"}')

    result = classifier.classify("What does Pro plan include?")

    assert result == {"intent": "product_query"}


def test_intent_classifier_fallback_when_json_parsing_fails() -> None:
    classifier = IntentClassifier.__new__(IntentClassifier)
    classifier.llm = _FakeLLM("not-json-response")

    result = classifier.classify("I want to book a demo")

    assert result == {"intent": "high_intent"}

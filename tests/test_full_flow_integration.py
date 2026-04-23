from __future__ import annotations

import importlib
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage


class _FakeIntentClassifier:
    def __init__(self, llm_backend: str = "grok") -> None:
        self.calls = 0

    def classify(self, user_input: str) -> dict[str, str]:
        self.calls += 1
        if self.calls == 1:
            return {"intent": "high_intent"}
        return {"intent": "greeting"}


class _FakeQAChain:
    def __init__(self, *args, **kwargs) -> None:
        pass

    def answer(self, query: str, top_k: int = 3) -> str:
        return "stubbed-answer"


def _invoke_turn(graph, state: dict[str, Any], text: str) -> dict[str, Any]:
    previous_messages = list(state.get("messages", []))
    turn_input = {
        **state,
        "messages": previous_messages + [HumanMessage(content=text)],
    }
    return graph.invoke(turn_input)


def _latest_ai_message(state: dict[str, Any]) -> str:
    for message in reversed(state.get("messages", [])):
        if isinstance(message, AIMessage):
            return str(message.content)
    return ""


def test_full_flow_high_intent_to_tool_submission(monkeypatch) -> None:
    """End-to-end integration: high intent -> lead collection -> tool call."""
    monkeypatch.setenv("GROK_API_KEY", "test-key")

    import nlu.intent_classifier as intent_module
    import rag.qa_chain as qa_chain_module

    monkeypatch.setattr(intent_module, "IntentClassifier",
                        _FakeIntentClassifier)
    monkeypatch.setattr(qa_chain_module, "QAChain", _FakeQAChain)

    import graph.nodes as nodes_module
    import graph.builder as builder_module

    nodes_module = importlib.reload(nodes_module)
    builder_module = importlib.reload(builder_module)

    captured_leads: list[dict[str, str]] = []

    def _fake_capture(name: str, email: str, platform: str) -> None:
        captured_leads.append(
            {"name": name, "email": email, "platform": platform})

    monkeypatch.setattr(nodes_module, "mock_lead_capture", _fake_capture)

    graph = builder_module.build_graph()
    state: dict[str, Any] = {
        "messages": [],
        "lead_collected": False,
        "lead_submitted": False,
        "pending_lead": False,
    }

    state = _invoke_turn(graph, state, "I want Pro plan")
    assert state["pending_lead"] is True
    assert state["lead_submitted"] is False
    assert state["lead_collected"] is False
    assert captured_leads == []

    state = _invoke_turn(graph, state, "My name is Jeevan")
    assert state["name"] == "Jeevan"
    assert state["pending_lead"] is True
    assert state["lead_submitted"] is False
    assert captured_leads == []

    state = _invoke_turn(graph, state, "Email is test@gmail.com")
    assert state["email"] == "test@gmail.com"
    assert state["pending_lead"] is True
    assert state["lead_submitted"] is False
    assert captured_leads == []

    state = _invoke_turn(graph, state, "YouTube")
    assert state["platform"] == "youtube"
    assert state["lead_collected"] is True
    assert state["lead_submitted"] is True
    assert state["pending_lead"] is False
    assert captured_leads == [
        {
            "name": "Jeevan",
            "email": "test@gmail.com",
            "platform": "youtube",
        }
    ]
    assert "captured" in _latest_ai_message(state).lower()

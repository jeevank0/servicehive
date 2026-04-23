from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage

from app.prompt_utils import load_prompt
from graph.state import AgentState
from nlu.intent_classifier import IntentClassifier
from rag.qa_chain import QAChain
from tools.lead_capture import EMAIL_PATTERN, mock_lead_capture


def _extract_required_fields(prompt_template: str) -> list[str]:
    required_fields: list[str] = []
    capture = False

    for raw_line in prompt_template.splitlines():
        line = raw_line.strip()

        if not capture and line.lower().startswith(
            "collect exactly these required fields from the user"
        ):
            capture = True
            continue

        if capture:
            if line.startswith("- "):
                field_name = line[2:].strip().lower()
                if field_name:
                    required_fields.append(field_name)
                continue

            if line:
                break

    if required_fields:
        return required_fields

    return ["name", "email", "platform"]


_KB_PATH = Path(__file__).resolve().parents[1] / "data" / "autostream_kb.json"
_LEAD_PROMPT_TEMPLATE = load_prompt("prompts/lead_prompt.txt")
_REQUIRED_LEAD_FIELDS = _extract_required_fields(_LEAD_PROMPT_TEMPLATE)

_SUPPORTED_PLATFORMS = ("youtube", "instagram", "tiktok")
_PLATFORM_PATTERN = re.compile(
    r"\b(youtube|instagram|tiktok)\b", re.IGNORECASE)
_EMAIL_SEARCH = re.compile(r"[^\s@]+@[^\s@]+\.[^\s@]+")


@lru_cache(maxsize=1)
def _get_intent_classifier() -> IntentClassifier:
    return IntentClassifier(llm_backend="grok")


@lru_cache(maxsize=1)
def _get_qa_chain() -> QAChain:
    return QAChain(kb_path=_KB_PATH, backend="faiss", llm_backend="grok")


def intent_node(state: AgentState) -> AgentState:
    """Detect user intent from the latest user message and update state."""
    pending_lead = bool(state.get("pending_lead", False))
    lead_submitted = bool(state.get("lead_submitted", False))

    # While lead capture is pending, keep routing to lead collection until submitted.
    if pending_lead and not lead_submitted:
        return {"pending_lead": True}

    query = _latest_user_message_text(state)
    if not query:
        return {"intent": "greeting", "pending_lead": False}

    result = _get_intent_classifier().classify(query)
    intent = result["intent"]

    updates: AgentState = {"intent": intent}
    if intent == "high_intent":
        updates["pending_lead"] = True
    else:
        updates["pending_lead"] = False

    return updates


def rag_node(state: AgentState) -> AgentState:
    """Generate a grounded answer using retrieved knowledge-base context."""
    query = _latest_user_message_text(state)
    if not query:
        return {
            "messages": [
                AIMessage(
                    content="Please share your question and I will answer from AutoStream docs.")
            ]
        }

    answer = _get_qa_chain().answer(query)
    if answer.strip() == "INSUFFICIENT_CONTEXT":
        answer = "I could not find that in the current AutoStream knowledge base."

    return {"messages": [AIMessage(content=answer)]}


def lead_node(state: AgentState) -> AgentState:
    """Collect lead fields from conversation and update state progressively."""
    query = _latest_user_message_text(state)

    name = state.get("name")
    email = state.get("email")
    platform = state.get("platform")
    lead_submitted = bool(state.get("lead_submitted", False))

    extracted = _extract_lead_fields(query)
    if extracted.get("name") and not name:
        name = extracted["name"]
    if extracted.get("email") and not email:
        email = extracted["email"]
    # Allow users to correct platform in later turns.
    if extracted.get("platform"):
        platform = extracted["platform"]

    updates: AgentState = {}
    if name:
        updates["name"] = name
    if email:
        updates["email"] = email
    if platform:
        updates["platform"] = platform

    missing = _missing_fields(name=name, email=email, platform=platform)
    updates["lead_collected"] = len(missing) == 0
    updates["lead_submitted"] = lead_submitted
    updates["pending_lead"] = not lead_submitted

    if missing:
        updates["messages"] = [
            AIMessage(
                content=(
                    "To continue, please share the missing details: "
                    + ", ".join(missing)
                    + "."
                )
            )
        ]

    return updates


def tool_node(state: AgentState) -> AgentState:
    """Call mock lead capture API only when all required fields are present."""
    name = (state.get("name") or "").strip()
    email = (state.get("email") or "").strip().lower()
    platform = (state.get("platform") or "").strip()
    lead_submitted = bool(state.get("lead_submitted", False))

    if lead_submitted:
        return {"pending_lead": False}

    missing = _missing_fields(name=name, email=email, platform=platform)
    if missing:
        return {
            "pending_lead": True,
            "messages": [
                AIMessage(content="Lead info is incomplete. Missing: " +
                          ", ".join(missing) + ".")
            ]
        }

    if not EMAIL_PATTERN.match(email):
        return {
            "pending_lead": True,
            "messages": [AIMessage(content="Please provide a valid email address.")]
        }

    mock_lead_capture(name=name, email=email, platform=platform)
    return {
        "lead_collected": True,
        "lead_submitted": True,
        "pending_lead": False,
        "messages": [AIMessage(content="Thanks. Your details are captured and sent to our team.")],
    }


def _latest_user_message_text(state: AgentState) -> str:
    messages = state.get("messages", [])
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            return str(message.content).strip()

        # Support generic message objects where role/type is user-like.
        msg_type = getattr(message, "type", "")
        if msg_type in {"human", "user"}:
            return str(getattr(message, "content", "")).strip()

    return ""


def _extract_lead_fields(text: str) -> dict[str, str]:
    out: dict[str, str] = {}

    email_match = _EMAIL_SEARCH.search(text)
    if email_match:
        candidate = email_match.group(0).strip().lower()
        if EMAIL_PATTERN.match(candidate):
            out["email"] = candidate

    platform_match = _PLATFORM_PATTERN.search(text)
    if platform_match:
        platform = platform_match.group(1).lower()
        if platform in _SUPPORTED_PLATFORMS:
            out["platform"] = platform

    name_patterns = [
        r"my name is\s+([A-Za-z][A-Za-z\s'-]{1,40})",
        r"i am\s+([A-Za-z][A-Za-z\s'-]{1,40})",
        r"this is\s+([A-Za-z][A-Za-z\s'-]{1,40})",
    ]
    for pattern in name_patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            out["name"] = match.group(1).strip().split(".")[0]
            break

    return out


def _missing_fields(name: str | None, email: str | None, platform: str | None) -> list[str]:
    field_values = {
        "name": name,
        "email": email,
        "platform": platform,
    }

    missing: list[str] = []
    for field in _REQUIRED_LEAD_FIELDS:
        value = field_values.get(field)
        if not value or not str(value).strip():
            missing.append(field)

    return missing

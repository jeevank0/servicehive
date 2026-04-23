from __future__ import annotations

from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


IntentType = Literal["greeting", "product_query", "high_intent"]


class AgentState(TypedDict, total=False):
    """Shared state for the AutoStream LangGraph workflow."""

    # Full chat history accumulated across turns.
    messages: Annotated[list[AnyMessage], add_messages]

    # Latest classified user intent.
    intent: IntentType

    # Lead capture fields.
    name: str
    email: str
    platform: str

    # True when required lead fields (name/email/platform) are present in state.
    lead_collected: bool

    # True only after the tool/API call has been executed successfully.
    lead_submitted: bool

    # Keeps lead capture flow active across turns until submission completes.
    pending_lead: bool

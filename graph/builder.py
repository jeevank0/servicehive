from __future__ import annotations

from functools import lru_cache
from typing import Literal

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from graph.nodes import intent_node, lead_node, rag_node, tool_node
from graph.state import AgentState


def _route_from_intent(state: AgentState) -> Literal["rag", "lead", "end"]:
    pending_lead = bool(state.get("pending_lead", False))
    lead_submitted = bool(state.get("lead_submitted", False))

    if pending_lead and not lead_submitted:
        return "lead"

    intent = state.get("intent", "greeting")

    if intent == "product_query":
        return "rag"
    if intent == "high_intent":
        return "lead"
    return "end"


def _route_from_lead(state: AgentState) -> Literal["tool", "end"]:
    name = (state.get("name") or "").strip()
    email = (state.get("email") or "").strip()
    platform = (state.get("platform") or "").strip()
    lead_submitted = bool(state.get("lead_submitted", False))

    if name and email and platform and not lead_submitted:
        return "tool"
    return "end"


def build_graph() -> CompiledStateGraph:
    """Build and compile AutoStream conversational workflow graph."""
    graph = StateGraph(AgentState)

    graph.add_node("intent", intent_node)
    graph.add_node("rag", rag_node)
    graph.add_node("lead", lead_node)
    graph.add_node("tool", tool_node)

    graph.add_edge(START, "intent")

    graph.add_conditional_edges(
        "intent",
        _route_from_intent,
        {
            "rag": "rag",
            "lead": "lead",
            "end": END,
        },
    )

    graph.add_edge("rag", END)

    graph.add_conditional_edges(
        "lead",
        _route_from_lead,
        {
            "tool": "tool",
            "end": END,
        },
    )

    graph.add_edge("tool", END)

    return graph.compile()


@lru_cache(maxsize=1)
def get_graph() -> CompiledStateGraph:
    """Return a cached compiled graph instance for runtime reuse."""
    return build_graph()

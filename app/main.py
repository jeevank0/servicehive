from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage

from graph.builder import get_graph
from graph.state import AgentState


def _latest_assistant_reply(messages: list, start_index: int) -> str | None:
    """Return the newest assistant reply generated in the current turn."""
    for message in reversed(messages[start_index:]):
        if isinstance(message, AIMessage):
            return str(message.content)
    return None


def run_cli() -> None:
    graph = get_graph()
    state: AgentState = {
        "messages": [],
        "lead_collected": False,
        "lead_submitted": False,
        "pending_lead": False,
    }

    print("AutoStream Agent CLI")
    print("Type 'exit' or 'quit' to stop.\n")

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            print("Session ended.")
            break

        if not user_input:
            print("Assistant: Please enter a message.")
            continue

        previous_messages = list(state.get("messages", []))
        turn_input: AgentState = {
            **state,
            "messages": previous_messages + [HumanMessage(content=user_input)],
        }

        state = graph.invoke(turn_input)
        all_messages = state.get("messages", [])
        reply = _latest_assistant_reply(
            all_messages, start_index=len(previous_messages))

        if reply:
            print(f"Assistant: {reply}")
        else:
            print(
                "Assistant: Hello! Ask me about AutoStream plans, policies, or demo setup.")


if __name__ == "__main__":
    run_cli()

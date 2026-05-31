"""Short-term memory utilities — compaction for long conversations."""

from __future__ import annotations

from voc_agent.orchestrator.state import AgentState, Turn


def maybe_compact(state: AgentState, threshold: int = 10) -> AgentState:
    """
    If turn_history exceeds threshold, summarise early turns.
    For M0: simple truncation. M3: LLM summarisation.
    """
    if len(state.turn_history) <= threshold:
        return state

    # Keep summary marker + last threshold turns
    early = state.turn_history[:-threshold]
    summary_text = (
        f"[对话历史摘要（{len(early)}轮）: "
        + "；".join(f"{t.role}:{t.content[:30]}" for t in early[:3])
        + "...]"
    )
    state.turn_history = [
        Turn(role="assistant", content=summary_text)
    ] + state.turn_history[-threshold:]
    return state

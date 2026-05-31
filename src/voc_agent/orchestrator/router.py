"""
Route user query → intent (simple | complex | out_of_scope | clarify).
Uses few-shot LLM call; prompt loaded from prompts/router.md.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from voc_agent.orchestrator.state import AgentState
from voc_agent.orchestrator.tracing import build_messages, get_llm_client, llm_call

_SYSTEM_PROMPT: str | None = None


def _get_system_prompt() -> str:
    global _SYSTEM_PROMPT
    if _SYSTEM_PROMPT is None:
        p = Path("prompts/router.md")
        _SYSTEM_PROMPT = p.read_text(encoding="utf-8") if p.exists() else _FALLBACK_PROMPT
    return _SYSTEM_PROMPT


_FALLBACK_PROMPT = """你是酒店VOC分析系统的意图路由器。
将用户查询分类为: simple | complex | out_of_scope | clarify
返回严格JSON: {"intent": "...", "reason": "..."}"""


async def route(state: AgentState, config: dict | None = None) -> AgentState:
    """Classify intent and write state.intent + state.intent_reason."""
    cfg = config or {}
    get_llm_client(cfg)   # idempotent: init client from config (api_base/key/thinking)
    model = cfg.get("llm", {}).get("router_model", "deepseek-v4-flash")

    messages = build_messages(
        system_prefix=_get_system_prompt(),
        dynamic_user=state.query,
        turn_history=state.turn_history,
    )

    raw = await llm_call(state, node="router", messages=messages, model=model,
                         response_format={"type": "json_object"}, temperature=0.1)

    parsed = _parse_intent(raw)
    state.intent = parsed.get("intent", "clarify")
    state.intent_reason = parsed.get("reason", "")
    return state


def _parse_intent(raw: str) -> dict:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r'\{.*\}', raw, re.DOTALL)
        if m:
            try:
                return json.loads(m.group())
            except Exception:
                pass
    return {"intent": "clarify", "reason": "解析失败"}

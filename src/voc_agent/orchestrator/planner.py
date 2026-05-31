"""
Plan a list of SubTasks from the routed intent + query.
For simple queries: retriever → analyst (serial, 1-2 tasks).
For complex queries (M3): research → parallel fan-out.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from voc_agent.orchestrator.state import AgentState, SubTask
from voc_agent.orchestrator.tracing import build_messages, get_llm_client, llm_call

_PROMPTS: dict[str, str] = {}


def _get_system_prompt(complex_: bool = False) -> str:
    key = "complex" if complex_ else "simple"
    if key not in _PROMPTS:
        fname = "prompts/planner_complex.md" if complex_ else "prompts/planner.md"
        p = Path(fname)
        _PROMPTS[key] = p.read_text(encoding="utf-8") if p.exists() else _FALLBACK_PROMPT
    return _PROMPTS[key]


_FALLBACK_PROMPT = """你是酒店VOC分析系统的任务规划器。
将查询拆解为JSON子任务列表，每个任务包含 id, worker, description, params, depends_on。"""


async def plan(state: AgentState, config: dict | None = None) -> AgentState:
    """Generate SubTask list and write state.plan."""
    cfg = config or {}
    get_llm_client(cfg)   # idempotent init from config
    model = cfg.get("llm", {}).get("planner_model", "deepseek-v4-flash")

    if state.intent in ("out_of_scope", "clarify"):
        state.plan = []
        return state

    is_complex = state.intent == "complex"

    # Dynamic content (last): query + data profile from research node
    context = f"用户查询: {state.query}\n意图: {state.intent}"
    if is_complex and state.data_profile:
        prof = state.data_profile
        context += f"\n\n数据画像:"
        context += f"\n- 可用维度: {prof.get('available_aspects', [])}"
        if anomalies := prof.get("recent_anomalies"):
            context += f"\n- 近期异常点: {anomalies}"
        if hotels := prof.get("sample_hotels"):
            names = [h.get("hotel_name") for h in hotels[:5]]
            context += f"\n- 酒店示例: {names}"

    messages = build_messages(
        system_prefix=_get_system_prompt(complex_=is_complex),
        dynamic_user=context,
        turn_history=None,
    )

    raw = await llm_call(state, node="planner", messages=messages, model=model,
                         temperature=0.1, max_tokens=1500)

    state.plan = _parse_plan(raw)
    return state


def _parse_plan(raw: str) -> list[SubTask]:
    # Strip markdown code fences if present
    cleaned = re.sub(r'```(?:json)?\s*', '', raw).strip().rstrip('`').strip()
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        m = re.search(r'\[.*\]', cleaned, re.DOTALL)
        if m:
            try:
                data = json.loads(m.group())
            except Exception:
                return []
        else:
            return []

    tasks = []
    for item in data:
        tasks.append(SubTask(
            id=item.get("id", f"t{len(tasks)+1}"),
            worker=item.get("worker", "retriever"),
            description=item.get("description", ""),
            params=item.get("params", {}),
            depends_on=item.get("depends_on", []),
        ))
    return tasks

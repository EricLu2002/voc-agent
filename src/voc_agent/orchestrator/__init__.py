"""
Orchestrator entry point — wires together route → plan → dispatch → aggregate.
Yields SSE events as it runs so the API layer can stream to clients.
"""

from __future__ import annotations

import time
from typing import AsyncGenerator

from voc_agent.orchestrator.aggregator import aggregate
from voc_agent.orchestrator.dispatcher import dispatch
from voc_agent.orchestrator.planner import plan
from voc_agent.orchestrator.router import route
from voc_agent.orchestrator.state import AgentState
from voc_agent.orchestrator.tracing import flush_trace


async def run_pipeline(
    state: AgentState,
    worker_registry: dict,
    config: dict | None = None,
) -> AsyncGenerator[dict, None]:
    """
    Main pipeline. Yields SSE event dicts at each stage.
    Caller is responsible for JSON-serialising and sending to client.
    """
    cfg = config or {}

    # ── Memory recall (before routing, on-demand) ─────────────────────────────
    from voc_agent.memory.long_term import recall, extract_and_persist
    state = await recall(state, cfg)

    # ── Route ────────────────────────────────────────────────────────────────
    state = await route(state, cfg)
    yield {"type": "routing", "intent": state.intent, "reason": state.intent_reason}

    if state.intent == "out_of_scope":
        from voc_agent.api.schemas import Report
        state.final_report = Report(
            summary="该查询超出本系统范围（酒店VOC分析），请重新提问。",
            conclusions=[],
            query=state.query,
            conversation_id=state.conversation_id,
        )
        yield _final_event(state)
        _persist(state, cfg)
        return

    if state.intent == "clarify":
        from voc_agent.api.schemas import Report
        state.final_report = Report(
            summary=f"问题不够明确：{state.intent_reason}。请补充酒店名称或分析目标。",
            conclusions=[],
            query=state.query,
            conversation_id=state.conversation_id,
        )
        yield _final_event(state)
        _persist(state, cfg)
        return

    # ── Research (complex queries only): data profiling before planning ──────
    if state.intent == "complex":
        from voc_agent.orchestrator.research import research
        state = await research(state, cfg)
        yield {
            "type": "research",
            "profile": {
                "aspects": state.data_profile.get("available_aspects", []),
                "anomalies": state.data_profile.get("recent_anomalies", []),
            } if state.data_profile else {},
        }

    # ── Plan ─────────────────────────────────────────────────────────────────
    state = await plan(state, cfg)
    if state.plan is not None:
        yield {
            "type": "plan",
            "tasks": [{"id": t.id, "worker": t.worker, "description": t.description}
                      for t in state.plan],
        }

    # ── Dispatch ─────────────────────────────────────────────────────────────
    events: list[dict] = []

    def emit(ev: dict) -> None:
        events.append(ev)

    state = await dispatch(state, worker_registry, cfg, emit=emit)
    for ev in events:
        yield ev

    # ── Aggregate (evidence verification + abstention) ───────────────────────
    state = aggregate(state, cfg)
    if state.abstained:
        yield {"type": "abstention", "reason": "证据不足，已标记弃答",
               "evidence_count": len(state.evidence)}

    # ── Build final report from analyst result ────────────────────────────────
    state = _build_final_report(state)

    yield _final_event(state)

    # ── Persist memory (conversation-end extraction) ──────────────────────────
    await extract_and_persist(state, cfg)
    _persist(state, cfg)


def _build_final_report(state: AgentState) -> AgentState:
    """Collect analyst output into the final Report object."""
    from voc_agent.api.schemas import (
        Conclusion, Evidence as EvidenceSchema, Report
    )

    all_conclusions: list[Conclusion] = []
    summary_parts: list[str] = []

    for result in state.worker_results.values():
        if result.worker != "analyst" or not result.success or not result.data:
            continue
        data = result.data
        if isinstance(data, dict):
            if s := data.get("summary"):
                summary_parts.append(s)
            for c in data.get("conclusions", []):
                ev_list = [
                    EvidenceSchema(
                        review_id=e.get("review_id", ""),
                        quote=e.get("quote", ""),
                        hotel_id=e.get("hotel_id"),
                        hotel_name=e.get("hotel_name"),
                        score=e.get("score"),
                        publish_date=e.get("publish_date"),
                        span=e.get("span"),
                    )
                    for e in c.get("evidence", [])
                ]
                all_conclusions.append(Conclusion(
                    text=c.get("text", ""),
                    evidence=ev_list,
                    confidence=float(c.get("confidence", 0.5)),
                    abstained=bool(c.get("abstained", False)),
                    abstain_reason=c.get("abstain_reason"),
                ))

    if not all_conclusions and not summary_parts:
        summary_parts = ["未能获取到足够的分析结果。"]

    summary = " | ".join(summary_parts) or "分析完成"
    if state.abstained:
        summary = (f"⚠️ 证据不足（仅 {len(state.evidence)} 条可溯源证据），"
                   f"以下结论置信度有限：{summary}")

    state.final_report = Report(
        summary=summary,
        conclusions=all_conclusions,
        query=state.query,
        conversation_id=state.conversation_id,
    )
    return state


def _final_event(state: AgentState) -> dict:
    from voc_agent.api.schemas import TraceEvent as TraceEventSchema
    trace_objs = [
        TraceEventSchema(
            ts=t.ts, node=t.node, type=t.type, model=t.model,
            input=t.input, output=t.output, latency_ms=t.latency_ms,
            tokens=t.tokens, metadata=t.metadata,
        )
        for t in state.trace
    ]
    return {
        "type": "final",
        "report": state.final_report.model_dump() if state.final_report else {},
        "trace": [t.model_dump() for t in trace_objs],
    }


def _persist(state: AgentState, cfg: dict) -> None:
    try:
        log_dir = cfg.get("tracing", {}).get("log_dir", "logs/traces")
        flush_trace(state, log_dir=log_dir)
    except Exception:
        pass

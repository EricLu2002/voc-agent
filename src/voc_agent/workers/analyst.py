"""
Analyst Worker — synthesises retrieved reviews into structured conclusions
with per-conclusion evidence binding and abstention check.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

from collections import defaultdict

from voc_agent.orchestrator.state import AgentState, SubTask, TraceEvent, WorkerResult
from voc_agent.orchestrator.tracing import build_messages, get_llm_client, thinking_extra_body
from voc_agent.mcp.client import get_mcp_client

_SYSTEM_PROMPT: str | None = None


def _get_system_prompt() -> str:
    global _SYSTEM_PROMPT
    if _SYSTEM_PROMPT is None:
        p = Path("prompts/analyst.md")
        _SYSTEM_PROMPT = p.read_text(encoding="utf-8") if p.exists() else _FALLBACK
    return _SYSTEM_PROMPT


_FALLBACK = """你是酒店VOC分析师。基于提供的评论生成结构化分析，逐结论绑定证据。
若证据不足（<3条）则 abstained:true。返回严格 JSON。"""


class AnalystWorker:
    name = "analyst"

    async def run(
        self,
        task: SubTask,
        ctx: dict,
        config: dict | None = None,
    ) -> WorkerResult:
        t0 = time.time()
        cfg = config or {}
        model = cfg.get("llm", {}).get("synthesis_model", "deepseek-chat")

        # Collect reviews + calculator stats from dependencies
        reviews: list[dict] = []
        calc_results: list = []
        for dep_data in ctx.get("prior_results", {}).values():
            if isinstance(dep_data, list):
                reviews.extend(dep_data)
            elif isinstance(dep_data, dict) and "result" in dep_data:
                calc_results.append(dep_data["result"])

        # Robustness: the analyst may depend only on the calculator (whose output
        # is a dict, not reviews) — e.g. comparison plans. Always pull the actual
        # retrieved reviews from the full run state so the evidence chain holds.
        state_obj = ctx.get("_state")
        if state_obj is not None:
            seen = {r.get("review_id") for r in reviews}
            for wr in state_obj.worker_results.values():
                if wr.worker == "retriever" and wr.success and isinstance(wr.data, list):
                    for r in wr.data:
                        rid = r.get("review_id")
                        if rid and rid not in seen:
                            reviews.append(r)
                            seen.add(rid)

        if not reviews:
            # Abstain — no data
            abstained_result = {
                "summary": "无法分析：未检索到相关评论。",
                "conclusions": [{
                    "text": "",
                    "evidence": [],
                    "confidence": 0.0,
                    "abstained": True,
                    "abstain_reason": "检索结果为空",
                }],
            }
            return WorkerResult(task_id=task.id, worker=self.name, success=True,
                                data=abstained_result, evidence=[],
                                latency_ms=(time.time()-t0)*1000)

        task_desc = task.params.get("task_description", "分析评论中的主要问题和洞察")
        focus = task.params.get("focus_aspect", "")

        # ── Inject structured ABSA signal (precomputed full-corpus labels) ──────
        review_ids = [r.get("review_id") for r in reviews if r.get("review_id")]
        absa_rows: list[dict] = []
        try:
            absa_rows = await get_mcp_client().get_review_aspects(review_ids)
        except Exception:
            pass  # degrade gracefully if absa_labels table absent
        absa_summary = _summarize_absa(absa_rows, focus)
        neg_map = _neg_aspect_map(absa_rows)

        review_text = _format_reviews(reviews[:30], neg_map)  # cap to control context
        calc_block = ""
        if calc_results:
            import json as _json
            calc_block = ("【Calculator 定量结果】\n"
                          + _json.dumps(calc_results, ensure_ascii=False)[:1200] + "\n\n")
        dynamic_content = (
            f"分析任务: {task_desc}\n"
            f"关注维度: {focus}\n\n"
            + (absa_summary + "\n\n" if absa_summary else "")
            + calc_block
            + f"评论数据（共{len(reviews)}条，显示前{min(len(reviews),30)}条，"
              f"方括号内为该评论的ABSA负面维度）:\n"
            + review_text
        )

        messages = build_messages(
            system_prefix=_get_system_prompt(),
            dynamic_user=dynamic_content,
        )

        client = get_llm_client(cfg)
        t_llm = time.time()
        resp = await client.chat.completions.create(
            model=model,
            messages=messages,
            response_format={"type": "json_object"},
            temperature=0.2,
            max_tokens=2048,
            extra_body=thinking_extra_body(),
        )
        latency_llm = (time.time() - t_llm) * 1000
        content = resp.choices[0].message.content or "{}"
        tokens = resp.usage.total_tokens if resp.usage else None

        # Parse result
        parsed = _parse_json(content)

        # Collect evidence from analyst output for aggregator
        all_ev = []
        for c in parsed.get("conclusions", []):
            all_ev.extend(c.get("evidence", []))

        return WorkerResult(
            task_id=task.id,
            worker=self.name,
            success=True,
            data=parsed,
            evidence=all_ev,
            latency_ms=(time.time()-t0)*1000,
        )


def _summarize_absa(absa_rows: list[dict], focus: str = "") -> str:
    """
    Aggregate per-review ABSA labels into a structured signal block for the
    analyst prompt: per-aspect pos/neg/neutral counts + negative ratio,
    sorted by negative count (most problematic first).
    """
    if not absa_rows:
        return ""
    agg: dict[str, dict] = defaultdict(lambda: {"pos": 0, "neg": 0, "neu": 0})
    for r in absa_rows:
        s = r.get("sentiment", 0)
        key = "pos" if s == 1 else "neg" if s == -1 else "neu"
        agg[r.get("aspect", "?")][key] += 1

    lines = ["【ABSA 结构化信号（细粒度情感模型对检索评论的统计）】"]
    for asp, c in sorted(agg.items(), key=lambda x: -x[1]["neg"]):
        total = c["pos"] + c["neg"] + c["neu"]
        neg_ratio = c["neg"] / total if total else 0.0
        marker = "  ← 关注维度" if asp == focus else ""
        lines.append(
            f"  {asp}: 提及{total}次 (正{c['pos']} 负{c['neg']} 中{c['neu']}), "
            f"负面率{neg_ratio:.0%}{marker}"
        )
    return "\n".join(lines)


def _neg_aspect_map(absa_rows: list[dict]) -> dict[str, list[str]]:
    """review_id → list of aspects that are negative for that review."""
    m: dict[str, list[str]] = defaultdict(list)
    for r in absa_rows:
        if r.get("sentiment") == -1:
            m[r.get("review_id", "")].append(r.get("aspect", ""))
    return m


def _format_reviews(reviews: list[dict], neg_map: dict | None = None) -> str:
    neg_map = neg_map or {}
    lines = []
    for r in reviews:
        rid = r.get("review_id", "?")
        score = r.get("score", "?")
        hotel = r.get("hotel_name", "")
        date = r.get("publish_date", "")
        comment = r.get("comment", "")[:200]
        neg = neg_map.get(rid, [])
        tag = f" [负面:{','.join(neg)}]" if neg else ""
        lines.append(f"[{rid}] {hotel} | 评分:{score} | {date}{tag}\n{comment}\n")
    return "\n".join(lines)


def _parse_json(raw: str) -> dict:
    cleaned = re.sub(r'```(?:json)?\s*', '', raw).strip().rstrip('`').strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        m = re.search(r'\{.*\}', cleaned, re.DOTALL)
        if m:
            try:
                return json.loads(m.group())
            except Exception:
                pass
    return {"summary": "分析结果解析失败", "conclusions": []}

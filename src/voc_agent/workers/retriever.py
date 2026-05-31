"""
Agentic Retriever (PDF 方向18 Agentic RAG).

Instead of a single keyword query, runs an adaptive loop:
  retrieve (cheap strategy) → assess sufficiency → if unsatisfied, escalate
  strategy and retrieve again → merge/dedup → MMR diversity rerank.

Strategies (escalating cost):
  1. keyword   — DuckDB FTS/LIKE with planner-provided filters
  2. broaden   — relax filters (drop sentiment, widen) to raise recall
  3. llm_filter— LLM generates structured filters from the query (方向10)
  4. vector    — semantic recall via FAISS (方向8); no-op until index built

Each round is traced (training-ready + shows agentic behaviour). Bounded to
MAX_ROUNDS to respect the latency/performance trade-off the PDF calls out.
"""

from __future__ import annotations

import json
import re
import time

from voc_agent.mcp.client import get_mcp_client
from voc_agent.orchestrator.state import SubTask, WorkerResult
from voc_agent.workers.rerank import mmr_rerank
from voc_agent.workers.retrieval_assess import assess_retrieval

MAX_ROUNDS = 3
TARGET_LIMIT = 20
# Once the pool has this many reviews, stop escalating: more retrieval (esp.
# vector) only DILUTES an already-rich pool. Measured finding — vector recall
# helps sparse entity-queries but hurts aggregate queries by pulling off-topic
# reviews. So escalation is a recall booster, gated on genuine sparsity.
ENOUGH_RECALL = 15


class RetrieverWorker:
    name = "retriever"

    async def run(
        self,
        task: SubTask,
        ctx: dict,
        config: dict | None = None,
    ) -> WorkerResult:
        t0 = time.time()
        cfg = config or {}
        client = get_mcp_client()
        state = ctx.get("_state")

        params = dict(task.params)
        if not params.get("hotel_id") and not params.get("hotel_name"):
            if h := ctx.get("user_profile", {}).get("preferred_hotel_id"):
                params["hotel_id"] = h
        params.setdefault("limit", 40)
        focus = params.get("aspect") or params.get("focus_aspect")
        query = ctx.get("query", task.description)

        pool: dict[str, dict] = {}        # review_id → review (dedup)
        rounds: list[dict] = []
        strategies = self._plan_strategies()

        for rnd in range(MAX_ROUNDS):
            strat = strategies[rnd] if rnd < len(strategies) else "vector"
            try:
                new = await self._run_strategy(strat, client, query, params, cfg)
            except Exception as e:
                new = []
                rounds.append({"round": rnd, "strategy": strat, "error": str(e)})
                continue

            for r in new:
                rid = r.get("review_id")
                if rid:
                    pool.setdefault(rid, r)

            # Assess with ABSA coverage of the current pool
            pooled = list(pool.values())
            absa_rows = []
            if pooled:
                try:
                    absa_rows = await client.get_review_aspects(
                        [r["review_id"] for r in pooled])
                except Exception:
                    pass
            verdict = assess_retrieval(query, pooled, absa_rows, focus)
            rounds.append({"round": rnd, "strategy": strat,
                           "new": len(new), "pool": len(pooled),
                           "sufficient": verdict.sufficient,
                           "reasons": verdict.reasons})

            # Stop if sufficient, OR if pool is already rich enough that further
            # escalation would only dilute (aspect-sparsity is a real signal, not
            # a recall failure — more retrieval can't manufacture the missing aspect).
            if verdict.sufficient or len(pooled) >= ENOUGH_RECALL:
                break

        # ── Merge + MMR diversity rerank ──────────────────────────────────────
        candidates = list(pool.values())
        ranked = mmr_rerank(query, candidates, k=TARGET_LIMIT, lambda_=0.7)

        if state is not None:
            state.add_trace(node="retriever", type="agentic_retrieval",
                            input=query,
                            output={"rounds": rounds, "final": len(ranked)},
                            latency_ms=(time.time() - t0) * 1000)

        if not ranked:
            return WorkerResult(task_id=task.id, worker=self.name, success=True,
                                data=[], evidence=[],
                                latency_ms=(time.time() - t0) * 1000)

        evidence = [{
            "review_id": r.get("review_id", ""),
            "quote": (r.get("comment", "")[:80].strip()
                      + ("..." if len(r.get("comment", "")) > 80 else "")),
            "hotel_id": r.get("hotel_id"), "hotel_name": r.get("hotel_name"),
            "score": r.get("score"), "publish_date": r.get("publish_date"),
        } for r in ranked]

        return WorkerResult(
            task_id=task.id, worker=self.name, success=True,
            data=ranked, evidence=evidence,
            latency_ms=(time.time() - t0) * 1000,
        )

    # ── Strategy planning ────────────────────────────────────────────────────

    def _plan_strategies(self) -> list[str]:
        """Escalation order. vector is included; it no-ops until the index exists."""
        return ["keyword", "broaden", "vector"]

    async def _run_strategy(self, strat: str, client, query: str,
                            params: dict, cfg: dict) -> list[dict]:
        if strat == "keyword":
            return await client.query_reviews(**params)

        if strat == "broaden":
            relaxed = {k: v for k, v in params.items()
                       if k not in ("sentiment", "score_min", "score_max", "date_from", "date_to")}
            relaxed["limit"] = params.get("limit", 40)
            return await client.query_reviews(**relaxed)

        if strat == "llm_filter":
            filt = await self._llm_generate_filter(query, cfg)
            if filt:
                filt["limit"] = params.get("limit", 40)
                return await client.query_reviews(**filt)
            return []

        if strat == "vector":
            return await client.search_reviews_semantic(
                query, hotel_id=params.get("hotel_id"),
                limit=params.get("limit", 40))

        return []

    async def _llm_generate_filter(self, query: str, cfg: dict) -> dict | None:
        """方向10: LLM 生成结构化过滤条件 for more precise hybrid retrieval."""
        from voc_agent.orchestrator.tracing import get_llm_client, thinking_extra_body
        model = cfg.get("llm", {}).get("worker_model", "deepseek-v4-flash")
        sys_prompt = (
            "你是检索过滤器生成器。根据用户查询输出 JSON 过滤条件，字段可选: "
            "hotel_name, keyword, aspect(卫生/服务/位置/设施/餐饮/性价比/噪音/停车), "
            "sentiment(positive/negative/neutral)。只输出 JSON。")
        try:
            client = get_llm_client(cfg)
            resp = await client.chat.completions.create(
                model=model,
                messages=[{"role": "system", "content": sys_prompt},
                          {"role": "user", "content": query}],
                response_format={"type": "json_object"},
                temperature=0.0, max_tokens=200,
                extra_body=thinking_extra_body(),
            )
            raw = resp.choices[0].message.content or "{}"
            m = re.search(r'\{.*\}', raw, re.DOTALL)
            return json.loads(m.group()) if m else None
        except Exception:
            return None

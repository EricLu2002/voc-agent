"""
L2 Tool-selection evaluation — does the planner dispatch the right workers?

Runs route + plan over the golden set and compares the set of workers in the
plan against the expected workers. Reports worker precision/recall/F1 and the
plan legality rate (valid worker names + valid DAG dependencies).
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from voc_agent.eval.metrics import set_prf
from voc_agent.orchestrator.planner import plan
from voc_agent.orchestrator.research import research
from voc_agent.orchestrator.router import route
from voc_agent.orchestrator.state import AgentState

GOLDEN_PATH = Path("data/golden_sets/tool_selection.jsonl")
VALID_WORKERS = {"retriever", "absa", "calculator", "analyst"}


def load_golden(path: Path = GOLDEN_PATH) -> list[dict]:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _is_plan_legal(plan_tasks: list) -> bool:
    """Plan is legal if all workers are valid and depends_on refer to existing ids."""
    if not plan_tasks:
        return False
    ids = {t.id for t in plan_tasks}
    for t in plan_tasks:
        if t.worker not in VALID_WORKERS:
            return False
        for dep in t.depends_on:
            if dep not in ids:
                return False
    return True


async def eval_tool_selection(config: dict | None = None,
                              golden: list[dict] | None = None,
                              concurrency: int = 5,
                              use_gold_intent: bool = True) -> dict:
    """
    Run plan over golden set. By default uses the gold-labelled intent (so this
    layer measures planning in isolation from routing errors); set
    use_gold_intent=False to measure the full route→plan pipeline.
    """
    golden = golden if golden is not None else load_golden()
    sem = asyncio.Semaphore(concurrency)

    async def plan_one(rec: dict) -> dict:
        async with sem:
            state = AgentState(query=rec["query"], conversation_id="eval-tools")
            if use_gold_intent:
                state.intent = rec["intent"]
            else:
                state = await route(state, config)
            if state.intent == "complex":
                state = await research(state, config)
            state = await plan(state, config)
            predicted = {t.worker for t in (state.plan or [])}
            return {
                "query": rec["query"],
                "expected": set(rec["expected_workers"]),
                "predicted": predicted,
                "legal": _is_plan_legal(state.plan or []),
            }

    results = await asyncio.gather(*[plan_one(r) for r in golden])

    # Aggregate set PRF (micro-average over all queries)
    total_tp = total_fp = total_fn = 0
    legal_count = 0
    per_query = []
    for r in results:
        prf = set_prf(r["expected"], r["predicted"])
        tp = len(r["expected"] & r["predicted"])
        total_tp += tp
        total_fp += len(r["predicted"] - r["expected"])
        total_fn += len(r["expected"] - r["predicted"])
        legal_count += int(r["legal"])
        per_query.append({
            "query": r["query"],
            "expected": sorted(r["expected"]),
            "predicted": sorted(r["predicted"]),
            "f1": round(prf["f1"], 3),
            "legal": r["legal"],
        })

    micro_p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) else 0.0
    micro_r = total_tp / (total_tp + total_fn) if (total_tp + total_fn) else 0.0
    micro_f1 = 2 * micro_p * micro_r / (micro_p + micro_r) if (micro_p + micro_r) else 0.0

    return {
        "layer": "L2_tool_selection",
        "n": len(golden),
        "worker_precision": round(micro_p, 4),
        "worker_recall": round(micro_r, 4),
        "worker_f1": round(micro_f1, 4),
        "plan_legal_rate": round(legal_count / len(golden), 4),
        "per_query": per_query,
    }


def print_report(result: dict) -> None:
    print(f"\n{'='*55}")
    print(f"L2 工具选择评估  (n={result['n']})")
    print(f"{'='*55}")
    print(f"Worker P/R/F1: {result['worker_precision']:.3f} / "
          f"{result['worker_recall']:.3f} / {result['worker_f1']:.3f}")
    print(f"Plan 合法率:   {result['plan_legal_rate']:.1%}")
    print(f"\n逐条 (F1<1.0 的):")
    for q in result["per_query"]:
        if q["f1"] < 1.0 or not q["legal"]:
            flag = "" if q["legal"] else " [非法]"
            print(f"  F1={q['f1']:.2f}{flag} {q['query'][:30]}")
            print(f"      期望={q['expected']} 预测={q['predicted']}")


async def main():
    import os, yaml
    cfg_path = os.environ.get("VOC_CONFIG", "config/default.yaml")
    config = yaml.safe_load(open(cfg_path, encoding="utf-8"))
    result = await eval_tool_selection(config)
    print_report(result)
    Path("data/eval_results").mkdir(parents=True, exist_ok=True)
    with open("data/eval_results/tool_selection.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    asyncio.run(main())

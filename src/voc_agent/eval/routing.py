"""
L1 Routing evaluation — intent classification accuracy.

Runs the router over the golden set and reports accuracy, per-class F1,
and the confusion matrix.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from voc_agent.eval.metrics import accuracy, confusion_matrix, macro_f1, per_class_prf
from voc_agent.orchestrator.router import route
from voc_agent.orchestrator.state import AgentState

GOLDEN_PATH = Path("data/golden_sets/routing.jsonl")
INTENTS = ["simple", "complex", "out_of_scope", "clarify"]


def load_golden(path: Path = GOLDEN_PATH) -> list[dict]:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


async def eval_routing(config: dict | None = None,
                       golden: list[dict] | None = None,
                       concurrency: int = 10) -> dict:
    """
    Run router over golden set. Returns metrics dict.
    """
    golden = golden if golden is not None else load_golden()
    sem = asyncio.Semaphore(concurrency)

    async def classify(rec: dict) -> tuple[str, str]:
        async with sem:
            state = AgentState(query=rec["query"], conversation_id="eval-routing")
            state = await route(state, config)
            return rec["intent"], state.intent or "clarify"

    pairs = await asyncio.gather(*[classify(r) for r in golden])
    y_true = [p[0] for p in pairs]
    y_pred = [p[1] for p in pairs]

    # Collect misclassifications for inspection
    errors = [
        {"query": r["query"], "true": t, "pred": p}
        for r, t, p in zip(golden, y_true, y_pred) if t != p
    ]

    return {
        "layer": "L1_routing",
        "n": len(golden),
        "accuracy": round(accuracy(y_true, y_pred), 4),
        "macro_f1": macro_f1(y_true, y_pred, INTENTS),
        "per_class": per_class_prf(y_true, y_pred, INTENTS),
        "confusion_matrix": confusion_matrix(y_true, y_pred, INTENTS),
        "errors": errors,
    }


def print_report(result: dict) -> None:
    print(f"\n{'='*55}")
    print(f"L1 路由评估  (n={result['n']})")
    print(f"{'='*55}")
    print(f"准确率: {result['accuracy']:.1%}   Macro-F1: {result['macro_f1']:.4f}")
    print(f"\n各类别 F1:")
    for cls, m in result["per_class"].items():
        print(f"  {cls:<14}: P={m['precision']:.3f} R={m['recall']:.3f} "
              f"F1={m['f1']:.3f} (n={m['support']})")
    print(f"\n混淆矩阵 (行=真实, 列=预测):")
    labels = list(result["confusion_matrix"].keys())
    print(f"  {'':<14}" + "".join(f"{l[:8]:>10}" for l in labels))
    for t, row in result["confusion_matrix"].items():
        print(f"  {t:<14}" + "".join(f"{row[p]:>10}" for p in labels))
    if result["errors"]:
        print(f"\n误分类 ({len(result['errors'])}):")
        for e in result["errors"][:10]:
            print(f"  [{e['true']}→{e['pred']}] {e['query']}")


async def main():
    import os, yaml
    cfg_path = os.environ.get("VOC_CONFIG", "config/default.yaml")
    config = yaml.safe_load(open(cfg_path, encoding="utf-8"))
    result = await eval_routing(config)
    print_report(result)
    Path("data/eval_results").mkdir(parents=True, exist_ok=True)
    with open("data/eval_results/routing.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    asyncio.run(main())

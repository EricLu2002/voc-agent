"""
Eval runner — runs all three layers and computes a composite score.

The composite score is the L3 Agentic RL reward function (PLAN.md §4, §5):
weighted combination of routing accuracy, tool-selection F1, faithfulness,
judge scores, and (penalised) false-confidence rate.

Usage:
    python -m voc_agent.eval.runner              # all layers
    python -m voc_agent.eval.runner --no-judge   # skip LLM judge (cheaper)
    python -m voc_agent.eval.runner --layer routing
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

# Composite reward weights (also the RL reward weighting)
WEIGHTS = {
    "routing_acc":       0.20,
    "tool_f1":           0.20,
    "faithfulness":      0.25,
    "judge_norm":        0.20,   # avg judge score / 5
    "abstention_correct":0.15,
}
# False-confidence is a hard penalty (dangerous failure mode)
FALSE_CONFIDENCE_PENALTY = 0.5


def composite_reward(routing: dict | None, tools: dict | None,
                     e2e: dict | None, abst: dict | None) -> dict:
    """Combine layer metrics into a single [0,1] reward."""
    parts = {}
    parts["routing_acc"] = routing["accuracy"] if routing else 0.0
    parts["tool_f1"]     = tools["worker_f1"] if tools else 0.0
    parts["faithfulness"] = e2e["avg_faithfulness"] if e2e else 0.0
    if e2e and "judge" in e2e:
        j = e2e["judge"]
        parts["judge_norm"] = (j["factuality"] + j["coverage"]
                               + j["actionability"]) / 15.0
    else:
        parts["judge_norm"] = 0.0
    parts["abstention_correct"] = abst["correct_rate"] if abst else 0.0

    base = sum(WEIGHTS[k] * parts.get(k, 0.0) for k in WEIGHTS)

    # Penalise dangerous false-confidence
    penalty = 0.0
    if abst:
        penalty = FALSE_CONFIDENCE_PENALTY * abst["false_confidence_rate"]

    reward = max(0.0, base - penalty)
    return {
        "composite_reward": round(reward, 4),
        "base": round(base, 4),
        "penalty": round(penalty, 4),
        "components": {k: round(v, 4) for k, v in parts.items()},
    }


async def run_all(config: dict, use_judge: bool = True,
                  layers: list[str] | None = None) -> dict:
    from voc_agent.eval.routing import eval_routing
    from voc_agent.eval.tool_selection import eval_tool_selection
    from voc_agent.eval.e2e import eval_e2e, eval_abstention

    layers = layers or ["routing", "tools", "e2e", "abstention"]
    results: dict = {}

    if "routing" in layers:
        print("运行 L1 路由评估...")
        results["routing"] = await eval_routing(config)
    if "tools" in layers:
        print("运行 L2 工具选择评估...")
        results["tools"] = await eval_tool_selection(config)
    if "e2e" in layers:
        print("运行 L3 端到端评估...")
        results["e2e"] = await eval_e2e(config, use_judge=use_judge)
    if "abstention" in layers:
        print("运行 L3 弃答评估...")
        results["abstention"] = await eval_abstention(config)

    results["composite"] = composite_reward(
        results.get("routing"), results.get("tools"),
        results.get("e2e"), results.get("abstention"),
    )
    return results


def print_summary(results: dict) -> None:
    print(f"\n{'#'*55}")
    print(f"# VOC Agent 评估汇总")
    print(f"{'#'*55}")
    if r := results.get("routing"):
        print(f"L1 路由:       准确率 {r['accuracy']:.1%}  Macro-F1 {r['macro_f1']:.3f}")
    if t := results.get("tools"):
        print(f"L2 工具选择:   Worker-F1 {t['worker_f1']:.3f}  合法率 {t['plan_legal_rate']:.1%}")
    if e := results.get("e2e"):
        line = f"L3 端到端:     忠实度 {e['avg_faithfulness']:.3f}  覆盖 {e['avg_coverage']:.3f}"
        if "judge" in e:
            j = e["judge"]
            line += f"  Judge {(j['factuality']+j['coverage']+j['actionability'])/3:.2f}/5"
        print(line)
    if a := results.get("abstention"):
        print(f"L3 弃答:       正确率 {a['correct_rate']:.1%}  "
              f"假自信 {a['false_confidence_rate']:.1%}")
    if c := results.get("composite"):
        print(f"\n{'─'*55}")
        print(f"复合奖励分 (= L3 RL reward): {c['composite_reward']:.4f}")
        print(f"  base={c['base']:.4f}  penalty={c['penalty']:.4f}")
        print(f"  分项: {c['components']}")


async def main():
    import os, yaml
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-judge", action="store_true")
    parser.add_argument("--layer", choices=["routing", "tools", "e2e", "abstention"],
                        default=None)
    args = parser.parse_args()

    cfg_path = os.environ.get("VOC_CONFIG", "config/default.yaml")
    config = yaml.safe_load(open(cfg_path, encoding="utf-8"))

    layers = [args.layer] if args.layer else None
    results = await run_all(config, use_judge=not args.no_judge, layers=layers)
    print_summary(results)

    Path("data/eval_results").mkdir(parents=True, exist_ok=True)
    with open("data/eval_results/composite.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存: data/eval_results/composite.json")


if __name__ == "__main__":
    asyncio.run(main())

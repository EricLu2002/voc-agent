"""
A/B/C evaluation — base / SFT-distilled / API-teacher router (PLAN.md §5 三档).

Answers "is router SFT necessary?" empirically and measures the M5 selling
point ("蒸馏小模型替代 API 降本提速"):
  - base:    untuned small model, few-shot via the router prompt (zero-SFT)
  - sft:     base + LoRA adapter (the distilled router)
  - teacher: API router (deepseek-v4-flash/pro)

Reports accuracy / Macro-F1 / latency / cost for each tier.
Runs on the server (needs base model + optional adapter + GPU).

Usage:
    python scripts/eval_router_ab.py                  # all three tiers
    python scripts/eval_router_ab.py --tiers base teacher   # skip SFT
    python scripts/eval_router_ab.py --no-teacher     # local only (offline)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import yaml
from dotenv import load_dotenv
load_dotenv(".env")

from voc_agent.eval.metrics import accuracy, macro_f1, per_class_prf
from voc_agent.eval.routing import INTENTS, load_golden

# Approx DashScope deepseek-v4-flash pricing (¥/M tokens), input uncached
TEACHER_COST_PER_M_IN  = 1.0
TEACHER_COST_PER_M_OUT = 2.0


def eval_local(golden: list[dict], adapter_dir: str | None, label: str) -> dict:
    """
    Run a local model over the golden set.
    adapter_dir=None → base model (zero-SFT); else base+LoRA (distilled).
    """
    from voc_agent.training.router_infer import LocalRouterEngine
    from voc_agent.orchestrator.router import _get_system_prompt

    engine = LocalRouterEngine(adapter_dir=adapter_dir)
    engine._load()
    system = _get_system_prompt()

    y_true, y_pred, latencies, format_ok = [], [], [], 0
    for rec in golden:
        t0 = time.time()
        out = engine.classify(rec["query"], system)
        latencies.append((time.time() - t0) * 1000)
        y_true.append(rec["intent"])
        y_pred.append(out["intent"])
        if out.get("reason") not in ("parse-failed", "keyword-fallback"):
            format_ok += 1

    return {
        "backend": label,
        "accuracy": round(accuracy(y_true, y_pred), 4),
        "macro_f1": macro_f1(y_true, y_pred, INTENTS),
        "per_class": per_class_prf(y_true, y_pred, INTENTS),
        "avg_latency_ms": round(sum(latencies) / len(latencies), 1),
        "json_format_rate": round(format_ok / len(golden), 4),
        "cost_per_query": 0.0,
    }


async def eval_teacher(golden: list[dict], config: dict) -> dict:
    """Run the API teacher router over the golden set (measures latency + cost)."""
    from voc_agent.orchestrator.router import route
    from voc_agent.orchestrator.state import AgentState

    y_true, y_pred, latencies, tokens_in, tokens_out = [], [], [], [], []
    for rec in golden:
        state = AgentState(query=rec["query"], conversation_id="ab-teacher")
        t0 = time.time()
        state = await route(state, config)
        latencies.append((time.time() - t0) * 1000)
        y_true.append(rec["intent"])
        y_pred.append(state.intent or "clarify")
        # Pull token usage from the trace
        for ev in state.trace:
            if ev.type == "llm_call" and ev.tokens:
                tokens_in.append(ev.tokens)  # total tokens (approx)

    avg_tok = sum(tokens_in) / len(tokens_in) if tokens_in else 0
    # Rough cost: treat total tokens as input-side for a conservative estimate
    cost = avg_tok / 1e6 * TEACHER_COST_PER_M_IN

    return {
        "backend": "api_teacher",
        "accuracy": round(accuracy(y_true, y_pred), 4),
        "macro_f1": macro_f1(y_true, y_pred, INTENTS),
        "per_class": per_class_prf(y_true, y_pred, INTENTS),
        "avg_latency_ms": round(sum(latencies) / len(latencies), 1),
        "avg_tokens": round(avg_tok, 1),
        "cost_per_query": round(cost, 6),
    }


TIER_LABELS = {"base": "base裸跑", "sft": "SFT蒸馏", "teacher": "API教师"}


def print_report(results: dict) -> None:
    print(f"\n{'='*72}")
    print(f"路由三档对比 — base / SFT / 教师  (回答: SFT 是否必要)")
    print(f"{'='*72}")
    tiers = [t for t in ("base", "sft", "teacher") if t in results]

    def row(label, key, fmt="{:.4f}"):
        line = f"{label:<16}"
        for t in tiers:
            v = results[t].get(key)
            line += (fmt.format(v) if v is not None else "—").rjust(16)
        print(line)

    print(f"{'指标':<16}" + "".join(TIER_LABELS[t].rjust(16) for t in tiers))
    print("-" * 72)
    row("准确率", "accuracy")
    row("Macro-F1", "macro_f1")
    row("JSON格式率", "json_format_rate")
    row("延迟(ms)", "avg_latency_ms", "{:.1f}")
    row("成本/query(¥)", "cost_per_query", "{:.6f}")

    # SFT-necessity verdict
    print("-" * 72)
    if "base" in results and "sft" in results:
        gain = results["sft"]["accuracy"] - results["base"]["accuracy"]
        fmt_gain = results["sft"]["json_format_rate"] - results["base"]["json_format_rate"]
        print(f"SFT 增益: 准确率 {gain:+.4f}, JSON格式率 {fmt_gain:+.4f}")
        if gain < 0.03 and results["base"]["accuracy"] > 0.9:
            print("  → base 已足够，SFT 准确率增益边际（价值在延迟/成本/格式确定性）")
        else:
            print("  → SFT 带来实质提升，蒸馏值得")
    if "teacher" in results and "sft" in results:
        sp = results["teacher"]["avg_latency_ms"] / max(results["sft"]["avg_latency_ms"], 0.1)
        print(f"SFT vs 教师: 提速 {sp:.1f}×, 成本 ¥{results['teacher']['cost_per_query']:.6f} → ¥0/query")


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", default="checkpoints/router_lora/best")
    parser.add_argument("--tiers", nargs="+", default=["base", "sft", "teacher"],
                        choices=["base", "sft", "teacher"])
    parser.add_argument("--no-teacher", action="store_true")
    args = parser.parse_args()

    golden = load_golden()
    config = yaml.safe_load(open("config/default.yaml", encoding="utf-8"))
    tiers = [t for t in args.tiers if not (t == "teacher" and args.no_teacher)]

    results: dict = {}
    if "base" in tiers:
        print(f"评估 base 裸跑 (n={len(golden)})...")
        results["base"] = eval_local(golden, None, "base")
    if "sft" in tiers:
        print(f"评估 SFT 蒸馏...")
        results["sft"] = eval_local(golden, args.adapter, "sft")
    if "teacher" in tiers:
        print(f"评估 API 教师...")
        results["teacher"] = await eval_teacher(golden, config)

    print_report(results)

    Path("data/eval_results").mkdir(parents=True, exist_ok=True)
    with open("data/eval_results/router_ab.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存: data/eval_results/router_ab.json")


if __name__ == "__main__":
    asyncio.run(main())

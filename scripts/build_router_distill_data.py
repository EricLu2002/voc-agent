"""
Build router distillation SFT data (runs LOCALLY — needs DASHSCOPE_API_KEY).

Pipeline:
  1. Generate template-labelled queries (intent known by construction)
  2. Teacher-label each with the API router (deepseek-v4-flash)
  3. Double-filter: keep where template_intent == teacher_intent
  4. Write chat-SFT jsonl: router_distill_train.jsonl / router_distill_val.jsonl

Output is then scp'd to the server for LoRA training.

Usage:
    python scripts/build_router_distill_data.py --n-per-intent 150
    python scripts/build_router_distill_data.py --test    # 5 per intent, quick
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import duckdb
import yaml
from dotenv import load_dotenv
load_dotenv(".env")

from voc_agent.orchestrator.router import route
from voc_agent.orchestrator.state import AgentState
from voc_agent.training.data_pipeline import (
    double_filter, generate_queries, to_sft_example,
)

OUT_DIR = Path("data")
VAL_RATIO = 0.1


def _load_hotel_names(n: int = 200) -> list[str]:
    conn = duckdb.connect("data/voc.duckdb", read_only=True)
    rows = conn.execute(
        "SELECT hotel_name FROM hotel_stats ORDER BY review_count DESC LIMIT ?", [n]
    ).fetchall()
    conn.close()
    return [r[0] for r in rows]


async def _teacher_label(records: list[dict], config: dict,
                         concurrency: int = 10) -> list[dict]:
    """Label each query with the API router → adds 'teacher_intent', 'teacher_reason'."""
    sem = asyncio.Semaphore(concurrency)

    async def label(rec: dict) -> dict:
        async with sem:
            state = AgentState(query=rec["query"], conversation_id="distill-gen")
            state = await route(state, config)
            return {**rec, "teacher_intent": state.intent,
                    "teacher_reason": state.intent_reason}

    return await asyncio.gather(*[label(r) for r in records])


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-per-intent", type=int, default=150)
    parser.add_argument("--test", action="store_true", help="5 per intent quick run")
    parser.add_argument("--concurrency", type=int, default=10)
    parser.add_argument("--teacher-model", default=None,
                        help="覆盖教师模型（如 deepseek-v4-pro，标注质量更高）")
    args = parser.parse_args()

    n = 5 if args.test else args.n_per_intent
    config = yaml.safe_load(open("config/default.yaml", encoding="utf-8"))
    if args.teacher_model:
        config["llm"]["router_model"] = args.teacher_model
        print(f"教师模型: {args.teacher_model}")

    print(f"加载酒店名...")
    hotels = _load_hotel_names(200)
    print(f"  {len(hotels)} 个酒店名")

    print(f"生成模板查询 ({n}/类 × 4类 = {n*4} 条)...")
    queries = generate_queries(hotels, n_per_intent=n)

    print(f"教师标注 (API router)...")
    labelled = await _teacher_label(queries, config, args.concurrency)

    kept, stats = double_filter(labelled)
    print(f"双层过滤: {stats['kept']}/{stats['total']} 保留 "
          f"(模板↔教师一致率 {stats['agreement_rate']:.1%})")

    # Per-intent agreement breakdown
    from collections import Counter
    disagree = Counter()
    for r in labelled:
        if r["template_intent"] != r["teacher_intent"]:
            disagree[f"{r['template_intent']}→{r['teacher_intent']}"] += 1
    if disagree:
        print(f"  分歧分布: {dict(disagree.most_common(8))}")

    # Format as SFT + split
    examples = [to_sft_example(r["query"], r["teacher_intent"], r["teacher_reason"])
                for r in kept]
    import random
    random.Random(42).shuffle(examples)
    n_val = max(1, int(len(examples) * VAL_RATIO))
    val, train = examples[:n_val], examples[n_val:]

    OUT_DIR.mkdir(exist_ok=True)
    for name, split in [("train", train), ("val", val)]:
        path = OUT_DIR / f"router_distill_{name}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for ex in split:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")
        print(f"  写入 {path}: {len(split)} 条")

    print(f"\n✓ 蒸馏数据就绪。传到服务器训练:")
    print(f"  scp -P 52092 data/router_distill_*.jsonl root@<ip>:/root/voc-agent/data/")
    print(f"  python scripts/train_router_lora.py")


if __name__ == "__main__":
    asyncio.run(main())

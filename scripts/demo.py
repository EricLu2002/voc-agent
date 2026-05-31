"""
VOC Agent — 端到端 CLI Demo

跑通整条后端流水线并实时渲染:
  路由 → (研究) → 规划 → Agentic 检索(多轮+自评) → 分析 → 报告(逐结论挂证据)

用法:
    # 单条 query
    EMBED_MODEL=models/bge-small-zh-v1.5 python scripts/demo.py "广州花园酒店的服务有哪些问题"

    # 交互模式(连续提问)
    EMBED_MODEL=models/bge-small-zh-v1.5 python scripts/demo.py

    # 预置示例巡演(展示 simple/complex/越界/弃答 四种路径)
    EMBED_MODEL=models/bge-small-zh-v1.5 python scripts/demo.py --tour

需要 .env 里的 DASHSCOPE_API_KEY；向量检索需 data/vector_index/ + EMBED_MODEL。
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import yaml
from dotenv import load_dotenv
load_dotenv(".env")

from voc_agent.orchestrator import run_pipeline
from voc_agent.orchestrator.state import AgentState
from voc_agent.workers import build_worker_registry

# ANSI colors
C = {"dim": "\033[2m", "b": "\033[1m", "g": "\033[32m", "y": "\033[33m",
     "c": "\033[36m", "r": "\033[31m", "x": "\033[0m"}


def _c(s, col): return f"{C[col]}{s}{C['x']}"


TOUR = [
    "广州花园酒店的服务有哪些问题",          # simple
    "对比上海和广州酒店在服务方面的差异",      # complex (分解 + 对比)
    "哪些酒店噪音问题最严重",                # complex (聚合)
    "火星基地大酒店的卫生怎么样",            # 弃答 (酒店不存在)
    "今天天气怎么样",                       # 越界
]


VERBOSE = False


def _print_verbose_trace(trace: list) -> None:
    """Surface intermediate detail: Agentic retrieval rounds + per-node trace."""
    # Agentic retrieval rounds (the retrieve→assess→adapt loop)
    for tr in trace:
        if tr.get("type") == "agentic_retrieval":
            print(_c("\n  🔁 Agentic 检索过程:", "y"))
            for rnd in tr.get("output", {}).get("rounds", []):
                status = "✓充分" if rnd.get("sufficient") else "继续"
                reasons = "; ".join(rnd.get("reasons", []))
                print(_c(f"     轮{rnd['round']} [{rnd['strategy']}] "
                         f"新增{rnd.get('new',0)} 池{rnd.get('pool',0)} → {status}"
                         f"  ({reasons})", "dim"))
    # Per-node trace table (latency / tokens)
    print(_c("\n  📡 Trace 明细 (node | type | 延迟 | tokens):", "y"))
    for tr in trace:
        lat = tr.get("latency_ms", 0)
        tok = tr.get("tokens")
        tok_s = f"{tok}tok" if tok else "-"
        print(_c(f"     {tr.get('node',''):<18} {tr.get('type',''):<18} "
                 f"{lat:>7.0f}ms  {tok_s}", "dim"))


async def run_query(query: str, config: dict, workers: dict) -> None:
    print("\n" + "=" * 70)
    print(_c(f"❓ {query}", "b"))
    print("=" * 70)
    state = AgentState(query=query, conversation_id=f"demo-{uuid.uuid4().hex[:6]}")

    async for ev in run_pipeline(state, workers, config):
        t = ev.get("type")
        if t == "routing":
            print(_c(f"🧭 路由 → {ev['intent']}", "c") + _c(f"  ({ev['reason']})", "dim"))
        elif t == "research":
            n = len(ev.get("profile", {}).get("anomalies", []))
            print(_c(f"🔬 研究: 数据画像就绪 (近期异常点 {n})", "dim"))
        elif t == "plan":
            print(_c("📋 规划:", "c"))
            for task in ev["tasks"]:
                print(f"     {task['worker']:<11} {task['description'][:46]}")
        elif t == "worker_start":
            print(_c(f"   ▶ {ev['worker']} 启动...", "dim"))
        elif t == "worker_result":
            ok = "✓" if ev["success"] else "✗"
            print(_c(f"   {ok} {ev['worker']}: {ev.get('summary','')}", "dim"))
        elif t == "abstention":
            print(_c(f"⚠️  弃答: {ev['reason']} (证据 {ev['evidence_count']} 条)", "y"))
        elif t == "final":
            r = ev["report"]
            print("\n" + _c("📊 报告", "b"))
            print(_c("摘要: ", "g") + r["summary"])
            for i, c in enumerate(r["conclusions"], 1):
                if c.get("abstained"):
                    continue
                conf = c.get("confidence", 0)
                print(_c(f"\n  结论{i} ", "g") + f"(置信 {conf:.0%}): {c['text']}")
                for e in c.get("evidence", [])[:2]:
                    quote = e.get("quote", "")[:60]
                    print(_c(f"      └ [{e.get('review_id','?')[:8]}] \"{quote}\"", "dim"))
            # trace summary
            trace = ev.get("trace", [])
            n_llm = sum(1 for tr in trace if tr["type"] == "llm_call")
            print(_c(f"\n  (trace: {len(trace)} 事件, {n_llm} 次LLM调用)", "dim"))
            if VERBOSE:
                _print_verbose_trace(trace)


async def main():
    global VERBOSE
    parser = argparse.ArgumentParser()
    parser.add_argument("query", nargs="?", default=None)
    parser.add_argument("--tour", action="store_true", help="预置示例巡演")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="展示 Agentic 检索轮次 + trace 明细")
    args = parser.parse_args()
    VERBOSE = args.verbose

    config = yaml.safe_load(open("config/default.yaml", encoding="utf-8"))
    workers = build_worker_registry()

    if args.tour:
        for q in TOUR:
            await run_query(q, config, workers)
    elif args.query:
        await run_query(args.query, config, workers)
    else:
        print(_c("VOC Agent 交互 Demo — 输入查询，Ctrl+C 退出", "b"))
        while True:
            try:
                q = input(_c("\n> ", "c")).strip()
            except (EOFError, KeyboardInterrupt):
                print("\n再见 👋"); break
            if q:
                await run_query(q, config, workers)


if __name__ == "__main__":
    asyncio.run(main())

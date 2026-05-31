"""
L3 End-to-end evaluation — report quality, faithfulness, abstention.

Runs the full pipeline over the e2e + abstention golden sets and scores:
  - Faithfulness: fraction of conclusions grounded in real evidence
  - Coverage: fraction of reference key points present in the report
  - LLM-as-Judge: Factuality / Coverage / Actionability (1-5 each)
  - Abstention: correct-abstain rate + false-confidence rate

The composite score here doubles as the L3 Agentic RL reward (PLAN.md §5).
"""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path

from voc_agent.eval.metrics import abstention_scores, coverage, faithfulness
from voc_agent.orchestrator import run_pipeline
from voc_agent.orchestrator.state import AgentState
from voc_agent.workers import build_worker_registry

E2E_PATH        = Path("data/golden_sets/e2e.jsonl")
ABSTENTION_PATH = Path("data/golden_sets/abstention.jsonl")

_JUDGE_SYSTEM = """\
你是酒店 VOC 分析报告的质量评审专家。给定用户问题和系统生成的报告，
从三个维度打分（1-5 分，5 最好），返回严格 JSON：

- factuality（事实性）：结论是否有证据支撑、无明显编造
- coverage（覆盖度）：是否覆盖了问题的关键方面
- actionability（可执行性）：是否给出对运营有用的具体洞察

输出格式：{"factuality": N, "coverage": N, "actionability": N, "comment": "一句话"}
只输出 JSON。"""


def load_jsonl(path: Path) -> list[dict]:
    records = []
    if not path.exists():
        return records
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


async def _run_one(rec: dict, config: dict, workers: dict) -> AgentState:
    state = AgentState(query=rec["query"], conversation_id="eval-e2e")
    async for _ in run_pipeline(state, workers, config):
        pass  # drain the stream; state is mutated in place
    return state


async def _judge(query: str, report_summary: str, conclusions: list,
                 config: dict) -> dict:
    """LLM-as-Judge scoring. Returns dict with 3 scores."""
    from voc_agent.orchestrator.tracing import get_llm_client, thinking_extra_body
    model = config.get("llm", {}).get("judge_model", "deepseek-v4-flash")
    client = get_llm_client(config)

    concl_text = "\n".join(f"- {c.get('text','')}" for c in conclusions[:8])
    user = (f"用户问题: {query}\n\n报告摘要: {report_summary}\n\n"
            f"结论列表:\n{concl_text}")
    try:
        resp = await client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": _JUDGE_SYSTEM},
                      {"role": "user", "content": user}],
            temperature=0.0, max_tokens=300,
            response_format={"type": "json_object"},
            extra_body=thinking_extra_body(),
        )
        raw = resp.choices[0].message.content or "{}"
        m = re.search(r'\{.*\}', raw, re.DOTALL)
        data = json.loads(m.group()) if m else {}
        return {
            "factuality":    float(data.get("factuality", 0)),
            "coverage":      float(data.get("coverage", 0)),
            "actionability": float(data.get("actionability", 0)),
            "comment":       data.get("comment", ""),
        }
    except Exception as e:
        return {"factuality": 0, "coverage": 0, "actionability": 0, "error": str(e)}


async def eval_e2e(config: dict, use_judge: bool = True,
                   limit: int | None = None) -> dict:
    """Run the e2e golden set: faithfulness + coverage + optional LLM judge."""
    golden = load_jsonl(E2E_PATH)
    if limit:
        golden = golden[:limit]
    workers = build_worker_registry()

    per_query = []
    faith_scores, cov_scores = [], []
    judge_totals = {"factuality": [], "coverage": [], "actionability": []}

    for rec in golden:
        state = await _run_one(rec, config, workers)
        report = state.final_report
        conclusions = [c.model_dump() for c in report.conclusions] if report else []
        report_text = (report.summary if report else "") + " " + \
                      " ".join(c.get("text", "") for c in conclusions)

        faith = faithfulness(conclusions)
        cov   = coverage(rec.get("reference_points", []), report_text)
        faith_scores.append(faith)
        cov_scores.append(cov)

        entry = {
            "query": rec["query"],
            "faithfulness": faith,
            "coverage": cov,
            "n_conclusions": len(conclusions),
            "abstained": state.abstained,
        }

        if use_judge and conclusions:
            j = await _judge(rec["query"], report.summary if report else "",
                             conclusions, config)
            entry["judge"] = j
            for k in judge_totals:
                if j.get(k):
                    judge_totals[k].append(j[k])

        per_query.append(entry)

    def avg(xs):
        return round(sum(xs) / len(xs), 4) if xs else 0.0

    result = {
        "layer": "L3_e2e",
        "n": len(golden),
        "avg_faithfulness": avg(faith_scores),
        "avg_coverage": avg(cov_scores),
        "per_query": per_query,
    }
    if use_judge:
        result["judge"] = {
            "factuality":    avg(judge_totals["factuality"]),
            "coverage":      avg(judge_totals["coverage"]),
            "actionability": avg(judge_totals["actionability"]),
        }
    return result


async def eval_abstention(config: dict) -> dict:
    """Run the abstention golden set: should the system refuse to conclude?"""
    golden = load_jsonl(ABSTENTION_PATH)
    workers = build_worker_registry()

    records, per_query = [], []
    for rec in golden:
        state = await _run_one(rec, config, workers)
        did_abstain = state.abstained or (
            state.final_report is not None and len(state.final_report.conclusions) == 0
        )
        records.append({"should_abstain": rec["should_abstain"],
                        "did_abstain": did_abstain})
        per_query.append({
            "query": rec["query"],
            "should_abstain": rec["should_abstain"],
            "did_abstain": did_abstain,
            "correct": rec["should_abstain"] == did_abstain,
        })

    scores = abstention_scores(records)
    return {"layer": "L3_abstention", "n": len(golden), **scores,
            "per_query": per_query}


def print_report(e2e_res: dict, abs_res: dict) -> None:
    print(f"\n{'='*55}")
    print(f"L3 端到端评估  (n={e2e_res['n']})")
    print(f"{'='*55}")
    print(f"忠实度 (Faithfulness): {e2e_res['avg_faithfulness']:.3f}")
    print(f"覆盖度 (Coverage):     {e2e_res['avg_coverage']:.3f}")
    if "judge" in e2e_res:
        j = e2e_res["judge"]
        print(f"LLM-Judge: 事实性={j['factuality']:.2f} "
              f"覆盖={j['coverage']:.2f} 可执行={j['actionability']:.2f} (满分5)")
    print(f"\n弃答测试 (n={abs_res['n']}):")
    print(f"  正确弃答率:      {abs_res['correct_rate']:.1%}")
    print(f"  ⚠️ 假自信率:     {abs_res['false_confidence_rate']:.1%} (该弃答却下结论)")
    print(f"  过度弃答率:      {abs_res['over_abstention_rate']:.1%}")


async def main():
    import os, yaml
    cfg_path = os.environ.get("VOC_CONFIG", "config/default.yaml")
    config = yaml.safe_load(open(cfg_path, encoding="utf-8"))
    e2e_res = await eval_e2e(config, use_judge=True)
    abs_res = await eval_abstention(config)
    print_report(e2e_res, abs_res)
    Path("data/eval_results").mkdir(parents=True, exist_ok=True)
    with open("data/eval_results/e2e.json", "w", encoding="utf-8") as f:
        json.dump({"e2e": e2e_res, "abstention": abs_res}, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    asyncio.run(main())

"""
Calculator Worker — stateful code execution with LLM codegen + self-repair.

Flow:
  1. LLM generates Python analysis code from task description + data context
  2. Code runs in KernelSession (stateful, cross-step variables)
  3. On failure: SelfRepairLoop asks LLM to fix (max 3 attempts)
  4. RESULT dict is returned as WorkerResult.data
  5. All attempts recorded in state.trace (training-ready)
"""

from __future__ import annotations

import time
from pathlib import Path

from voc_agent.harness.kernel import KernelSession
from voc_agent.harness.repair import self_repair_exec
from voc_agent.orchestrator.state import AgentState, SubTask, WorkerResult
from voc_agent.orchestrator.tracing import build_messages, get_llm_client, thinking_extra_body

_CODEGEN_SYSTEM = """\
你是酒店 VOC 数据分析专家，负责生成 Python 分析代码。

可用变量（已注入到命名空间）:
- `df`: pandas DataFrame，由调用方提供（可能为 None）
- `reviews`: list[dict]，评论列表（来自 Retriever）
- `absa_data`: list[dict]，ABSA 标注结果（来自 ABSAWorker）
- pandas, numpy, json, re, math, collections, datetime 已导入

输出规范:
- 将最终结果赋值给 RESULT（必须是 dict 或 list）
- 如需保存图表/表格，追加到 ARTIFACTS 列表：
    ARTIFACTS.append({"type": "table", "title": "xxx", "data": df.to_dict("records")})
- 不得使用文件 IO、网络请求、subprocess
- 数据不足时：RESULT = {"error": "数据不足", "reason": "具体原因"}

只输出 Python 代码，无需解释。"""


class CalculatorWorker:
    name = "calculator"

    async def run(
        self,
        task: SubTask,
        ctx: dict,
        config: dict | None = None,
    ) -> WorkerResult:
        cfg = config or {}
        model = cfg.get("llm", {}).get("worker_model", "deepseek-chat")

        # Collect data from dependency workers
        reviews: list[dict]  = []
        absa_data: list[dict] = []
        for dep_data in ctx.get("prior_results", {}).values():
            if isinstance(dep_data, list):
                for item in dep_data:
                    if isinstance(item, dict):
                        if "absa_labels" in item:
                            absa_data.append(item)
                        else:
                            reviews.append(item)

        task_desc = task.params.get("code_description", task.description)
        state: AgentState | None = ctx.get("_state")  # injected by dispatcher if available

        if state is None:
            # Fallback: create a minimal state for tracing
            from voc_agent.orchestrator.state import AgentState
            state = AgentState(query=task_desc, conversation_id="calc-standalone")

        t0 = time.time()

        # 1. Generate code via LLM
        data_summary = (
            f"reviews: {len(reviews)} 条  "
            f"absa_data: {len(absa_data)} 条  "
            f"reviews 字段: {list(reviews[0].keys()) if reviews else '[]'}"
        )
        dynamic_prompt = (
            f"分析任务: {task_desc}\n\n"
            f"可用数据摘要: {data_summary}\n\n"
            f"请生成完整的 Python 分析代码:"
        )
        messages = build_messages(
            system_prefix=_CODEGEN_SYSTEM,
            dynamic_user=dynamic_prompt,
        )
        client = get_llm_client(cfg)
        t_gen = time.time()
        resp = await client.chat.completions.create(
            model=model, messages=messages, temperature=0.2, max_tokens=1500,
            extra_body=thinking_extra_body(),
        )
        raw_code = resp.choices[0].message.content or ""
        gen_latency = (time.time() - t_gen) * 1000

        state.add_trace(
            node="calculator_codegen", type="llm_call", model=model,
            input=dynamic_prompt[:300], output=raw_code[:500],
            latency_ms=gen_latency,
            tokens=resp.usage.total_tokens if resp.usage else None,
        )

        # Strip markdown fences
        import re
        m = re.search(r'```(?:python)?\s*\n(.*?)```', raw_code, re.DOTALL)
        code = m.group(1).strip() if m else raw_code.strip()

        # 2. Build kernel session + inject data
        session = KernelSession(session_id=task.id)
        session.inject("reviews",   reviews)
        session.inject("absa_data", absa_data)

        # Convert reviews to DataFrame for convenience
        try:
            import pandas as pd
            session.inject("df", pd.DataFrame(reviews) if reviews else None)
        except Exception:
            session.inject("df", None)

        # 3. Execute with self-repair
        result = await self_repair_exec(
            session=session,
            code=code,
            task_desc=task_desc,
            state=state,
            config=cfg,
            node_name="calculator",
        )

        total_latency = (time.time() - t0) * 1000

        if not result.success:
            return WorkerResult(
                task_id=task.id, worker=self.name, success=False,
                error=f"代码执行失败（{result.repair_count} 次修复后）: {result.error}",
                latency_ms=total_latency,
            )

        # Save artifacts
        artifact_ids = []
        from voc_agent.harness.artifacts import save_artifact
        for art in result.artifacts:
            try:
                artifact_ids.append(save_artifact(art))
            except Exception:
                pass

        return WorkerResult(
            task_id=task.id,
            worker=self.name,
            success=True,
            data={
                "result":       result.result,
                "artifacts":    artifact_ids,
                "repair_count": result.repair_count,
                "stdout":       result.stdout[:1000] if result.stdout else "",
            },
            evidence=[],  # Calculator doesn't produce review evidence directly
            latency_ms=total_latency,
        )

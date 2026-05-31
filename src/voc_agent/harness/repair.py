"""
SelfRepairLoop — catches execution errors and asks LLM to fix the code.

Protocol:
  1. Execute code in kernel/sandbox
  2. On failure: send (original_code, traceback, task_desc) to LLM
  3. LLM returns corrected code
  4. Re-execute; repeat up to MAX_REPAIRS times
  5. Log every repair attempt to state.trace (training-ready)
"""

from __future__ import annotations

import re
import time
from pathlib import Path

from voc_agent.harness.kernel import ExecResult, KernelSession
from voc_agent.orchestrator.state import AgentState

MAX_REPAIRS = 3

_REPAIR_SYSTEM = """\
你是 Python 数据分析代码修复专家。

给定：
- 原始任务描述
- 失败的代码
- 错误信息 / traceback

你的任务：输出修复后的完整 Python 代码（不要解释，只输出代码）。

约束：
- 可用库：pandas, numpy, json, re, math, collections, datetime
- 必须将最终结果赋值给 RESULT（dict 或 list）
- 不得使用 open(), requests, subprocess 等 IO/网络操作
- 如果数据不足以完成分析，设置 RESULT = {"error": "数据不足", "reason": "..."}"""


async def self_repair_exec(
    session: KernelSession,
    code: str,
    task_desc: str,
    state: AgentState,
    config: dict | None = None,
    node_name: str = "calculator",
) -> ExecResult:
    """
    Execute code with automatic LLM-driven self-repair on failure.
    Each attempt is recorded in state.trace.
    Returns the final ExecResult (success or last failure).
    """
    cfg = config or {}
    model = cfg.get("llm", {}).get("worker_model", "deepseek-chat")

    result = session.exec(code)
    _log_attempt(state, node_name, code, result, attempt=0)

    if result.success:
        return result

    current_code = code
    for attempt in range(1, MAX_REPAIRS + 1):
        fixed_code = await _ask_llm_to_fix(
            current_code, result.traceback or result.error or "",
            task_desc, model, state, node_name, attempt
        )
        if not fixed_code:
            break

        result = session.exec(fixed_code)
        result = ExecResult(
            success=result.success,
            result=result.result,
            artifacts=result.artifacts,
            error=result.error,
            traceback=result.traceback,
            stdout=result.stdout,
            latency_ms=result.latency_ms,
            repair_count=attempt,
        )
        _log_attempt(state, node_name, fixed_code, result, attempt=attempt)
        current_code = fixed_code

        if result.success:
            break

    return result


async def _ask_llm_to_fix(
    code: str,
    error: str,
    task_desc: str,
    model: str,
    state: AgentState,
    node: str,
    attempt: int,
) -> str | None:
    from voc_agent.orchestrator.tracing import get_llm_client, thinking_extra_body

    client = get_llm_client()
    user_msg = (
        f"任务描述: {task_desc}\n\n"
        f"失败的代码:\n```python\n{code}\n```\n\n"
        f"错误信息:\n{error}\n\n"
        f"请输出修复后的完整代码（仅代码，无解释）:"
    )
    t0 = time.time()
    try:
        resp = await client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": _REPAIR_SYSTEM},
                {"role": "user",   "content": user_msg},
            ],
            temperature=0.2,
            max_tokens=1500,
            extra_body=thinking_extra_body(),
        )
        raw = resp.choices[0].message.content or ""
        latency = (time.time() - t0) * 1000
        tokens = resp.usage.total_tokens if resp.usage else None

        state.add_trace(
            node=node,
            type="repair_llm_call",
            model=model,
            input=user_msg[:500],
            output=raw[:500],
            latency_ms=latency,
            tokens=tokens,
            metadata={"attempt": attempt},
        )
        return _extract_code(raw)
    except Exception as e:
        state.add_trace(node=node, type="repair_error",
                        error=str(e), metadata={"attempt": attempt})
        return None


def _extract_code(raw: str) -> str:
    """Strip markdown code fences if present."""
    m = re.search(r'```(?:python)?\s*\n(.*?)```', raw, re.DOTALL)
    if m:
        return m.group(1).strip()
    return raw.strip()


def _log_attempt(
    state: AgentState,
    node: str,
    code: str,
    result: ExecResult,
    attempt: int,
) -> None:
    state.add_trace(
        node=node,
        type="code_exec",
        input=code[:500],
        output={"success": result.success, "result": str(result.result)[:200],
                "error": result.error},
        latency_ms=result.latency_ms,
        metadata={"attempt": attempt, "repair_count": result.repair_count},
    )

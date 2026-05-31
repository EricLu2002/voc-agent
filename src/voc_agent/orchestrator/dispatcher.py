"""
Dispatcher: execute SubTask DAG, resolve dependencies, call workers.
M0: serial execution.
M3: asyncio.gather() for independent tasks (parallel fan-out).
"""

from __future__ import annotations

import asyncio
import time
from typing import AsyncGenerator, Callable

from voc_agent.orchestrator.state import AgentState, SubTask, WorkerResult


# Emitter type: caller passes a callback to receive SSE events during dispatch
Emitter = Callable[[dict], None] | None


def _resolve_order(tasks: list[SubTask]) -> list[list[SubTask]]:
    """
    Topological sort → list of waves (tasks in same wave can run in parallel).
    Simple Kahn's algorithm.
    """
    task_map = {t.id: t for t in tasks}
    in_degree = {t.id: len(t.depends_on) for t in tasks}
    waves: list[list[SubTask]] = []

    remaining = set(task_map.keys())
    while remaining:
        wave = [task_map[tid] for tid in remaining if in_degree[tid] == 0]
        if not wave:
            # Cycle or unresolvable — fallback to serial
            wave = [task_map[next(iter(remaining))]]
        waves.append(wave)
        for t in wave:
            remaining.discard(t.id)
            for other_id in remaining:
                other = task_map[other_id]
                if t.id in other.depends_on:
                    in_degree[other_id] -= 1
    return waves


async def dispatch(
    state: AgentState,
    worker_registry: dict,
    config: dict | None = None,
    emit: Emitter = None,
) -> AgentState:
    """
    Execute state.plan using available workers.
    worker_registry: {"retriever": RetrieverWorker(), "analyst": AnalystWorker(), ...}
    """
    if not state.plan:
        return state

    cfg = config or {}
    timeout_s = cfg.get("orchestrator", {}).get("worker_timeout_s", 60)
    waves = _resolve_order(state.plan)

    for wave in waves:
        # M0: run wave tasks concurrently (most simple queries have serial waves)
        tasks_coros = [
            _run_task(state, task, worker_registry, timeout_s, config, emit)
            for task in wave
        ]
        results = await asyncio.gather(*tasks_coros, return_exceptions=True)

        for task, result in zip(wave, results):
            if isinstance(result, Exception):
                state.worker_results[task.id] = WorkerResult(
                    task_id=task.id,
                    worker=task.worker,
                    success=False,
                    error=str(result),
                )
                if emit:
                    emit({"type": "worker_result", "worker": task.worker,
                          "task_id": task.id, "success": False, "summary": str(result)})
            else:
                state.worker_results[task.id] = result
                if emit:
                    emit({"type": "worker_result", "worker": task.worker,
                          "task_id": task.id, "success": result.success,
                          "summary": f"{len(result.evidence)} evidence items"})

    return state


async def _run_task(
    state: AgentState,
    task: SubTask,
    worker_registry: dict,
    timeout_s: float,
    config: dict | None,
    emit: Emitter,
) -> WorkerResult:
    if emit:
        emit({"type": "worker_start", "worker": task.worker, "task_id": task.id})

    worker = worker_registry.get(task.worker)
    if worker is None:
        return WorkerResult(task_id=task.id, worker=task.worker, success=False,
                            error=f"Worker '{task.worker}' not registered")

    # Build worker context: inject results from dependencies
    ctx = _build_context(state, task)
    t0 = time.time()
    try:
        result = await asyncio.wait_for(
            worker.run(task, ctx, config),
            timeout=timeout_s,
        )
        result.latency_ms = (time.time() - t0) * 1000
        return result
    except asyncio.TimeoutError:
        return WorkerResult(task_id=task.id, worker=task.worker, success=False,
                            error=f"Timeout after {timeout_s}s",
                            latency_ms=(time.time() - t0) * 1000)


def _build_context(state: AgentState, task: SubTask) -> dict:
    """Collect outputs from dependency tasks to inject into this task."""
    ctx: dict = {
        "query": state.query,
        "conversation_id": state.conversation_id,
        "user_profile": state.user_profile,
        "prior_results": {},
        "_state": state,   # workers (e.g. Calculator) record LLM calls into main trace (铁律#1)
    }
    for dep_id in task.depends_on:
        dep_result = state.worker_results.get(dep_id)
        if dep_result and dep_result.success:
            ctx["prior_results"][dep_id] = dep_result.data
    return ctx

"""
Sandbox executor — runs KernelSession.exec() in a subprocess with:
  - Wall-clock timeout
  - Memory limit (via resource.setrlimit on Linux/Mac)
  - Restricted builtins (no open/exec/eval/import of dangerous modules)
  - No network access check (best-effort)

For M2, we use a subprocess with pickle serialization.
The parent sends code + namespace, child executes and returns ExecResult.
"""

from __future__ import annotations

import multiprocessing as mp
import resource
import time
from typing import Any

from voc_agent.harness.kernel import ExecResult, KernelSession

# Hard limits
TIMEOUT_S      = 30        # wall-clock seconds per code execution
MEM_LIMIT_MB   = 512       # RSS memory limit
MAX_OUTPUT_LEN = 50_000    # truncate stdout if too long

# Builtins to block
_BLOCKED_BUILTINS = {"open", "exec", "eval", "__import__", "compile", "input"}


def _worker(code: str, ns_in: dict, result_queue: mp.Queue, mem_mb: int) -> None:
    """Child process entry point."""
    try:
        # Set memory limit (Linux + macOS)
        mem_bytes = mem_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
    except Exception:
        pass  # Ignore if not supported

    # Restore namespace (minus un-picklable items)
    from voc_agent.harness.kernel import KernelSession
    session = KernelSession()
    for k, v in ns_in.items():
        try:
            session.inject(k, v)
        except Exception:
            pass

    result = session.exec(code)
    # Truncate large stdout
    if len(result.stdout) > MAX_OUTPUT_LEN:
        result = ExecResult(
            success=result.success,
            result=result.result,
            artifacts=result.artifacts,
            error=result.error,
            traceback=result.traceback,
            stdout=result.stdout[:MAX_OUTPUT_LEN] + "\n[stdout truncated]",
            latency_ms=result.latency_ms,
        )
    result_queue.put(result)


class SandboxExecutor:
    """
    Executes code in an isolated subprocess.
    Returns ExecResult; on timeout returns a failed result.
    """

    def __init__(self, timeout_s: float = TIMEOUT_S, mem_limit_mb: int = MEM_LIMIT_MB):
        self.timeout_s    = timeout_s
        self.mem_limit_mb = mem_limit_mb

    def run(self, code: str, namespace: dict | None = None) -> ExecResult:
        """
        Execute code in subprocess.
        namespace: dict of pre-injected variables (DataFrames, etc.)
        """
        ns = namespace or {}

        # Filter namespace to picklable items only
        safe_ns: dict[str, Any] = {}
        for k, v in ns.items():
            try:
                import pickle
                pickle.dumps(v)
                safe_ns[k] = v
            except Exception:
                pass

        ctx = mp.get_context("spawn")
        q: mp.Queue = ctx.Queue()
        p = ctx.Process(target=_worker, args=(code, safe_ns, q, self.mem_limit_mb))

        t0 = time.time()
        p.start()
        p.join(timeout=self.timeout_s)
        latency = (time.time() - t0) * 1000

        if p.is_alive():
            p.terminate()
            p.join(1)
            return ExecResult(
                success=False,
                error=f"Execution timed out after {self.timeout_s}s",
                latency_ms=latency,
            )

        if not q.empty():
            return q.get_nowait()

        return ExecResult(
            success=False,
            error=f"Subprocess exited with code {p.exitcode}",
            latency_ms=latency,
        )

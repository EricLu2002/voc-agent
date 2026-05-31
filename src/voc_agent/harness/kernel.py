"""
KernelSession — stateful Python execution kernel.

Variables persist across steps within a session (like a Jupyter kernel).
Each session has an isolated namespace pre-loaded with analysis libraries.
`RESULT` is the convention for returning structured output from code.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any


# Libraries injected into every kernel namespace
KERNEL_PRELUDE = """
import pandas as pd
import numpy as np
import json
import re
import math
from collections import Counter, defaultdict
from datetime import datetime, timedelta

# Statistical libraries (available but not imported by default)
# import scipy.stats as stats
# import statsmodels.api as sm

# Reproducibility
import random
random.seed(42)
np.random.seed(42)

RESULT = None   # code must set this to return structured output
ARTIFACTS = []  # code can append {"type": "table"|"figure", "data": ..., "title": "..."}
"""


@dataclass
class ExecResult:
    success: bool
    result: Any = None          # value of RESULT after execution
    artifacts: list[dict] = field(default_factory=list)
    error: str | None = None
    traceback: str | None = None
    stdout: str = ""
    latency_ms: float = 0.0
    repair_count: int = 0       # how many self-repairs were needed


class KernelSession:
    """
    Stateful execution session. Variables accumulate across exec() calls.
    One session per Calculator subtask chain; discarded after the task completes.
    """

    def __init__(self, session_id: str | None = None):
        self.session_id = session_id or str(uuid.uuid4())
        self._ns: dict[str, Any] = {}
        self._step = 0
        self.created_at = time.time()
        self._init_namespace()

    def _init_namespace(self) -> None:
        exec(KERNEL_PRELUDE, self._ns)  # noqa: S102

    def inject(self, name: str, value: Any) -> None:
        """Inject a variable into the namespace (e.g., a DataFrame)."""
        self._ns[name] = value

    def exec(self, code: str) -> ExecResult:
        """Execute code in the persistent namespace. Returns ExecResult."""
        import io
        import traceback as tb_module
        from contextlib import redirect_stdout

        self._step += 1
        # Reset per-step output markers
        self._ns["RESULT"]    = None
        self._ns["ARTIFACTS"] = []

        stdout_buf = io.StringIO()
        t0 = time.time()
        try:
            with redirect_stdout(stdout_buf):
                exec(code, self._ns)  # noqa: S102
            latency = (time.time() - t0) * 1000
            return ExecResult(
                success=True,
                result=self._ns.get("RESULT"),
                artifacts=list(self._ns.get("ARTIFACTS", [])),
                stdout=stdout_buf.getvalue(),
                latency_ms=latency,
            )
        except Exception:
            latency = (time.time() - t0) * 1000
            tb_str = tb_module.format_exc()
            return ExecResult(
                success=False,
                error=tb_str.split("\n")[-2],   # last non-empty line = error msg
                traceback=tb_str,
                stdout=stdout_buf.getvalue(),
                latency_ms=latency,
            )

    def get(self, name: str, default: Any = None) -> Any:
        return self._ns.get(name, default)

    def reset(self) -> None:
        self._ns = {}
        self._step = 0
        self._init_namespace()

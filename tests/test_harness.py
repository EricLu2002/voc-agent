"""Unit tests for Calculator harness (no GPU, no LLM calls needed)."""

from __future__ import annotations

import pytest

from voc_agent.harness.kernel import ExecResult, KernelSession


class TestKernelSession:

    def test_simple_exec(self):
        s = KernelSession()
        r = s.exec("RESULT = {'value': 42}")
        assert r.success
        assert r.result == {"value": 42}

    def test_stateful_across_steps(self):
        s = KernelSession()
        s.exec("x = 10")
        r = s.exec("RESULT = x * 2")
        assert r.success
        assert r.result == 20

    def test_pandas_available(self):
        s = KernelSession()
        r = s.exec("""
import pandas as pd
df = pd.DataFrame({'a': [1, 2, 3]})
RESULT = {'mean': df['a'].mean()}
""")
        assert r.success
        assert r.result["mean"] == 2.0

    def test_numpy_available(self):
        s = KernelSession()
        r = s.exec("RESULT = {'pi': float(np.pi)}")
        assert r.success
        assert abs(r.result["pi"] - 3.14159) < 0.001

    def test_inject_variable(self):
        s = KernelSession()
        s.inject("my_list", [10, 20, 30])
        r = s.exec("RESULT = {'sum': sum(my_list)}")
        assert r.success
        assert r.result["sum"] == 60

    def test_inject_dataframe(self):
        import pandas as pd
        s = KernelSession()
        s.inject("df", pd.DataFrame({"score": [1, 3, 5]}))
        r = s.exec("RESULT = {'mean_score': df['score'].mean()}")
        assert r.success
        assert r.result["mean_score"] == 3.0

    def test_error_returns_failure(self):
        s = KernelSession()
        r = s.exec("x = 1 / 0")
        assert not r.success
        assert "ZeroDivisionError" in (r.traceback or "")

    def test_syntax_error(self):
        s = KernelSession()
        r = s.exec("def bad(: pass")
        assert not r.success

    def test_namespace_persists_after_error(self):
        """Error in one step should not corrupt previous variables."""
        s = KernelSession()
        s.exec("good_var = 99")
        s.exec("raise ValueError('oops')")   # error — ignore result
        r = s.exec("RESULT = good_var")
        assert r.success
        assert r.result == 99

    def test_artifacts_collection(self):
        s = KernelSession()
        r = s.exec("""
ARTIFACTS.append({"type": "table", "title": "test", "data": [{"a": 1}]})
RESULT = {"done": True}
""")
        assert r.success
        assert len(r.artifacts) == 1
        assert r.artifacts[0]["type"] == "table"

    def test_stdout_captured(self):
        s = KernelSession()
        r = s.exec("print('hello world'); RESULT = 1")
        assert r.success
        assert "hello world" in r.stdout

    def test_random_seed_fixed(self):
        s1 = KernelSession()
        r1 = s1.exec("RESULT = int(np.random.randint(0, 1000000))")
        s2 = KernelSession()
        r2 = s2.exec("RESULT = int(np.random.randint(0, 1000000))")
        assert r1.result == r2.result   # reproducible

    def test_reset_clears_state(self):
        s = KernelSession()
        s.exec("persisted = 42")
        s.reset()
        r = s.exec("RESULT = 'persisted' in dir()")
        assert r.success
        assert r.result is False


class TestExecResult:
    def test_success_default_repair_count(self):
        r = ExecResult(success=True, result={"x": 1})
        assert r.repair_count == 0

    def test_failure_stores_error(self):
        r = ExecResult(success=False, error="test error")
        assert r.error == "test error"
        assert r.result is None

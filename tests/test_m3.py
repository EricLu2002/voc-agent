"""M3 tests: abstention, memory recall/persist, complex planner, date sorting."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from voc_agent.orchestrator.state import AgentState, SubTask, WorkerResult

DB_EXISTS = Path("data/voc.duckdb").exists()


class TestAbstention:
    def test_abstain_when_no_evidence(self):
        from voc_agent.orchestrator.aggregator import aggregate
        state = AgentState(query="test", conversation_id="c1")
        # No worker results → no evidence → abstain
        state = aggregate(state)
        assert state.abstained is True
        assert len(state.evidence) == 0

    @pytest.mark.skipif(not DB_EXISTS, reason="DB required for evidence verification")
    def test_no_abstain_with_real_evidence(self):
        from voc_agent.orchestrator.aggregator import aggregate
        import duckdb
        # Grab real review_ids from the corpus
        conn = duckdb.connect("data/voc.duckdb", read_only=True)
        ids = [r[0] for r in conn.execute(
            "SELECT review_id FROM reviews LIMIT 5").fetchall()]
        conn.close()

        state = AgentState(query="test", conversation_id="c2")
        state.worker_results["t1"] = WorkerResult(
            task_id="t1", worker="analyst", success=True,
            evidence=[{"review_id": rid, "quote": "测试"} for rid in ids],
        )
        state = aggregate(state)
        assert state.abstained is False
        assert len(state.evidence) == 5

    @pytest.mark.skipif(not DB_EXISTS, reason="DB required")
    def test_hallucinated_evidence_dropped(self):
        from voc_agent.orchestrator.aggregator import aggregate
        state = AgentState(query="test", conversation_id="c3")
        state.worker_results["t1"] = WorkerResult(
            task_id="t1", worker="analyst", success=True,
            evidence=[
                {"review_id": "FAKE_ID_DOES_NOT_EXIST_123", "quote": "幻觉"},
                {"review_id": "ALSO_FAKE_456", "quote": "幻觉2"},
            ],
        )
        state = aggregate(state)
        # All evidence hallucinated → dropped → abstain
        assert len(state.evidence) == 0
        assert state.abstained is True


class TestMemory:
    def test_recall_and_persist_roundtrip(self, tmp_path, monkeypatch):
        import voc_agent.memory.long_term as lt
        monkeypatch.setattr(lt, "_STORE_DIR", tmp_path)

        import asyncio
        state = AgentState(query="北京酒店卫生", conversation_id="conv-mem-1")
        state.plan = [
            SubTask(id="t1", worker="retriever", description="",
                    params={"hotel_name": "北京索菲特", "focus_aspect": "卫生"}),
        ]
        # Persist
        asyncio.run(lt.extract_and_persist(state))

        # New state, same conversation → recall should restore
        state2 = AgentState(query="follow up", conversation_id="conv-mem-1")
        asyncio.run(lt.recall(state2))
        assert "卫生" in state2.user_profile.get("recent_aspects", [])
        assert state2.user_profile.get("last_hotel_name") == "北京索菲特"


class TestComplexPlanner:
    def test_complex_prompt_loaded(self):
        from voc_agent.orchestrator.planner import _get_system_prompt
        simple = _get_system_prompt(complex_=False)
        complex_ = _get_system_prompt(complex_=True)
        assert simple != complex_
        assert "并行" in complex_ or "fan-out" in complex_.lower()


@pytest.mark.skipif(not DB_EXISTS, reason="DB required")
class TestDateSorting:
    def test_timeseries_months_sorted(self):
        from voc_agent.mcp.server import handle_get_aspect_timeseries
        ts = handle_get_aspect_timeseries({"aspect": "服务"})
        months = [p["month"] for p in ts]
        assert months == sorted(months), "月份未正确排序"
        # All months in YYYY-MM format
        for m in months:
            assert len(m) == 7 and m[4] == "-", f"格式错误: {m}"

    def test_anomalies_use_absa(self):
        from voc_agent.mcp.server import handle_get_anomalies
        anomalies = handle_get_anomalies({"scope": "all", "top_n": 5})
        if anomalies:
            assert anomalies[0]["source"] == "absa_model"
            assert "z_score" in anomalies[0]


class TestResearchNode:
    @pytest.mark.skipif(not DB_EXISTS, reason="DB required")
    def test_research_produces_profile(self):
        import asyncio
        from voc_agent.orchestrator.research import research
        state = AgentState(query="对比各酒店噪音问题", conversation_id="c-research")
        state = asyncio.run(research(state))
        assert state.data_profile is not None
        assert "available_aspects" in state.data_profile
        assert len(state.data_profile["available_aspects"]) == 8

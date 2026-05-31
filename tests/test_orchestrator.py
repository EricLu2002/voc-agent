"""Unit tests for orchestrator components (no DB required)."""

from __future__ import annotations

import json
import pytest

from voc_agent.orchestrator.state import AgentState, SubTask
from voc_agent.orchestrator.planner import _parse_plan
from voc_agent.orchestrator.router import _parse_intent
from voc_agent.orchestrator.dispatcher import _resolve_order


class TestRouter:
    def test_parse_valid_json(self):
        raw = '{"intent": "simple", "reason": "单酒店查询"}'
        result = _parse_intent(raw)
        assert result["intent"] == "simple"

    def test_parse_json_in_text(self):
        raw = '解析结果：{"intent": "complex", "reason": "多步分析"} 以上。'
        result = _parse_intent(raw)
        assert result["intent"] == "complex"

    def test_parse_fallback(self):
        result = _parse_intent("无效内容")
        assert result["intent"] == "clarify"


class TestPlanner:
    def test_parse_simple_plan(self):
        raw = json.dumps([
            {"id": "t1", "worker": "retriever", "description": "检索",
             "params": {"hotel_name": "索菲特"}, "depends_on": []},
            {"id": "t2", "worker": "analyst", "description": "分析",
             "params": {}, "depends_on": ["t1"]},
        ])
        tasks = _parse_plan(raw)
        assert len(tasks) == 2
        assert tasks[0].worker == "retriever"
        assert tasks[1].depends_on == ["t1"]

    def test_parse_plan_with_code_fence(self):
        raw = '```json\n[{"id":"t1","worker":"retriever","description":"","params":{},"depends_on":[]}]\n```'
        tasks = _parse_plan(raw)
        assert len(tasks) == 1

    def test_parse_empty(self):
        tasks = _parse_plan("无效")
        assert tasks == []


class TestDispatcher:
    def test_resolve_order_simple_chain(self):
        tasks = [
            SubTask(id="t1", worker="retriever", description="", depends_on=[]),
            SubTask(id="t2", worker="analyst",   description="", depends_on=["t1"]),
        ]
        waves = _resolve_order(tasks)
        assert len(waves) == 2
        assert waves[0][0].id == "t1"
        assert waves[1][0].id == "t2"

    def test_resolve_order_parallel(self):
        tasks = [
            SubTask(id="t1", worker="retriever", description="", depends_on=[]),
            SubTask(id="t2", worker="retriever", description="", depends_on=[]),
            SubTask(id="t3", worker="analyst",   description="", depends_on=["t1", "t2"]),
        ]
        waves = _resolve_order(tasks)
        assert len(waves) == 2
        first_ids = {t.id for t in waves[0]}
        assert first_ids == {"t1", "t2"}
        assert waves[1][0].id == "t3"

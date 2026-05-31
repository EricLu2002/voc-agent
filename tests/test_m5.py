"""M5 distillation tests — data pipeline + router inference parsing (no GPU/API)."""

from __future__ import annotations

import json

from voc_agent.training.data_pipeline import (
    ASPECTS, double_filter, generate_queries, to_sft_example,
)
from voc_agent.training.router_infer import _parse_intent


class TestQueryGeneration:
    def test_generate_balanced(self):
        qs = generate_queries(["测试酒店A", "测试酒店B"], n_per_intent=10)
        assert len(qs) == 40
        from collections import Counter
        intents = Counter(q["template_intent"] for q in qs)
        assert intents["simple"] == 10
        assert intents["complex"] == 10
        assert intents["out_of_scope"] == 10
        assert intents["clarify"] == 10

    def test_simple_queries_contain_hotel(self):
        qs = generate_queries(["华尔道夫酒店"], n_per_intent=20)
        simple = [q for q in qs if q["template_intent"] == "simple"]
        # Every simple query embeds the hotel name + an aspect
        for q in simple:
            assert "华尔道夫酒店" in q["query"]
            assert any(a in q["query"] for a in ASPECTS)

    def test_deterministic_seed(self):
        q1 = generate_queries(["A"], n_per_intent=5, seed=1)
        q2 = generate_queries(["A"], n_per_intent=5, seed=1)
        assert [q["query"] for q in q1] == [q["query"] for q in q2]


class TestDoubleFilter:
    def test_keeps_agreement_only(self):
        records = [
            {"query": "a", "template_intent": "simple",  "teacher_intent": "simple"},
            {"query": "b", "template_intent": "complex", "teacher_intent": "simple"},
            {"query": "c", "template_intent": "clarify", "teacher_intent": "clarify"},
        ]
        kept, stats = double_filter(records)
        assert len(kept) == 2
        assert stats["agreement_rate"] == round(2 / 3, 4)

    def test_empty(self):
        kept, stats = double_filter([])
        assert kept == []
        assert stats["agreement_rate"] == 0.0


class TestSFTFormatting:
    def test_sft_example_structure(self):
        ex = to_sft_example("北京索菲特的卫生怎么样", "simple")
        assert "messages" in ex
        roles = [m["role"] for m in ex["messages"]]
        assert roles == ["system", "user", "assistant"]
        # Assistant target is valid JSON with the right intent
        target = json.loads(ex["messages"][-1]["content"])
        assert target["intent"] == "simple"
        assert "reason" in target

    def test_user_message_is_query(self):
        ex = to_sft_example("测试查询", "complex", "测试理由")
        assert ex["messages"][1]["content"] == "测试查询"
        target = json.loads(ex["messages"][-1]["content"])
        assert target["reason"] == "测试理由"


class TestRouterInferParsing:
    def test_parse_clean_json(self):
        r = _parse_intent('{"intent": "simple", "reason": "x"}')
        assert r["intent"] == "simple"

    def test_parse_json_with_noise(self):
        r = _parse_intent('好的{"intent": "complex", "reason": "多步"}以上')
        assert r["intent"] == "complex"

    def test_parse_keyword_fallback(self):
        r = _parse_intent("this looks like out_of_scope to me")
        assert r["intent"] == "out_of_scope"
        assert r["reason"] == "keyword-fallback"

    def test_parse_total_failure(self):
        r = _parse_intent("完全无法解析的内容")
        assert r["intent"] == "clarify"

    def test_invalid_intent_rejected(self):
        # JSON parses but intent not in allowed set → fallback
        r = _parse_intent('{"intent": "banana", "reason": "x"}')
        assert r["intent"] == "clarify"

    def test_strip_qwen3_think_block(self):
        # Qwen3 may emit a thinking block before the JSON — must be stripped
        raw = '<think>用户问单个酒店单维度</think>{"intent": "simple", "reason": "x"}'
        r = _parse_intent(raw)
        assert r["intent"] == "simple"

    def test_strip_think_block_with_json_inside_think(self):
        # JSON-looking text inside <think> must not fool the parser
        raw = ('<think>可能是 {"intent":"complex"} 吧</think>'
               '{"intent": "clarify", "reason": "真正答案"}')
        r = _parse_intent(raw)
        assert r["intent"] == "clarify"

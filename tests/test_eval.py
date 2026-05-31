"""M4 evaluation tests — metrics (pure functions) + golden set integrity."""

from __future__ import annotations

import json
from pathlib import Path

from voc_agent.eval import metrics
from voc_agent.eval.runner import composite_reward


class TestMetrics:
    def test_accuracy(self):
        assert metrics.accuracy(["a", "b", "c"], ["a", "b", "x"]) == 2 / 3
        assert metrics.accuracy([], []) == 0.0

    def test_per_class_prf_perfect(self):
        prf = metrics.per_class_prf(["a", "b"], ["a", "b"], ["a", "b"])
        assert prf["a"]["f1"] == 1.0
        assert prf["b"]["f1"] == 1.0

    def test_macro_f1(self):
        f1 = metrics.macro_f1(["a", "a", "b"], ["a", "a", "b"], ["a", "b"])
        assert f1 == 1.0

    def test_confusion_matrix(self):
        cm = metrics.confusion_matrix(["a", "b"], ["a", "a"], ["a", "b"])
        assert cm["a"]["a"] == 1
        assert cm["b"]["a"] == 1
        assert cm["b"]["b"] == 0

    def test_set_prf(self):
        r = metrics.set_prf({"retriever", "analyst"}, {"retriever", "analyst"})
        assert r["f1"] == 1.0
        r2 = metrics.set_prf({"retriever", "analyst"}, {"retriever"})
        assert r2["precision"] == 1.0
        assert r2["recall"] == 0.5

    def test_faithfulness(self):
        conclusions = [
            {"text": "a", "evidence": [{"review_id": "1"}], "abstained": False},
            {"text": "b", "evidence": [], "abstained": False},
        ]
        assert metrics.faithfulness(conclusions) == 0.5

    def test_faithfulness_all_abstained(self):
        conclusions = [{"text": "", "evidence": [], "abstained": True}]
        assert metrics.faithfulness(conclusions) == 1.0  # nothing claimed

    def test_coverage(self):
        assert metrics.coverage(["卫生", "服务"], "卫生很差但服务好") == 1.0
        assert metrics.coverage(["卫生", "噪音"], "只提到卫生") == 0.5

    def test_abstention_scores(self):
        records = [
            {"should_abstain": True,  "did_abstain": True},   # correct
            {"should_abstain": True,  "did_abstain": False},  # false confidence!
            {"should_abstain": False, "did_abstain": False},  # correct
            {"should_abstain": False, "did_abstain": True},   # over-abstention
        ]
        s = metrics.abstention_scores(records)
        assert s["correct_rate"] == 0.5
        assert s["false_confidence_rate"] == 0.5   # 1 of 2 should-abstain failed
        assert s["over_abstention_rate"] == 0.5


class TestCompositeReward:
    def test_perfect_scores(self):
        routing = {"accuracy": 1.0}
        tools   = {"worker_f1": 1.0}
        e2e     = {"avg_faithfulness": 1.0,
                   "judge": {"factuality": 5, "coverage": 5, "actionability": 5}}
        abst    = {"correct_rate": 1.0, "false_confidence_rate": 0.0}
        r = composite_reward(routing, tools, e2e, abst)
        assert r["composite_reward"] == 1.0
        assert r["penalty"] == 0.0

    def test_false_confidence_penalty(self):
        routing = {"accuracy": 1.0}
        tools   = {"worker_f1": 1.0}
        e2e     = {"avg_faithfulness": 1.0,
                   "judge": {"factuality": 5, "coverage": 5, "actionability": 5}}
        abst    = {"correct_rate": 0.5, "false_confidence_rate": 1.0}
        r = composite_reward(routing, tools, e2e, abst)
        # base reduced (abstention_correct=0.5) + 0.5 penalty
        assert r["penalty"] == 0.5
        assert r["composite_reward"] < 0.5

    def test_empty_inputs(self):
        r = composite_reward(None, None, None, None)
        assert r["composite_reward"] == 0.0


class TestGoldenSets:
    def test_routing_golden_valid(self):
        path = Path("data/golden_sets/routing.jsonl")
        recs = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        assert len(recs) >= 40
        valid = {"simple", "complex", "out_of_scope", "clarify"}
        for r in recs:
            assert r["intent"] in valid
            assert r["query"]
        # All 4 classes represented
        intents = {r["intent"] for r in recs}
        assert intents == valid

    def test_tool_selection_golden_valid(self):
        path = Path("data/golden_sets/tool_selection.jsonl")
        recs = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        valid_workers = {"retriever", "absa", "calculator", "analyst"}
        for r in recs:
            assert r["expected_workers"]
            for w in r["expected_workers"]:
                assert w in valid_workers

    def test_abstention_golden_valid(self):
        path = Path("data/golden_sets/abstention.jsonl")
        recs = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        assert len(recs) >= 5
        for r in recs:
            assert r["should_abstain"] is True   # all are abstention cases

    def test_e2e_golden_valid(self):
        path = Path("data/golden_sets/e2e.jsonl")
        recs = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        for r in recs:
            assert "reference_points" in r
            assert "query" in r

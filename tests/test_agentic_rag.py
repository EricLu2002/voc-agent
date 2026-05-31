"""Agentic RAG tests — MMR rerank, retrieval assessment, strategy planning."""

from __future__ import annotations

import pytest

from voc_agent.workers.rerank import mmr_rerank, _cosine, _char_ngrams
from voc_agent.workers.retrieval_assess import assess_retrieval, MIN_REVIEWS
from voc_agent.workers.retriever import RetrieverWorker


class TestMMR:
    def test_empty(self):
        assert mmr_rerank("q", []) == []

    def test_dedups_near_duplicates_first(self):
        # 3 near-identical + 1 distinct; with diversity, distinct should rank high
        cands = [
            {"review_id": "1", "comment": "房间很干净卫生好"},
            {"review_id": "2", "comment": "房间很干净卫生好"},
            {"review_id": "3", "comment": "房间很干净卫生好"},
            {"review_id": "4", "comment": "前台服务态度差极了"},
        ]
        out = mmr_rerank("酒店", cands, k=2, lambda_=0.5)
        ids = [c["review_id"] for c in out]
        # The distinct review (4) should be selected alongside one of the dupes
        assert "4" in ids

    def test_respects_k(self):
        cands = [{"review_id": str(i), "comment": f"评论{i}内容各不相同"} for i in range(10)]
        out = mmr_rerank("q", cands, k=3)
        assert len(out) == 3

    def test_cosine_identical(self):
        a = _char_ngrams("完全一样的文本")
        assert _cosine(a, a) == pytest.approx(1.0)

    def test_cosine_disjoint(self):
        assert _cosine(_char_ngrams("abc"), _char_ngrams("xyz")) == 0.0


class TestAssessment:
    def test_insufficient_when_too_few(self):
        reviews = [{"review_id": str(i)} for i in range(2)]
        v = assess_retrieval("卫生问题", reviews, [], "卫生")
        assert not v.sufficient
        assert any("不足" in r for r in v.reasons)

    def test_sufficient_with_coverage(self):
        reviews = [{"review_id": str(i)} for i in range(8)]
        absa = [{"review_id": str(i), "aspect": "卫生", "sentiment": -1} for i in range(5)]
        v = assess_retrieval("卫生问题", reviews, absa, "卫生")
        assert v.sufficient
        assert v.focus_mentions == 5
        assert v.focus_negatives == 5

    def test_wants_negative_but_none(self):
        reviews = [{"review_id": str(i)} for i in range(8)]
        # focus mentioned but all positive, query wants problems
        absa = [{"review_id": str(i), "aspect": "服务", "sentiment": 1} for i in range(5)]
        v = assess_retrieval("服务有什么问题", reviews, absa, "服务")
        assert v.wants_negative
        assert not v.sufficient

    def test_no_focus_just_count(self):
        reviews = [{"review_id": str(i)} for i in range(MIN_REVIEWS)]
        v = assess_retrieval("综合评价", reviews, [], None)
        assert v.sufficient


class TestStrategyPlanning:
    def test_escalation_order(self):
        w = RetrieverWorker()
        strats = w._plan_strategies()
        assert strats[0] == "keyword"   # cheapest first
        assert "vector" in strats        # semantic fallback present

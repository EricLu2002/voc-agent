"""Tests for ABSA-signal injection into the analyst (pure helpers + MCP tool)."""

from __future__ import annotations

from pathlib import Path
import pytest

from voc_agent.workers.analyst import _summarize_absa, _neg_aspect_map, _format_reviews

DB_EXISTS = Path("data/voc.duckdb").exists()


class TestSummarizeABSA:
    def test_empty(self):
        assert _summarize_absa([]) == ""

    def test_aggregates_and_sorts_by_neg(self):
        rows = [
            {"review_id": "a", "aspect": "卫生", "sentiment": -1},
            {"review_id": "b", "aspect": "卫生", "sentiment": -1},
            {"review_id": "c", "aspect": "卫生", "sentiment": 1},
            {"review_id": "d", "aspect": "服务", "sentiment": 1},
        ]
        out = _summarize_absa(rows)
        # 卫生 has more negatives → should appear before 服务
        assert out.index("卫生") < out.index("服务")
        assert "负2" in out  # 卫生 neg count
        assert "负面率" in out

    def test_focus_marker(self):
        rows = [{"review_id": "a", "aspect": "噪音", "sentiment": -1}]
        out = _summarize_absa(rows, focus="噪音")
        assert "关注维度" in out


class TestNegAspectMap:
    def test_only_negatives(self):
        rows = [
            {"review_id": "r1", "aspect": "卫生", "sentiment": -1},
            {"review_id": "r1", "aspect": "服务", "sentiment": 1},
            {"review_id": "r2", "aspect": "噪音", "sentiment": -1},
        ]
        m = _neg_aspect_map(rows)
        assert m["r1"] == ["卫生"]
        assert m["r2"] == ["噪音"]


class TestFormatReviews:
    def test_annotates_negative_aspects(self):
        reviews = [{"review_id": "r1", "comment": "房间脏", "score": 1.0}]
        out = _format_reviews(reviews, {"r1": ["卫生"]})
        assert "[负面:卫生]" in out

    def test_no_annotation_without_negmap(self):
        reviews = [{"review_id": "r1", "comment": "很好", "score": 5.0}]
        out = _format_reviews(reviews)
        assert "[负面" not in out


@pytest.mark.skipif(not DB_EXISTS, reason="DB required")
class TestGetReviewAspectsTool:
    def test_lookup_real_review_ids(self):
        import duckdb
        from voc_agent.mcp.server import handle_get_review_aspects
        conn = duckdb.connect("data/voc.duckdb", read_only=True)
        ids = [r[0] for r in conn.execute(
            "SELECT DISTINCT review_id FROM absa_labels LIMIT 5").fetchall()]
        conn.close()
        rows = handle_get_review_aspects({"review_ids": ids})
        assert isinstance(rows, list)
        assert len(rows) > 0
        assert {"review_id", "aspect", "sentiment"} <= set(rows[0].keys())

    def test_empty_ids(self):
        from voc_agent.mcp.server import handle_get_review_aspects
        assert handle_get_review_aspects({"review_ids": []}) == []

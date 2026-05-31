"""Smoke tests for MCP server tools (requires DB to be set up)."""

from __future__ import annotations

import os
import pytest
from pathlib import Path

pytestmark = pytest.mark.asyncio

DB_EXISTS = Path("data/voc.duckdb").exists()


@pytest.mark.skipif(not DB_EXISTS, reason="DB not set up, run scripts/setup_data.py first")
class TestMCPTools:
    async def test_query_reviews_by_hotel(self):
        from voc_agent.mcp.server import handle_query_reviews
        results = handle_query_reviews({"hotel_id": "1286148", "limit": 5})
        assert isinstance(results, list)
        assert len(results) <= 5
        if results:
            assert "review_id" in results[0]
            assert "comment" in results[0]

    async def test_query_reviews_by_aspect(self):
        from voc_agent.mcp.server import handle_query_reviews
        results = handle_query_reviews({"aspect": "卫生", "sentiment": "negative", "limit": 10})
        assert isinstance(results, list)

    async def test_query_hotel_attrs(self):
        from voc_agent.mcp.server import handle_query_hotel_attrs
        results = handle_query_hotel_attrs({"hotel_id": "1286148"})
        assert isinstance(results, list)
        if results:
            assert "hotel_name" in results[0]
            assert "avg_score" in results[0]

    async def test_get_aspect_timeseries(self):
        from voc_agent.mcp.server import handle_get_aspect_timeseries
        results = handle_get_aspect_timeseries({"aspect": "卫生"})
        assert isinstance(results, list)
        if results:
            assert "month" in results[0]
            assert "avg_sentiment" in results[0]   # real model or score proxy
            assert "review_count" in results[0]
            assert "source" in results[0]          # "absa_model" or "score_proxy"

    async def test_get_anomalies(self):
        from voc_agent.mcp.server import handle_get_anomalies
        results = handle_get_anomalies({"scope": "all", "top_n": 5})
        assert isinstance(results, list)

    async def test_lookup_business_kb_stub(self):
        from voc_agent.mcp.server import handle_lookup_business_kb
        results = handle_lookup_business_kb({"query": "退房政策"})
        assert results == []

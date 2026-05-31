"""Integration tests for the FastAPI app endpoints."""

from __future__ import annotations

import json
import pytest
from httpx import AsyncClient, ASGITransport

pytestmark = pytest.mark.asyncio


@pytest.fixture
async def client():
    import os
    os.environ.setdefault("VOC_CONFIG", "config/default.yaml")
    from voc_agent.api.app import app
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c


async def test_health(client):
    resp = await client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


async def test_conversation_empty(client):
    resp = await client.get("/conversations/nonexistent-id")
    assert resp.status_code == 200
    data = resp.json()
    assert data["turns"] == []

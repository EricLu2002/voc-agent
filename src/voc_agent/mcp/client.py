"""
MCP Client — calls the MCP server tools from within workers.
Supports both stdio transport (local process) and HTTP/SSE transport.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
from pathlib import Path
from typing import Any


class MCPClient:
    """
    Thin async wrapper around MCP tool calls.

    For M0 we use a direct DuckDB call path as a fallback when the MCP
    server process is not running, so development works without a separate
    server process.
    """

    def __init__(self, use_direct: bool = True):
        # use_direct=True: call handlers directly (no subprocess needed for dev)
        self._use_direct = use_direct
        self._direct_handlers: dict | None = None

    def _ensure_handlers(self):
        if self._direct_handlers is None:
            from voc_agent.mcp.server import HANDLERS
            self._direct_handlers = HANDLERS

    async def call(self, tool: str, args: dict | None = None) -> Any:
        """Call a tool and return the parsed result."""
        if self._use_direct:
            return await self._call_direct(tool, args or {})
        raise NotImplementedError("Subprocess / HTTP transport not yet implemented.")

    async def _call_direct(self, tool: str, args: dict) -> Any:
        self._ensure_handlers()
        handler = self._direct_handlers.get(tool)  # type: ignore[index]
        if handler is None:
            raise ValueError(f"Unknown MCP tool: {tool}")
        # Handlers are sync; run in thread pool to keep asyncio happy
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(None, handler, args)
        return result

    # Convenience wrappers

    async def query_reviews(self, **filters) -> list[dict]:
        return await self.call("query_reviews", filters)

    async def query_hotel_attrs(self, **kwargs) -> list[dict]:
        return await self.call("query_hotel_attrs", kwargs)

    async def get_aspect_timeseries(self, aspect: str, hotel_id: str | None = None,
                                    granularity: str = "month") -> list[dict]:
        args: dict = {"aspect": aspect, "granularity": granularity}
        if hotel_id:
            args["hotel_id"] = hotel_id
        return await self.call("get_aspect_timeseries", args)

    async def get_anomalies(self, scope: str = "all", top_n: int = 10) -> list[dict]:
        return await self.call("get_anomalies", {"scope": scope, "top_n": top_n})

    async def lookup_business_kb(self, query: str) -> list[dict]:
        return await self.call("lookup_business_kb", {"query": query})

    async def get_review_aspects(self, review_ids: list[str]) -> list[dict]:
        return await self.call("get_review_aspects", {"review_ids": review_ids})

    async def search_reviews_semantic(self, query: str, hotel_id: str | None = None,
                                      limit: int = 30) -> list[dict]:
        args: dict = {"query": query, "limit": limit}
        if hotel_id:
            args["hotel_id"] = hotel_id
        return await self.call("search_reviews_semantic", args)


# Singleton for reuse across workers
_client: MCPClient | None = None


def get_mcp_client() -> MCPClient:
    global _client
    if _client is None:
        _client = MCPClient(use_direct=True)
    return _client

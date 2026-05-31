"""SSE streaming helpers."""

from __future__ import annotations

import json
from typing import AsyncGenerator

from sse_starlette.sse import EventSourceResponse


def make_sse_response(generator: AsyncGenerator) -> EventSourceResponse:
    return EventSourceResponse(generator)


async def sse_wrap(pipeline_gen: AsyncGenerator[dict, None]) -> AsyncGenerator[str, None]:
    """Convert pipeline dict events → SSE data strings."""
    async for event in pipeline_gen:
        yield json.dumps(event, ensure_ascii=False)

"""
Mock Backend — returns canned responses for all API endpoints.
Teammates can develop frontend/dashboard against this without needing
the real backend running.

Run: python -m mock_backend.main
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from sse_starlette.sse import EventSourceResponse

from mock_backend.canned_responses import (
    ANALYZE_SSE_EVENTS,
    ANOMALIES_RESPONSE,
    HEALTH_RESPONSE,
    HOTELS_RESPONSE,
    TIMESERIES_RESPONSE,
)

app = FastAPI(title="VOC Agent Mock Backend", version="0.1.0-mock")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Static files (dashboard) ──────────────────────────────────────────────────
_static_dir = Path(__file__).parents[1] / "static"
if _static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(_static_dir)), name="static")


@app.get("/dashboard")
async def dashboard():
    return RedirectResponse(url="/static/dashboard.html")


@app.get("/health")
async def health():
    return HEALTH_RESPONSE


@app.post("/analyze")
async def analyze(request: dict):
    async def event_gen() -> AsyncGenerator[str, None]:
        for event in ANALYZE_SSE_EVENTS:
            await asyncio.sleep(0.2)   # simulate streaming delay
            yield json.dumps(event, ensure_ascii=False)

    return EventSourceResponse(event_gen())


@app.get("/conversations/{conversation_id}")
async def get_conversation(conversation_id: str):
    return {
        "conversation_id": conversation_id,
        "turns": [
            {"role": "user",      "content": "北京索菲特大酒店的卫生问题有哪些？"},
            {"role": "assistant", "content": ANALYZE_SSE_EVENTS[-1]["report"]["summary"]},
        ],
    }


@app.get("/aspects/timeseries")
async def aspects_timeseries(
    hotel_id: str | None = None,
    aspect: str = "卫生",
    granularity: str = "month",
):
    return TIMESERIES_RESPONSE


@app.get("/anomalies")
async def anomalies(scope: str = "all", top_n: int = 10):
    return ANOMALIES_RESPONSE


@app.get("/hotels")
async def hotels(hotel_name: str | None = None, hotel_id: str | None = None):
    return HOTELS_RESPONSE


def main():
    import uvicorn
    uvicorn.run("mock_backend.main:app", host="0.0.0.0", port=8002, reload=True)


if __name__ == "__main__":
    main()

"""
FastAPI application — main entry point.

Endpoints:
  POST /analyze         SSE stream
  GET  /conversations/{id}
  GET  /aspects/timeseries
  GET  /anomalies
  POST /data/upload
  GET  /health
  GET  /dashboard        看板页面
"""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import Any

import yaml
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from sse_starlette.sse import EventSourceResponse

from voc_agent.api.schemas import (
    AnalyzeRequest,
    AnomalyEvent,
    AspectTimePoint,
    ConversationHistory,
    DataUploadResponse,
    HotelAttrs,
)
from voc_agent.api.sse import sse_wrap
from voc_agent.mcp.client import get_mcp_client
from voc_agent.orchestrator import run_pipeline
from voc_agent.orchestrator.state import AgentState, Turn
from voc_agent.workers import build_worker_registry

# ── Config ────────────────────────────────────────────────────────────────────

def _load_config() -> dict:
    cfg_path = os.environ.get("VOC_CONFIG", "config/default.yaml")
    with open(cfg_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


_config: dict | None = None
_worker_registry: dict | None = None


def get_config() -> dict:
    global _config
    if _config is None:
        _config = _load_config()
    return _config


def get_workers() -> dict:
    global _worker_registry
    if _worker_registry is None:
        _worker_registry = build_worker_registry()
    return _worker_registry


# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="VOC Agent API",
    version="0.1.0",
    description="酒店 VOC 智能分析 Multi-Agent System",
)

cfg_for_cors = {}
try:
    cfg_for_cors = _load_config()
except Exception:
    pass

app.add_middleware(
    CORSMiddleware,
    allow_origins=cfg_for_cors.get("api", {}).get("cors_origins", ["*"]),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Static files (dashboard) ──────────────────────────────────────────────────
_static_dir = Path(__file__).parents[3] / "static"
if _static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(_static_dir)), name="static")


@app.get("/")
async def root():
    """Redirect to the main chat page."""
    return RedirectResponse(url="/static/index.html")


@app.get("/dashboard")
async def dashboard():
    """Redirect to the dashboard page."""
    return RedirectResponse(url="/static/dashboard.html")


# In-memory conversation store (replace with Redis / KV in production)
_conversations: dict[str, list[dict]] = {}


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "ok", "version": "0.1.0"}


@app.post("/analyze")
async def analyze(request: AnalyzeRequest):
    """
    Main analysis endpoint.
    Returns an SSE stream with events:
      routing | plan | worker_start | worker_result | tool_call | final
    """
    cfg = get_config()
    workers = get_workers()

    # Rebuild conversation history for this session
    history_raw = _conversations.get(request.conversation_id, [])
    turns = [Turn(role=t["role"], content=t["content"]) for t in history_raw]

    state = AgentState(
        query=request.query,
        conversation_id=request.conversation_id,
        turn_history=turns,
        data_ref=request.data_ref,
    )

    async def event_generator():
        try:
            async for event in run_pipeline(state, workers, cfg):
                yield json.dumps(event, ensure_ascii=False)
        except Exception as e:
            yield json.dumps({"type": "error", "message": str(e)}, ensure_ascii=False)
        finally:
            # Persist turn
            _conversations.setdefault(request.conversation_id, [])
            _conversations[request.conversation_id].append(
                {"role": "user", "content": request.query}
            )
            if state.final_report:
                _conversations[request.conversation_id].append(
                    {"role": "assistant", "content": state.final_report.summary}
                )

    return EventSourceResponse(event_generator())


@app.get("/conversations/{conversation_id}", response_model=ConversationHistory)
async def get_conversation(conversation_id: str):
    turns = _conversations.get(conversation_id, [])
    return ConversationHistory(conversation_id=conversation_id, turns=turns)


@app.get("/aspects/timeseries")
async def aspects_timeseries(
    hotel_id: str | None = None,
    aspect: str = "服务",
    granularity: str = "month",
):
    """Returns aspect sentiment timeseries for the dashboard."""
    client = get_mcp_client()
    data = await client.get_aspect_timeseries(
        aspect=aspect, hotel_id=hotel_id, granularity=granularity
    )
    return {"aspect": aspect, "hotel_id": hotel_id, "series": data}


@app.get("/anomalies")
async def anomalies(scope: str = "all", top_n: int = 10):
    """Returns anomaly events for the dashboard."""
    client = get_mcp_client()
    data = await client.get_anomalies(scope=scope, top_n=top_n)
    return {"anomalies": data}


@app.get("/hotels")
async def hotels(hotel_name: str | None = None, hotel_id: str | None = None):
    """Search hotels by name or ID."""
    client = get_mcp_client()
    kwargs: dict[str, Any] = {}
    if hotel_name:
        kwargs["hotel_name"] = hotel_name
    if hotel_id:
        kwargs["hotel_id"] = hotel_id
    data = await client.query_hotel_attrs(**kwargs)
    return {"hotels": data}


@app.post("/data/upload", response_model=DataUploadResponse)
async def upload_data(file: UploadFile = File(...)):
    """Accept a CSV file and register it as a temporary data source."""
    import tempfile
    import duckdb

    suffix = Path(file.filename or "upload.csv").suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    conn = duckdb.connect()
    try:
        cur = conn.execute(f"SELECT * FROM read_csv_auto('{tmp_path}') LIMIT 1")
        cols = [d[0] for d in cur.description]
        count = conn.execute(
            f"SELECT COUNT(*) FROM read_csv_auto('{tmp_path}')"
        ).fetchone()[0]
    finally:
        conn.close()

    data_ref = f"tmp:{tmp_path}"
    return DataUploadResponse(data_ref=data_ref, row_count=count, columns=cols)


def main():
    import uvicorn
    cfg = get_config()
    api_cfg = cfg.get("api", {})
    uvicorn.run(
        "voc_agent.api.app:app",
        host=api_cfg.get("host", "0.0.0.0"),
        port=api_cfg.get("port", 8000),
        reload=True,
    )


if __name__ == "__main__":
    main()

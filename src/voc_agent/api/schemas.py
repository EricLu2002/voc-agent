"""
FROZEN API Schemas — 前后端契约，不得随意更改字段名/类型。
加字段可以，改/删字段须同步通知组员更新前端。
"""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


# ──────────────────────────────────────────────
# Core Domain Objects
# ──────────────────────────────────────────────

class Evidence(BaseModel):
    review_id: str
    span: tuple[int, int] | None = None   # char offsets in the original comment
    quote: str
    hotel_id: str | None = None
    hotel_name: str | None = None
    score: float | None = None
    publish_date: str | None = None


class Conclusion(BaseModel):
    text: str
    evidence: list[Evidence]
    confidence: float = Field(ge=0.0, le=1.0)
    abstained: bool = False
    abstain_reason: str | None = None


class Report(BaseModel):
    summary: str
    conclusions: list[Conclusion]
    charts: list[dict] | None = None
    query: str
    conversation_id: str


class TraceEvent(BaseModel):
    """Training-ready trace record. Every LLM call must produce one."""
    ts: float                            # unix timestamp
    node: str                            # orchestrator node name
    type: str                            # "llm_call"|"tool_call"|"worker_start"|"worker_result"|...
    model: str | None = None
    input: Any = None
    output: Any = None
    latency_ms: float = 0.0
    tokens: int | None = None
    metadata: dict = Field(default_factory=dict)


# ──────────────────────────────────────────────
# SSE Stream Event Types
# ──────────────────────────────────────────────

class RoutingEvent(BaseModel):
    type: Literal["routing"] = "routing"
    intent: str
    reason: str = ""


class PlanEvent(BaseModel):
    type: Literal["plan"] = "plan"
    tasks: list[dict]


class WorkerStartEvent(BaseModel):
    type: Literal["worker_start"] = "worker_start"
    worker: str
    task_id: str


class WorkerResultEvent(BaseModel):
    type: Literal["worker_result"] = "worker_result"
    worker: str
    task_id: str
    success: bool
    summary: str = ""


class ToolCallEvent(BaseModel):
    type: Literal["tool_call"] = "tool_call"
    tool: str
    args: dict


class TokenEvent(BaseModel):
    type: Literal["token"] = "token"
    text: str


class ErrorEvent(BaseModel):
    type: Literal["error"] = "error"
    message: str
    node: str = ""


class FinalEvent(BaseModel):
    type: Literal["final"] = "final"
    report: Report
    trace: list[TraceEvent]


# ──────────────────────────────────────────────
# API Request/Response Schemas
# ──────────────────────────────────────────────

class AnalyzeRequest(BaseModel):
    query: str
    conversation_id: str
    data_ref: str | None = None          # bring-your-own-data handle


class ConversationHistory(BaseModel):
    conversation_id: str
    turns: list[dict]


class DataUploadResponse(BaseModel):
    data_ref: str
    row_count: int
    columns: list[str]


# ──────────────────────────────────────────────
# MCP Tool Return Types (used by server + client)
# ──────────────────────────────────────────────

class Review(BaseModel):
    review_id: str
    hotel_id: str
    hotel_name: str
    comment: str
    score: float
    publish_date: str
    stay_date: str | None = None
    travel_type: str | None = None
    room_type: str | None = None
    publish_location: str | None = None
    useful_count: int = 0


class HotelAttrs(BaseModel):
    hotel_id: str
    hotel_name: str
    review_count: int
    avg_score: float
    score_distribution: dict[str, int] = Field(default_factory=dict)


class AspectTimePoint(BaseModel):
    date: str
    avg_sentiment: float            # -1 to 1
    review_count: int
    aspect: str


class AnomalyEvent(BaseModel):
    hotel_id: str
    hotel_name: str
    aspect: str
    date: str
    score_drop: float
    review_count: int
    sample_comments: list[str]

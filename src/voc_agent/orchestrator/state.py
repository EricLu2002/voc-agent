"""Agent state dataclasses — the single source of truth flowing through the pipeline."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Literal


Intent = Literal["simple", "complex", "out_of_scope", "clarify"]


@dataclass
class Turn:
    role: Literal["user", "assistant"]
    content: str
    ts: float = field(default_factory=time.time)


@dataclass
class SubTask:
    id: str
    worker: str                          # "retriever" | "absa" | "calculator" | "analyst"
    description: str
    params: dict = field(default_factory=dict)
    depends_on: list[str] = field(default_factory=list)


@dataclass
class WorkerResult:
    task_id: str
    worker: str
    success: bool
    data: Any = None                     # raw output (list[Review], DataFrame summary, etc.)
    evidence: list[dict] = field(default_factory=list)
    error: str | None = None
    latency_ms: float = 0.0


@dataclass
class Evidence:
    review_id: str
    quote: str
    hotel_id: str | None = None
    hotel_name: str | None = None
    score: float | None = None
    publish_date: str | None = None
    span: tuple[int, int] | None = None


@dataclass
class TraceEvent:
    ts: float
    node: str
    type: str
    model: str | None = None
    input: Any = None
    output: Any = None
    latency_ms: float = 0.0
    tokens: int | None = None
    metadata: dict = field(default_factory=dict)


@dataclass
class AgentState:
    query: str
    conversation_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    turn_history: list[Turn] = field(default_factory=list)
    user_profile: dict = field(default_factory=dict)
    data_ref: str | None = None

    # Pipeline stages
    intent: Intent | None = None
    intent_reason: str = ""
    data_profile: dict | None = None     # from research() node
    plan: list[SubTask] | None = None
    worker_results: dict[str, WorkerResult] = field(default_factory=dict)
    evidence: list[Evidence] = field(default_factory=list)
    final_report: Any | None = None      # Report schema object
    abstained: bool = False

    # Tracing (training-ready)
    trace: list[TraceEvent] = field(default_factory=list)

    def add_trace(self, **kwargs) -> None:
        self.trace.append(TraceEvent(ts=time.time(), **kwargs))

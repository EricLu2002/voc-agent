"""Worker protocol and base class."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from voc_agent.orchestrator.state import SubTask, WorkerResult


@runtime_checkable
class Worker(Protocol):
    name: str

    async def run(
        self,
        task: SubTask,
        ctx: dict,
        config: dict | None,
    ) -> WorkerResult: ...

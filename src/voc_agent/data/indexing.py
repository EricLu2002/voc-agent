"""
Vector indexing utilities (M1 feature).
For M0 only DuckDB FTS/LIKE is used; this module is a stub.
"""

from __future__ import annotations

from pathlib import Path


class VectorIndex:
    """Placeholder for M1 FAISS + sentence-transformer index."""

    def __init__(self, index_path: Path):
        self.index_path = index_path
        self._ready = False

    def is_ready(self) -> bool:
        return self._ready

    def build(self, texts: list[str], ids: list[str]) -> None:
        raise NotImplementedError("Vector index is an M1 feature. Use DuckDB FTS for M0.")

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        raise NotImplementedError("Vector index is an M1 feature.")

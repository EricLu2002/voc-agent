"""
Vector store — FAISS index over review embeddings (PDF 方向8).

Built offline by scripts/build_vector_index.py (server GPU). At query time we
encode the query with the same embedding model (bge-small-zh, CPU-ok) and do
a cosine/IP search. Degrades gracefully (returns []) if the index is absent.

Files (under data/vector_index/):
  reviews.faiss   — FAISS IndexFlatIP over L2-normalised embeddings
  ids.npy         — review_id for each row (aligned with the index)
  meta.json       — {model, dim, count}
"""

from __future__ import annotations

import json
import os
from pathlib import Path

INDEX_DIR   = Path("data/vector_index")
# Override with local path via EMBED_MODEL when HF is unreachable (e.g. scp'd model)
EMBED_MODEL = os.environ.get("EMBED_MODEL", "BAAI/bge-small-zh-v1.5")  # 512-dim 中文


class VectorStore:
    """Lazy-loading singleton-friendly FAISS vector store."""

    def __init__(self, index_dir: Path | str = INDEX_DIR,
                 model_name: str | None = None):
        self.index_dir = Path(index_dir)
        self.model_name = model_name or EMBED_MODEL
        self._index = None
        self._ids = None
        self._encoder = None
        self._ready = False
        self._available = (self.index_dir / "reviews.faiss").exists()

    def available(self) -> bool:
        return self._available

    def _load(self) -> None:
        import faiss
        import numpy as np
        from sentence_transformers import SentenceTransformer

        self._index = faiss.read_index(str(self.index_dir / "reviews.faiss"))
        self._ids = np.load(self.index_dir / "ids.npy", allow_pickle=True)
        self._encoder = SentenceTransformer(self.model_name)
        self._ready = True

    def search(self, query: str, k: int = 30) -> list[tuple[str, float]]:
        """Return [(review_id, score)] for the top-k semantically similar reviews."""
        if not self._available:
            return []
        if not self._ready:
            self._load()
        import numpy as np

        # bge models recommend a query instruction prefix for retrieval
        q = "为这个句子生成表示以用于检索相关文章：" + query
        emb = self._encoder.encode([q], normalize_embeddings=True)
        emb = np.asarray(emb, dtype="float32")
        scores, idxs = self._index.search(emb, k)
        out = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx < 0:
                continue
            out.append((str(self._ids[idx]), float(score)))
        return out


_store: VectorStore | None = None


def get_vector_store() -> VectorStore:
    global _store
    if _store is None:
        _store = VectorStore()
    return _store

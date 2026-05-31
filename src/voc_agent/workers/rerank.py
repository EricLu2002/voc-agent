"""
Rerankers for the retrieval layer (PDF 方向15: 多样性重排).

MMR (Maximal Marginal Relevance): balances relevance to the query against
diversity among selected results — avoids returning 20 near-duplicate reviews.
"""

from __future__ import annotations

import math
import re
from collections import Counter


def _char_ngrams(text: str, n: int = 2) -> Counter:
    """Character n-gram bag for lightweight Chinese text similarity (no embeddings)."""
    text = re.sub(r"\s+", "", text or "")
    if len(text) < n:
        return Counter([text]) if text else Counter()
    return Counter(text[i:i + n] for i in range(len(text) - n + 1))


def _cosine(a: Counter, b: Counter) -> float:
    if not a or not b:
        return 0.0
    common = set(a) & set(b)
    dot = sum(a[t] * b[t] for t in common)
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


def mmr_rerank(
    query: str,
    candidates: list[dict],
    k: int = 20,
    lambda_: float = 0.7,
    text_key: str = "comment",
    base_scores: list[float] | None = None,
) -> list[dict]:
    """
    Maximal Marginal Relevance reranking.

    Selects k items maximising:  λ·rel(q, d) − (1−λ)·max_sim(d, selected)

    Relevance uses base_scores if given (e.g. vector/BM25 scores), else a
    char-ngram cosine to the query (text-only fallback).
    Diversity uses char-ngram cosine between candidates.
    """
    if not candidates:
        return []
    if len(candidates) <= k:
        # still reorder for diversity, but no need to drop
        pass

    cand_grams = [_char_ngrams(c.get(text_key, "")) for c in candidates]
    q_grams = _char_ngrams(query)

    if base_scores is not None:
        rel = list(base_scores)
        # normalise to [0,1]
        lo, hi = min(rel), max(rel)
        rel = [(r - lo) / (hi - lo) if hi > lo else 1.0 for r in rel]
    else:
        rel = [_cosine(q_grams, g) for g in cand_grams]

    selected: list[int] = []
    remaining = set(range(len(candidates)))

    while remaining and len(selected) < k:
        best_idx, best_score = None, -1e9
        for i in remaining:
            if selected:
                max_sim = max(_cosine(cand_grams[i], cand_grams[j]) for j in selected)
            else:
                max_sim = 0.0
            score = lambda_ * rel[i] - (1 - lambda_) * max_sim
            if score > best_score:
                best_score, best_idx = score, i
        selected.append(best_idx)
        remaining.discard(best_idx)

    return [candidates[i] for i in selected]

"""
Retrieval self-assessment — the "evaluate retrieval result" step of Agentic RAG
(PDF 方向18). Decides whether the current retrieval is sufficient or the agent
should adjust strategy and retrieve again.

Pure-ish: takes the retrieved reviews + (optional) their ABSA labels and the
query intent, returns a structured verdict. No LLM call (cheap gate).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

# Heuristic: does the query ask about problems/negatives?
_NEG_CUES = ["问题", "差评", "投诉", "不好", "差", "吐槽", "缺点", "负面", "脏", "吵"]
MIN_REVIEWS = 5            # below this → insufficient
MIN_FOCUS_COVERAGE = 3     # need ≥ this many reviews mentioning the focus aspect


@dataclass
class RetrievalVerdict:
    sufficient: bool
    n_reviews: int
    reasons: list[str] = field(default_factory=list)
    focus_aspect: str | None = None
    focus_mentions: int = 0
    focus_negatives: int = 0
    wants_negative: bool = False


def assess_retrieval(
    query: str,
    reviews: list[dict],
    absa_rows: list[dict] | None = None,
    focus_aspect: str | None = None,
) -> RetrievalVerdict:
    """
    absa_rows: [{review_id, aspect, sentiment}] for the retrieved reviews (optional).
    """
    n = len(reviews)
    wants_neg = any(cue in query for cue in _NEG_CUES)
    reasons: list[str] = []

    # Build per-aspect tally from ABSA labels
    aspect_count: dict[str, int] = defaultdict(int)
    aspect_neg: dict[str, int] = defaultdict(int)
    for r in (absa_rows or []):
        aspect_count[r.get("aspect", "")] += 1
        if r.get("sentiment") == -1:
            aspect_neg[r.get("aspect", "")] += 1

    focus_mentions = aspect_count.get(focus_aspect, 0) if focus_aspect else 0
    focus_negs = aspect_neg.get(focus_aspect, 0) if focus_aspect else 0

    sufficient = True
    if n < MIN_REVIEWS:
        sufficient = False
        reasons.append(f"评论数不足({n}<{MIN_REVIEWS})")

    if focus_aspect:
        if absa_rows is not None and focus_mentions < MIN_FOCUS_COVERAGE:
            sufficient = False
            reasons.append(f"关注维度'{focus_aspect}'覆盖不足({focus_mentions}条)")
        # If the query wants negatives on the focus aspect but we found none
        if wants_neg and absa_rows is not None and focus_negs == 0 and focus_mentions > 0:
            sufficient = False
            reasons.append(f"需要'{focus_aspect}'负面但检索结果中没有")

    if sufficient:
        reasons.append("检索充分")

    return RetrievalVerdict(
        sufficient=sufficient,
        n_reviews=n,
        reasons=reasons,
        focus_aspect=focus_aspect,
        focus_mentions=focus_mentions,
        focus_negatives=focus_negs,
        wants_negative=wants_neg,
    )

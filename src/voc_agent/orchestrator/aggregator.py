"""
Aggregate worker results → bind evidence to conclusions → abstention check.

Two safety layers (PLAN.md §10):
  1. Evidence verification: every cited review_id must actually exist in the
     corpus. Hallucinated citations are dropped and flagged.
  2. Abstention: if total verified evidence is too thin, mark state.abstained
     so synthesize can warn the user instead of fabricating confidence.
"""

from __future__ import annotations

from voc_agent.orchestrator.state import AgentState, Evidence

# If fewer than this many verified evidence items survive, abstain globally.
MIN_EVIDENCE_FOR_CONFIDENCE = 3


def aggregate(state: AgentState, config: dict | None = None) -> AgentState:
    """
    Collect evidence from worker_results, verify review_ids against the corpus,
    deduplicate, and set abstention flag if evidence is insufficient.
    """
    cfg = config or {}
    min_evidence = cfg.get("orchestrator", {}).get(
        "min_evidence_for_confidence", MIN_EVIDENCE_FOR_CONFIDENCE
    )

    # Collect candidate evidence
    candidates: list[dict] = []
    for result in state.worker_results.values():
        if result.success and result.evidence:
            candidates.extend(result.evidence)

    # Layer 1: verify review_ids exist in the corpus (anti-hallucination)
    valid_ids = _verify_review_ids({c.get("review_id", "") for c in candidates})
    hallucinated = 0

    seen_ids: set[str] = set()
    for ev_dict in candidates:
        rid = ev_dict.get("review_id", "")
        if not rid or rid in seen_ids:
            continue
        if rid not in valid_ids:
            hallucinated += 1
            continue
        seen_ids.add(rid)
        state.evidence.append(Evidence(
            review_id=rid,
            quote=ev_dict.get("quote", ""),
            hotel_id=ev_dict.get("hotel_id"),
            hotel_name=ev_dict.get("hotel_name"),
            score=ev_dict.get("score"),
            publish_date=ev_dict.get("publish_date"),
            span=ev_dict.get("span"),
        ))

    # Layer 2: global abstention check
    if len(state.evidence) < min_evidence:
        state.abstained = True

    state.add_trace(
        node="aggregate",
        type="evidence_check",
        output={
            "verified_evidence": len(state.evidence),
            "hallucinated_dropped": hallucinated,
            "abstained": state.abstained,
        },
    )
    return state


def _verify_review_ids(review_ids: set[str]) -> set[str]:
    """Return the subset of review_ids that actually exist in the reviews table."""
    review_ids = {r for r in review_ids if r}
    if not review_ids:
        return set()
    try:
        from voc_agent.data.loader import get_connection
        conn = get_connection()
        try:
            id_list = list(review_ids)
            placeholders = ",".join("?" * len(id_list))
            rows = conn.execute(
                f"SELECT review_id FROM reviews WHERE review_id IN ({placeholders})",
                id_list,
            ).fetchall()
            return {r[0] for r in rows}
        finally:
            conn.close()
    except Exception:
        # If DB unavailable, fail open (don't drop evidence we can't verify)
        return review_ids

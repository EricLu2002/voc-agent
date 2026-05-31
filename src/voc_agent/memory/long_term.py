"""
Long-term memory: user profile persistence (hotel preferences, focus aspects).
M0: JSON file store. M3: Redis / KV store.
"""

from __future__ import annotations

import json
from pathlib import Path


_STORE_DIR = Path("data/memory")


def load_profile(user_id: str) -> dict:
    path = _STORE_DIR / f"{user_id}.json"
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_profile(user_id: str, profile: dict) -> None:
    _STORE_DIR.mkdir(parents=True, exist_ok=True)
    path = _STORE_DIR / f"{user_id}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(profile, f, ensure_ascii=False, indent=2)


async def recall(state, config: dict | None = None):
    """
    Memory recall — load long-term profile and inject into state.user_profile
    before routing. Keyed by conversation_id (M3: per-user once auth lands).
    On-demand recall, not bulk dump (PLAN.md §3.5).
    """
    profile = load_profile(state.conversation_id)
    if profile:
        # Merge stored prefs into the live profile (live values win)
        merged = {**profile, **state.user_profile}
        state.user_profile = merged
        state.add_trace(node="memory_recall", type="recall",
                        output={"keys": list(profile.keys())})
    return state


async def extract_and_persist(state, config: dict | None = None) -> None:
    """
    Conversation-end extraction: pull stable preferences from this turn and
    persist to the long-term store. Candidate-zone approach (PLAN.md §3.5):
    we store lightweight, rule-derived facts (focus aspect, hotel scope) rather
    than running an extra LLM call per turn.
    """
    profile = load_profile(state.conversation_id)

    # Rule-derived: remember the focus aspect / hotel from the plan, if any
    if state.plan:
        for task in state.plan:
            if asp := task.params.get("focus_aspect"):
                profile.setdefault("recent_aspects", [])
                if asp not in profile["recent_aspects"]:
                    profile["recent_aspects"].append(asp)
            for key in ("hotel_id", "hotel_name"):
                if val := task.params.get(key):
                    profile[f"last_{key}"] = val

    if profile:
        save_profile(state.conversation_id, profile)

"""
Research node — only runs for complex queries.

Performs data profiling via MCP tools so the planner can make informed decisions
(which hotels exist, how many reviews, date range, available aspects, coverage).
Produces a `data_profile` artifact, NOT chit-chat (PLAN.md §3.1).
"""

from __future__ import annotations

import time

from voc_agent.mcp.client import get_mcp_client
from voc_agent.orchestrator.state import AgentState


async def research(state: AgentState, config: dict | None = None) -> AgentState:
    """
    Profile the data relevant to the query and write state.data_profile.
    Uses MCP tools (no LLM) to gather concrete facts.
    """
    t0 = time.time()
    client = get_mcp_client()
    profile: dict = {}

    # 1. Identify candidate hotels mentioned in the query (best-effort name match)
    #    The planner will use these to scope sub-tasks.
    try:
        # Sample hotels to give the planner a sense of scale
        hotels = await client.query_hotel_attrs()
        profile["sample_hotels"] = hotels[:10]
        profile["hotel_count_hint"] = len(hotels)
    except Exception as e:
        profile["hotels_error"] = str(e)

    # 2. Available aspects (fixed taxonomy from the ABSA model)
    from voc_agent.workers.absa_infer import ASPECTS
    profile["available_aspects"] = ASPECTS

    # 3. Anomaly snapshot — gives the planner hot leads for complex analysis
    try:
        anomalies = await client.get_anomalies(scope="all", top_n=5)
        profile["recent_anomalies"] = [
            {"hotel_name": a.get("hotel_name"), "aspect": a.get("aspect"),
             "date": a.get("date"), "z_score": a.get("z_score")}
            for a in anomalies
        ]
    except Exception as e:
        profile["anomalies_error"] = str(e)

    state.data_profile = profile
    state.add_trace(
        node="research",
        type="data_profiling",
        input=state.query,
        output={"aspects": len(profile.get("available_aspects", [])),
                "anomalies": len(profile.get("recent_anomalies", [])),
                "hotels": profile.get("hotel_count_hint", 0)},
        latency_ms=(time.time() - t0) * 1000,
    )
    return state

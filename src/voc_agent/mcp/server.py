"""
MCP Mock Server — DuckDB backend.
Exposes: query_reviews, query_hotel_attrs, get_aspect_timeseries,
         get_anomalies, lookup_business_kb

Run standalone:
    python -m voc_agent.mcp.server
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import duckdb

# Add project root to path when running as __main__
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parents[3]))

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import (
    CallToolResult,
    ListToolsResult,
    TextContent,
    Tool,
)

from voc_agent.mcp.tools import (
    ASPECT_KEYWORDS,
    GET_ANOMALIES_SCHEMA,
    GET_ASPECT_TIMESERIES_SCHEMA,
    GET_REVIEW_ASPECTS_SCHEMA,
    SEARCH_REVIEWS_SEMANTIC_SCHEMA,
    LOOKUP_BUSINESS_KB_SCHEMA,
    QUERY_HOTEL_ATTRS_SCHEMA,
    QUERY_REVIEWS_SCHEMA,
)


def _month_sql(col: str = "publish_date") -> str:
    """
    Normalise Chinese dates like '2025年3月15日' → sortable 'YYYY-MM' (e.g. 2025-03).
    Avoids the SUBSTR(1,7) bug where single/double-digit months sort incorrectly.
    Uses [0-9] (not \\d) to dodge Python string-escape issues.
    """
    return (f"(regexp_extract({col}, '([0-9]{{4}})年', 1) || '-' || "
            f"lpad(regexp_extract({col}, '年([0-9]+)月', 1), 2, '0'))")


def _get_conn() -> duckdb.DuckDBPyConnection:
    db_path = os.environ.get("VOC_DB_PATH", "data/voc.duckdb")
    if not Path(db_path).exists():
        raise RuntimeError(
            f"DB not found: {db_path}. Run: python scripts/setup_data.py"
        )
    return duckdb.connect(db_path, read_only=True)


def _build_review_query(filters: dict) -> tuple[str, list]:
    """Build a parameterised DuckDB query from filter dict."""
    conditions: list[str] = []
    params: list[Any] = []

    if hotel_id := filters.get("hotel_id"):
        conditions.append("hotel_id = ?")
        params.append(str(hotel_id))

    if hotel_name := filters.get("hotel_name"):
        conditions.append("hotel_name LIKE ?")
        params.append(f"%{hotel_name}%")

    if keyword := filters.get("keyword"):
        conditions.append("comment LIKE ?")
        params.append(f"%{keyword}%")

    # Aspect → keyword expansion
    if aspect := filters.get("aspect"):
        kws = ASPECT_KEYWORDS.get(aspect, [aspect])
        like_clauses = " OR ".join(["comment LIKE ?" for _ in kws])
        conditions.append(f"({like_clauses})")
        params.extend(f"%{kw}%" for kw in kws)

    # Sentiment → score proxy (M0 heuristic; M1 uses ABSA model)
    if sentiment := filters.get("sentiment"):
        if sentiment == "positive":
            conditions.append("score >= 4.0")
        elif sentiment == "negative":
            conditions.append("score <= 2.0")

    if score_min := filters.get("score_min"):
        conditions.append("score >= ?")
        params.append(float(score_min))

    if score_max := filters.get("score_max"):
        conditions.append("score <= ?")
        params.append(float(score_max))

    if travel_type := filters.get("travel_type"):
        conditions.append("travel_type LIKE ?")
        params.append(f"%{travel_type}%")

    where = "WHERE " + " AND ".join(conditions) if conditions else ""
    limit = min(int(filters.get("limit", 20)), 100)

    sql = f"""
        SELECT review_id, hotel_id, hotel_name, comment, score,
               publish_date, stay_date, travel_type, room_type,
               publish_location, useful_count
        FROM reviews
        {where}
        ORDER BY useful_count DESC, score DESC
        LIMIT {limit}
    """
    return sql, params


def _rows_to_reviews(rows, columns) -> list[dict]:
    result = []
    for row in rows:
        r = dict(zip(columns, row))
        r["score"] = float(r["score"]) if r["score"] is not None else None
        r["useful_count"] = int(r["useful_count"]) if r["useful_count"] is not None else 0
        result.append(r)
    return result


# ── Tool handlers ────────────────────────────────────────────────────────────

def handle_query_reviews(args: dict) -> list[dict]:
    conn = _get_conn()
    try:
        sql, params = _build_review_query(args)
        cur = conn.execute(sql, params)
        cols = [d[0] for d in cur.description]
        rows = cur.fetchall()
        return _rows_to_reviews(rows, cols)
    finally:
        conn.close()


def handle_query_hotel_attrs(args: dict) -> list[dict]:
    conn = _get_conn()
    try:
        conditions, params = [], []
        if hotel_id := args.get("hotel_id"):
            conditions.append("hotel_id = ?")
            params.append(str(hotel_id))
        if hotel_name := args.get("hotel_name"):
            conditions.append("hotel_name LIKE ?")
            params.append(f"%{hotel_name}%")

        where = "WHERE " + " AND ".join(conditions) if conditions else ""
        sql = f"""
            SELECT hotel_id, hotel_name, review_count, avg_score,
                   earliest_date, latest_date
            FROM hotel_stats
            {where}
            LIMIT 20
        """
        cur = conn.execute(sql, params)
        cols = [d[0] for d in cur.description]
        rows = cur.fetchall()
        result = []
        for row in rows:
            h = dict(zip(cols, row))
            h["avg_score"] = round(float(h["avg_score"]), 2) if h["avg_score"] else None
            result.append(h)
        return result
    finally:
        conn.close()


def handle_get_aspect_timeseries(args: dict) -> list[dict]:
    """
    Returns aspect sentiment timeseries.
    Uses absa_labels table (real model) when available; falls back to score proxy.
    """
    conn = _get_conn()
    try:
        aspect   = args["aspect"]
        hotel_id = args.get("hotel_id")

        # Check if real ABSA index exists
        tables = {t[0] for t in conn.execute("SHOW TABLES").fetchall()}
        use_absa = "absa_labels" in tables

        if use_absa:
            hotel_filter = ""
            params: list[Any] = [aspect]
            if hotel_id:
                hotel_filter = "AND hotel_id = ?"
                params.append(str(hotel_id))

            sql = f"""
                SELECT
                    {_month_sql()}                       AS month,
                    AVG(CAST(sentiment AS DOUBLE))       AS avg_sentiment_raw,
                    COUNT(*)                             AS review_count,
                    SUM(CASE WHEN sentiment= 1 THEN 1 ELSE 0 END) AS pos_count,
                    SUM(CASE WHEN sentiment=-1 THEN 1 ELSE 0 END) AS neg_count
                FROM absa_labels
                WHERE aspect = ? {hotel_filter}
                GROUP BY month
                ORDER BY month
            """
            cur = conn.execute(sql, params)
            rows = cur.fetchall()
            result = []
            for month, avg_sent, cnt, pos, neg in rows:
                result.append({
                    "month":         month,
                    "avg_sentiment": round(float(avg_sent), 3) if avg_sent else 0.0,
                    "review_count":  int(cnt),
                    "pos_count":     int(pos),
                    "neg_count":     int(neg),
                    "aspect":        aspect,
                    "source":        "absa_model",
                })
            return result

        # Fallback: keyword match + score proxy (M0 behaviour)
        kws = ASPECT_KEYWORDS.get(aspect, [aspect])
        like_clauses = " OR ".join(["comment LIKE ?" for _ in kws])
        params = [f"%{kw}%" for kw in kws]
        hotel_filter = ""
        if hotel_id:
            hotel_filter = "AND hotel_id = ?"
            params.append(str(hotel_id))

        sql = f"""
            SELECT {_month_sql()} AS month,
                   AVG(score) AS avg_score, COUNT(*) AS review_count
            FROM reviews
            WHERE ({like_clauses}) {hotel_filter}
            GROUP BY month ORDER BY month
        """
        rows = conn.execute(sql, params).fetchall()
        result = []
        for month, avg_score, cnt in rows:
            raw = float(avg_score) if avg_score else 3.0
            result.append({
                "month":         month,
                "avg_sentiment": round((raw - 3.0) / 2.0, 3),
                "review_count":  int(cnt),
                "aspect":        aspect,
                "source":        "score_proxy",
            })
        return result
    finally:
        conn.close()


def handle_get_anomalies(args: dict) -> list[dict]:
    """
    Detect sentiment anomalies using ABSA model data (if available).
    Algorithm: for each (hotel, aspect, month), compare avg_sentiment to
    the hotel-aspect historical mean; flag if drop > 2 std deviations.
    Falls back to score-based detection when absa_labels table is absent.
    """
    conn = _get_conn()
    try:
        scope = args.get("scope", "all")
        top_n = int(args.get("top_n", 10))

        tables = {t[0] for t in conn.execute("SHOW TABLES").fetchall()}

        # ── ABSA-based detection ──────────────────────────────────────────────
        if "absa_labels" in tables:
            hotel_filter = ""
            params: list[Any] = []
            if scope != "all":
                hotel_filter = "AND a.hotel_id = ?"
                params.append(str(scope))

            # Monthly avg sentiment per (hotel, aspect)
            monthly_sql = f"""
                SELECT a.hotel_id,
                       ANY_VALUE(r.hotel_name)       AS hotel_name,
                       a.aspect,
                       {_month_sql('a.publish_date')}  AS month,
                       AVG(CAST(a.sentiment AS DOUBLE)) AS avg_sent,
                       COUNT(*)                       AS cnt
                FROM absa_labels a
                JOIN reviews r ON r.review_id = a.review_id
                WHERE 1=1 {hotel_filter}
                GROUP BY a.hotel_id, a.aspect, month
                HAVING cnt >= 5
                ORDER BY a.hotel_id, a.aspect, month
            """
            rows = conn.execute(monthly_sql, params).fetchall()

            # Group by (hotel_id, aspect) and compute rolling stats
            from collections import defaultdict
            series: dict[tuple, list] = defaultdict(list)
            hotel_names: dict[str, str] = {}
            for hotel_id, hotel_name, aspect, month, avg_sent, cnt in rows:
                series[(hotel_id, aspect)].append((month, float(avg_sent), int(cnt)))
                hotel_names[hotel_id] = hotel_name or hotel_id

            # Detect drops: last month vs historical mean (exclude last 2 months)
            anomalies = []
            for (hotel_id, aspect), pts in series.items():
                if len(pts) < 4:
                    continue
                pts.sort(key=lambda x: x[0])
                historical = [p[1] for p in pts[:-2]]  # exclude last 2 months
                hist_mean = sum(historical) / len(historical)
                hist_std  = (sum((x - hist_mean)**2 for x in historical) / len(historical)) ** 0.5

                last_month, last_sent, last_cnt = pts[-1]
                if hist_std < 0.01:
                    continue  # no meaningful variance

                z_score = (last_sent - hist_mean) / hist_std
                if z_score < -2.0:  # 2 std below historical mean
                    anomalies.append({
                        "hotel_id":    hotel_id,
                        "hotel_name":  hotel_names[hotel_id],
                        "aspect":      aspect,
                        "date":        last_month,
                        "avg_sentiment": round(last_sent, 3),
                        "hist_mean":   round(hist_mean, 3),
                        "score_drop":  round(hist_mean - last_sent, 3),
                        "z_score":     round(z_score, 2),
                        "review_count": last_cnt,
                        "sample_comments": _get_sample_negatives(
                            conn, hotel_id, aspect, last_month),
                        "source": "absa_model",
                    })

            # Sort by z_score ascending (most anomalous first)
            anomalies.sort(key=lambda x: x["z_score"])
            return anomalies[:top_n]

        # ── Score-based fallback (M0) ─────────────────────────────────────────
        hotel_filter = ""
        params = []
        if scope != "all":
            hotel_filter = "AND hotel_id = ?"
            params.append(str(scope))

        sql = f"""
            SELECT hotel_id, ANY_VALUE(hotel_name) AS hotel_name,
                   AVG(score) AS avg_score, COUNT(*) AS review_count,
                   {_month_sql()} AS month
            FROM reviews
            WHERE score <= 2.0 {hotel_filter}
            GROUP BY hotel_id, month
            HAVING COUNT(*) >= 3
            ORDER BY avg_score ASC, review_count DESC
            LIMIT {top_n}
        """
        rows = conn.execute(sql, params).fetchall()
        result = []
        for hotel_id, hotel_name, avg_score, cnt, month in rows:
            result.append({
                "hotel_id":    hotel_id,
                "hotel_name":  hotel_name or hotel_id,
                "aspect":      "综合",
                "date":        month,
                "avg_sentiment": round((float(avg_score) - 3.0) / 2.0, 3),
                "score_drop":  round(5.0 - float(avg_score), 2),
                "review_count": int(cnt),
                "sample_comments": [],
                "source": "score_proxy",
            })
        return result
    finally:
        conn.close()


def _get_sample_negatives(conn, hotel_id: str, aspect: str, month: str,
                           n: int = 3) -> list[str]:
    """Fetch sample negative comments for an anomaly event."""
    try:
        rows = conn.execute(f"""
            SELECT r.comment FROM absa_labels a
            JOIN reviews r ON r.review_id = a.review_id
            WHERE a.hotel_id = ? AND a.aspect = ?
              AND {_month_sql('a.publish_date')} = ?
              AND a.sentiment = -1
            LIMIT ?
        """, [hotel_id, aspect, month, n]).fetchall()
        return [r[0][:80] for r in rows]
    except Exception:
        return []


def handle_lookup_business_kb(args: dict) -> list[dict]:
    """STUB: production connects to company knowledge base."""
    return []


def handle_search_reviews_semantic(args: dict) -> list[dict]:
    """
    Semantic (vector) review search via the FAISS index (PDF 方向8).
    Returns full review rows (same shape as query_reviews) ordered by similarity.
    Empty list if the vector index is absent (graceful degradation).
    """
    query = args.get("query", "")
    if not query:
        return []
    from voc_agent.data.vector_store import get_vector_store
    store = get_vector_store()
    if not store.available():
        return []

    hotel_id = args.get("hotel_id")
    limit = min(int(args.get("limit", 30)), 100)
    # over-fetch then optionally filter by hotel
    hits = store.search(query, k=limit * 3 if hotel_id else limit)
    if not hits:
        return []

    id_to_score = {rid: sc for rid, sc in hits}
    conn = _get_conn()
    try:
        ids = list(id_to_score.keys())
        placeholders = ",".join("?" * len(ids))
        hotel_filter = "AND hotel_id = ?" if hotel_id else ""
        params = ids + ([str(hotel_id)] if hotel_id else [])
        cur = conn.execute(f"""
            SELECT review_id, hotel_id, hotel_name, comment, score,
                   publish_date, stay_date, travel_type, room_type,
                   publish_location, useful_count
            FROM reviews
            WHERE review_id IN ({placeholders}) {hotel_filter}
        """, params)
        cols = [d[0] for d in cur.description]
        rows = _rows_to_reviews(cur.fetchall(), cols)
        # order by vector score
        rows.sort(key=lambda r: id_to_score.get(r["review_id"], 0.0), reverse=True)
        return rows[:limit]
    finally:
        conn.close()


def handle_get_review_aspects(args: dict) -> list[dict]:
    """
    Look up precomputed ABSA labels for a set of review_ids (from the
    absa_labels table built by scripts/build_absa_index.py). No model
    inference — instant join on the full-corpus labels.
    Returns [{review_id, aspect, sentiment}]. Empty if table absent.
    """
    review_ids = args.get("review_ids") or []
    if not review_ids:
        return []
    conn = _get_conn()
    try:
        tables = {t[0] for t in conn.execute("SHOW TABLES").fetchall()}
        if "absa_labels" not in tables:
            return []
        placeholders = ",".join("?" * len(review_ids))
        rows = conn.execute(
            f"""SELECT review_id, aspect, sentiment FROM absa_labels
                WHERE review_id IN ({placeholders})""",
            [str(r) for r in review_ids],
        ).fetchall()
        return [{"review_id": r[0], "aspect": r[1], "sentiment": int(r[2])}
                for r in rows]
    finally:
        conn.close()


# ── MCP Server setup ─────────────────────────────────────────────────────────

server = Server("voc-mcp-server")

TOOLS = [
    Tool(
        name="query_reviews",
        description="根据过滤条件检索酒店评论。支持按酒店、关键词、维度、情感、评分、日期等过滤。",
        inputSchema=QUERY_REVIEWS_SCHEMA,
    ),
    Tool(
        name="query_hotel_attrs",
        description="查询酒店基本属性，包括评论数、平均评分、日期范围。",
        inputSchema=QUERY_HOTEL_ATTRS_SCHEMA,
    ),
    Tool(
        name="get_aspect_timeseries",
        description="获取特定服务维度的评分时间序列（按月或周）。用于看板趋势图。",
        inputSchema=GET_ASPECT_TIMESERIES_SCHEMA,
    ),
    Tool(
        name="get_anomalies",
        description="获取评分异常事件列表（评分突然下降的酒店/时间段）。",
        inputSchema=GET_ANOMALIES_SCHEMA,
    ),
    Tool(
        name="lookup_business_kb",
        description="[STUB] 查询公司业务知识库。生产环境接公司 KB；当前返回空列表。",
        inputSchema=LOOKUP_BUSINESS_KB_SCHEMA,
    ),
    Tool(
        name="get_review_aspects",
        description="按 review_id 列表查询每条评论的细粒度 aspect 情感（ABSA 模型预计算结果）。",
        inputSchema=GET_REVIEW_ASPECTS_SCHEMA,
    ),
    Tool(
        name="search_reviews_semantic",
        description="向量语义检索评论（关键词检索的补充，召回语义相关但用词不同的评论）。",
        inputSchema=SEARCH_REVIEWS_SEMANTIC_SCHEMA,
    ),
]

HANDLERS = {
    "query_reviews":          handle_query_reviews,
    "query_hotel_attrs":      handle_query_hotel_attrs,
    "get_aspect_timeseries":  handle_get_aspect_timeseries,
    "get_anomalies":          handle_get_anomalies,
    "lookup_business_kb":     handle_lookup_business_kb,
    "get_review_aspects":     handle_get_review_aspects,
    "search_reviews_semantic": handle_search_reviews_semantic,
}


@server.list_tools()
async def list_tools() -> ListToolsResult:
    return ListToolsResult(tools=TOOLS)


@server.call_tool()
async def call_tool(name: str, arguments: dict | None) -> CallToolResult:
    handler = HANDLERS.get(name)
    if handler is None:
        return CallToolResult(
            content=[TextContent(type="text", text=f"Unknown tool: {name}")],
            isError=True,
        )
    try:
        result = handler(arguments or {})
        return CallToolResult(
            content=[TextContent(type="text", text=json.dumps(result, ensure_ascii=False))]
        )
    except Exception as e:
        return CallToolResult(
            content=[TextContent(type="text", text=f"Error: {e}")],
            isError=True,
        )


async def main() -> None:
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())

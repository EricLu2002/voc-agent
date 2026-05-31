"""
MCP tool schemas shared between server and client.
Each tool maps to a DuckDB query on the reviews dataset.
"""

from __future__ import annotations

from typing import Any


# ── Shared filter spec ────────────────────────────────────────────────────────

QUERY_REVIEWS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "hotel_id":   {"type": "string",  "description": "酒店 ID"},
        "hotel_name": {"type": "string",  "description": "酒店名称（模糊匹配）"},
        "keyword":    {"type": "string",  "description": "评论全文关键词"},
        "aspect":     {"type": "string",  "description": "服务维度，如：卫生、服务、位置、设施"},
        "sentiment":  {"type": "string",  "enum": ["positive", "negative", "neutral"],
                       "description": "情感倾向"},
        "score_min":  {"type": "number",  "description": "最低评分（含）"},
        "score_max":  {"type": "number",  "description": "最高评分（含）"},
        "date_from":  {"type": "string",  "description": "起始日期，格式 YYYY年M月"},
        "date_to":    {"type": "string",  "description": "结束日期，格式 YYYY年M月"},
        "travel_type":{"type": "string",  "description": "出行类型，如：商务出差、家庭亲子"},
        "limit":      {"type": "integer", "default": 20, "description": "最多返回条数"},
    },
    "required": [],
}

QUERY_HOTEL_ATTRS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "hotel_id":   {"type": "string"},
        "hotel_name": {"type": "string", "description": "模糊匹配"},
    },
    "required": [],
}

GET_ASPECT_TIMESERIES_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "hotel_id":    {"type": "string"},
        "aspect":      {"type": "string"},
        "granularity": {"type": "string", "enum": ["month", "week"], "default": "month"},
    },
    "required": ["aspect"],
}

GET_ANOMALIES_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "scope": {"type": "string", "description": "hotel_id 或 'all'", "default": "all"},
        "top_n": {"type": "integer", "default": 10},
    },
    "required": [],
}

LOOKUP_BUSINESS_KB_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "query": {"type": "string"},
    },
    "required": ["query"],
}

GET_REVIEW_ASPECTS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "review_ids": {"type": "array", "items": {"type": "string"},
                       "description": "评论 ID 列表，返回每条的细粒度 aspect 情感（来自 ABSA 模型）"},
    },
    "required": ["review_ids"],
}

SEARCH_REVIEWS_SEMANTIC_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "query":    {"type": "string", "description": "自然语言检索语句（向量语义召回）"},
        "hotel_id": {"type": "string", "description": "可选，限定酒店"},
        "limit":    {"type": "integer", "default": 30},
    },
    "required": ["query"],
}

# Aspect keywords for M0 keyword-based aspect detection
ASPECT_KEYWORDS: dict[str, list[str]] = {
    "卫生": ["卫生", "干净", "脏", "清洁", "整洁", "灰尘", "污渍", "异味"],
    "服务": ["服务", "态度", "前台", "员工", "工作人员", "热情", "礼貌", "投诉"],
    "位置": ["位置", "地理", "交通", "地铁", "方便", "附近", "步行"],
    "设施": ["设施", "装修", "房间", "床", "浴室", "电视", "空调", "wifi", "WiFi", "网络"],
    "餐饮": ["早餐", "餐厅", "餐饮", "饮食", "菜", "食物", "美食"],
    "性价比": ["性价比", "价格", "贵", "便宜", "划算", "值得"],
    "噪音": ["噪音", "噪声", "吵", "隔音", "安静"],
    "停车": ["停车", "车位", "泊车"],
}

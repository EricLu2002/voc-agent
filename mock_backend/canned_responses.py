"""Canned responses for all API endpoints — teammates can develop against these."""

from __future__ import annotations

ANALYZE_SSE_EVENTS = [
    {"type": "routing", "intent": "simple", "reason": "单酒店单维度检索分析"},
    {
        "type": "plan",
        "tasks": [
            {"id": "t1", "worker": "retriever", "description": "检索卫生相关负面评论"},
            {"id": "t2", "worker": "analyst",   "description": "分析卫生问题"},
        ],
    },
    {"type": "worker_start",  "worker": "retriever", "task_id": "t1"},
    {"type": "worker_result", "worker": "retriever", "task_id": "t1", "success": True,  "summary": "20 evidence items"},
    {"type": "worker_start",  "worker": "analyst",   "task_id": "t2"},
    {"type": "worker_result", "worker": "analyst",   "task_id": "t2", "success": True,  "summary": "3 conclusions"},
    {
        "type": "final",
        "report": {
            "summary": "北京索菲特大酒店卫生问题主要集中在浴室清洁和床品更换不及时，2025年3-4月投诉明显增多。",
            "conclusions": [
                {
                    "text": "浴室卫生不达标：镜子有手印、浴袍脏、有前住客遗留物品",
                    "evidence": [
                        {
                            "review_id": "67fbcdb379a17df6ac05f9b2",
                            "quote": "镜子中间都是手掌印，浴袍也脏，还有上一位留下的头发",
                            "hotel_id": "1286148",
                            "hotel_name": "北京索菲特大酒店",
                            "score": 0.8,
                            "publish_date": "2025年4月6日",
                            "span": [6, 28],
                        }
                    ],
                    "confidence": 0.92,
                    "abstained": False,
                    "abstain_reason": None,
                },
                {
                    "text": "公共区域积灰严重，前台电脑和玻璃装饰内部可见厚厚灰尘",
                    "evidence": [
                        {
                            "review_id": "67fbcdb379a17df6ac05f9b3",
                            "quote": "请先检查一下checkin人员电脑上的灰，以及前面玻璃装饰里面厚厚的灰尘",
                            "hotel_id": "1286148",
                            "hotel_name": "北京索菲特大酒店",
                            "score": 3.0,
                            "publish_date": "2025年3月",
                            "span": None,
                        }
                    ],
                    "confidence": 0.85,
                    "abstained": False,
                    "abstain_reason": None,
                },
            ],
            "charts": None,
            "query": "北京索菲特大酒店的卫生问题有哪些？",
            "conversation_id": "mock-conv-001",
        },
        "trace": [
            {
                "ts": 1748500000.0, "node": "router", "type": "llm_call",
                "model": "deepseek-chat", "input": None, "output": None,
                "latency_ms": 320.0, "tokens": 180, "metadata": {},
            },
            {
                "ts": 1748500001.0, "node": "planner", "type": "llm_call",
                "model": "deepseek-chat", "input": None, "output": None,
                "latency_ms": 480.0, "tokens": 320, "metadata": {},
            },
        ],
    },
]

TIMESERIES_RESPONSE = {
    "aspect": "卫生",
    "hotel_id": "1286148",
    "series": [
        {"month": "2024-10", "avg_score": 4.2, "avg_sentiment":  0.6, "review_count": 45, "aspect": "卫生"},
        {"month": "2024-11", "avg_score": 4.0, "avg_sentiment":  0.5, "review_count": 52, "aspect": "卫生"},
        {"month": "2024-12", "avg_score": 3.8, "avg_sentiment":  0.4, "review_count": 61, "aspect": "卫生"},
        {"month": "2025-01", "avg_score": 3.5, "avg_sentiment":  0.25,"review_count": 38, "aspect": "卫生"},
        {"month": "2025-02", "avg_score": 2.9, "avg_sentiment": -0.05,"review_count": 29, "aspect": "卫生"},
        {"month": "2025-03", "avg_score": 2.1, "avg_sentiment": -0.45,"review_count": 73, "aspect": "卫生"},
        {"month": "2025-04", "avg_score": 1.8, "avg_sentiment": -0.6, "review_count": 88, "aspect": "卫生"},
    ],
}

ANOMALIES_RESPONSE = {
    "anomalies": [
        {
            "hotel_id": "1286148", "hotel_name": "北京索菲特大酒店",
            "aspect": "卫生", "date": "2025-04", "score_drop": 3.2,
            "review_count": 88, "avg_score": 1.8,
            "sample_comments": ["镜子中间都是手掌印", "浴袍也脏"],
        },
        {
            "hotel_id": "2001001", "hotel_name": "上海外滩华尔道夫酒店",
            "aspect": "服务", "date": "2025-03", "score_drop": 2.5,
            "review_count": 42, "avg_score": 2.5,
            "sample_comments": ["前台态度冷漠", "等了40分钟没人来"],
        },
    ],
}

HOTELS_RESPONSE = {
    "hotels": [
        {
            "hotel_id": "1286148", "hotel_name": "北京索菲特大酒店",
            "review_count": 4821, "avg_score": 4.1,
            "earliest_date": "2020年1月", "latest_date": "2025年4月",
        },
        {
            "hotel_id": "1286149", "hotel_name": "北京王府井希尔顿酒店",
            "review_count": 3201, "avg_score": 4.3,
            "earliest_date": "2019年6月", "latest_date": "2025年4月",
        },
    ],
}

HEALTH_RESPONSE = {"status": "ok", "version": "0.1.0"}

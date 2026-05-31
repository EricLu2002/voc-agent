"""
L1 distillation data pipeline — router distillation.

Generates (query → intent) SFT pairs to distill the API router into a small
local model (PLAN.md §5: "SFT 蒸馏专用小模型替代 agent loop 中的 API 调用").

Strategy (zero extra annotation cost):
  1. Template-based query generation with KNOWN intent (templates encode intent)
     using real hotel names + the 8 ABSA aspects.
  2. Teacher labelling: the current API router labels each query.
  3. Double filter (PPTAgent-style): keep only where template_intent ==
     teacher_intent → high-confidence training pairs.
  4. Format as chat-SFT examples sharing the production router system prompt.
"""

from __future__ import annotations

import random
from pathlib import Path

ASPECTS = ["卫生", "服务", "位置", "设施", "餐饮", "性价比", "噪音", "停车"]
CITIES  = ["北京", "上海", "广州", "深圳", "西安", "杭州", "成都", "南京"]

# ── Templates per intent (intent known by construction) ──────────────────────

SIMPLE_TEMPLATES = [
    "{hotel}的{aspect}怎么样",
    "{hotel}有什么{aspect}方面的问题",
    "{hotel}{aspect}评价如何",
    "{hotel}的{aspect}好不好",
    "看看{hotel}的{aspect}评论",
    "{hotel}在{aspect}方面表现如何",
    "{hotel}的{aspect}有没有差评",
    "评价一下{hotel}的{aspect}",
]

COMPLEX_TEMPLATES = [
    "对比{city1}和{city2}酒店在{aspect}方面的差异",
    "哪些酒店{aspect}问题最严重，分析季节性规律",
    "找出{aspect}评价恶化最快的酒店并分析原因",
    "{city1}各酒店的{aspect}排名以及与总体评分的相关性",
    "分析{aspect}负面评价对整体口碑的影响",
    "对比{city1}和{city2}酒店{aspect}投诉的高频词",
    "{aspect}问题在不同出行类型客户中的分布差异",
    "综合分析{city1}酒店各维度表现并对比竞品",
    "节假日期间{aspect}相关投诉的变化趋势",
    "对{city1}所有酒店的{aspect}抱怨点做聚类分析",
]

OUT_OF_SCOPE_POOL = [
    "今天{city}天气怎么样", "帮我写一个Python冒泡排序", "推荐几部科幻电影",
    "{a}加{b}等于几", "怎么做{food}", "翻译一下good morning",
    "今天股市行情如何", "讲个冷笑话", "明天会下雨吗", "光速是多少",
    "帮我订一张去{city}的机票", "解释一下相对论", "附近有什么好吃的",
    "写一首关于春天的诗", "如何学好英语",
]

CLARIFY_POOL = [
    "分析一下这家酒店", "最近有什么投诉", "帮我看看评价", "这个怎么样",
    "有哪些问题", "服务好不好", "帮我分析下", "怎么样啊",
    "看一下数据", "有什么建议", "评分高吗", "值得去吗",
]

ROUTER_SYSTEM = None  # loaded from prompts/router.md at format time


def _load_router_system() -> str:
    global ROUTER_SYSTEM
    if ROUTER_SYSTEM is None:
        p = Path("prompts/router.md")
        ROUTER_SYSTEM = p.read_text(encoding="utf-8") if p.exists() else \
            "你是酒店VOC意图路由器，返回JSON {\"intent\":...,\"reason\":...}"
    return ROUTER_SYSTEM


def generate_queries(hotel_names: list[str], n_per_intent: int = 150,
                     seed: int = 42) -> list[dict]:
    """
    Generate labelled queries. Returns [{query, template_intent}].
    """
    rng = random.Random(seed)
    out: list[dict] = []

    # simple
    for _ in range(n_per_intent):
        tpl = rng.choice(SIMPLE_TEMPLATES)
        q = tpl.format(hotel=rng.choice(hotel_names), aspect=rng.choice(ASPECTS))
        out.append({"query": q, "template_intent": "simple"})

    # complex
    for _ in range(n_per_intent):
        tpl = rng.choice(COMPLEX_TEMPLATES)
        c1, c2 = rng.sample(CITIES, 2)
        q = tpl.format(city1=c1, city2=c2, aspect=rng.choice(ASPECTS))
        out.append({"query": q, "template_intent": "complex"})

    # out_of_scope
    for _ in range(n_per_intent):
        tpl = rng.choice(OUT_OF_SCOPE_POOL)
        q = tpl.format(city=rng.choice(CITIES), a=rng.randint(1, 99),
                       b=rng.randint(1, 99), food=rng.choice(["红烧肉", "番茄炒蛋", "宫保鸡丁"]))
        out.append({"query": q, "template_intent": "out_of_scope"})

    # clarify
    for _ in range(n_per_intent):
        out.append({"query": rng.choice(CLARIFY_POOL), "template_intent": "clarify"})

    rng.shuffle(out)
    return out


def double_filter(records: list[dict]) -> tuple[list[dict], dict]:
    """
    Keep records where template_intent == teacher_intent (rule+judge agreement).
    records must have 'template_intent' and 'teacher_intent'.
    Returns (kept, stats).
    """
    kept = [r for r in records if r.get("template_intent") == r.get("teacher_intent")]
    stats = {
        "total": len(records),
        "kept": len(kept),
        "agreement_rate": round(len(kept) / len(records), 4) if records else 0.0,
    }
    return kept, stats


def to_sft_example(query: str, intent: str, reason: str = "") -> dict:
    """Format one chat-SFT example sharing the production router system prompt."""
    import json
    target = json.dumps({"intent": intent, "reason": reason or _default_reason(intent)},
                        ensure_ascii=False)
    return {
        "messages": [
            {"role": "system", "content": _load_router_system()},
            {"role": "user", "content": query},
            {"role": "assistant", "content": target},
        ]
    }


def _default_reason(intent: str) -> str:
    return {
        "simple": "单酒店单维度查询",
        "complex": "需多步/跨维度分析",
        "out_of_scope": "与酒店VOC无关",
        "clarify": "信息不足需澄清",
    }.get(intent, "")

"""
ABSA Labeling Script — DashScope deepseek-v4-flash
Produces training data for M1 ABSA distillation.

Key findings from pre-flight tests:
- enable_thinking=False: 2x faster + 5x fewer output tokens vs default thinking
- DashScope SDK ~37% faster than OpenAI compatible mode
- DashScope does NOT apply automatic prefix caching (cached_tokens=0 every call)
  → ALL input tokens billed at 1元/M (system prompt included, no discount)
- Actual cost (measured): avg 305 input tok, 19 output tok per review
  → ~0.034元/条, ~122元/全量35.7万, ~41元/12万

Usage:
    python scripts/label_absa.py --test              # 10条验证（先跑）
    python scripts/label_absa.py --sample 120000     # 分层12万条 (~41元, ~30分钟)
    python scripts/label_absa.py --full              # 全量35.7万条 (~122元, ~90分钟)

Env: DASHSCOPE_API_KEY (or DEEPSEEK_API_KEY) in .env
"""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import duckdb
from dotenv import load_dotenv
load_dotenv(".env")

from dashscope import Generation

# ── Config ────────────────────────────────────────────────────────────────────

API_KEY        = os.getenv("DASHSCOPE_API_KEY", "") or os.getenv("DEEPSEEK_API_KEY", "")
MODEL          = "deepseek-v4-flash"
ENABLE_THINK   = False          # enable_thinking=False: 2x faster, 5x cheaper output tokens
CONCURRENCY    = 80             # DashScope SDK是同步调用，用线程池并发
MIN_CHARS      = 20             # 过滤掉 < 20字的评论
OUTPUT_FILE    = Path("data/absa_labels.jsonl")
CHECKPOINT     = Path("data/absa_checkpoint.json")
SAVE_EVERY     = 200            # 每N条flush+checkpoint一次

ASPECTS = ["卫生", "服务", "位置", "设施", "餐饮", "性价比", "噪音", "停车"]
ASPECT_SET = set(ASPECTS)

# ── System Prompt（前缀稳定，命中prefix cache）────────────────────────────────

SYSTEM_PROMPT = """你是酒店评论细粒度情感分析专家（ABSA）。

任务：分析评论中提及的服务维度及情感倾向，输出紧凑JSON数组。

【维度列表（只能用这8个，不可自创）】
卫生（清洁/脏/床品/浴室）、服务（前台/员工/态度）、位置（交通/地铁/步行）
设施（WiFi/空调/床/装修）、餐饮（早餐/餐厅/食物）、性价比（价格/划算/贵）
噪音（隔音/吵/安静）、停车（车位/泊车）

【输出格式】
JSON数组，每项[维度,情感值]，情感值：1正面 -1负面 0中性
未提及任何维度时输出[]
只输出JSON，不解释。

【示例】
输入: 房间很干净，前台态度很差
输出: [["卫生",1],["服务",-1]]

输入: 位置好，地铁旁边，性价比超高，早餐很丰盛
输出: [["位置",1],["性价比",1],["餐饮",1]]

输入: 噪音太大了，空调也坏了
输出: [["噪音",-1],["设施",-1]]

输入: 还行
输出: []"""

# ── Helpers ──────────────────────────────────────────────────────────────────

def parse_labels(raw: str) -> list[list] | None:
    """Parse JSON label array. Returns None on failure."""
    # Strip thinking content if model leaks it into content field
    cleaned = re.sub(r'<think>.*?</think>', '', raw, flags=re.DOTALL).strip()
    cleaned = re.sub(r'```(?:json)?\s*', '', cleaned).strip().rstrip('`').strip()
    m = re.search(r'\[.*\]', cleaned, re.DOTALL)
    if not m:
        return None
    try:
        parsed = json.loads(m.group())
        if not isinstance(parsed, list):
            return None
        valid = []
        for item in parsed:
            if (isinstance(item, list) and len(item) == 2
                    and isinstance(item[0], str) and item[0] in ASPECT_SET
                    and isinstance(item[1], (int, float))):
                valid.append([item[0], int(item[1])])
        return valid   # empty list [] is valid (no aspect mentioned)
    except (json.JSONDecodeError, TypeError):
        return None


def load_checkpoint() -> set[str]:
    if CHECKPOINT.exists():
        return set(json.loads(CHECKPOINT.read_text()).get("done_ids", []))
    return set()


def save_checkpoint(done_ids: set[str]) -> None:
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    CHECKPOINT.write_text(json.dumps({"done_ids": list(done_ids), "count": len(done_ids)}))


# ── Single review labeling (sync, runs in thread pool) ───────────────────────

def _label_sync(review: dict) -> dict:
    """Synchronous call — runs in asyncio.to_thread pool."""
    comment = review["comment"]
    for attempt in range(3):
        try:
            resp = Generation.call(
                api_key=API_KEY,
                model=MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user",   "content": comment},
                ],
                enable_thinking=ENABLE_THINK,
                result_format="message",
            )
            if resp.status_code != 200:
                if attempt < 2:
                    time.sleep(1.0 * (attempt + 1))
                    continue
                return {**review, "labels": [], "ok": False,
                        "error": f"HTTP {resp.status_code}: {resp.message}"}

            msg = resp.output.choices[0].message
            raw = msg.content or ""
            labels = parse_labels(raw)

            if labels is None:
                if attempt < 2:
                    time.sleep(0.5)
                    continue
                labels = []   # fallback on persistent parse failure

            return {
                "review_id":    review["review_id"],
                "hotel_id":     review.get("hotel_id"),
                "score":        review.get("score"),
                "comment":      comment,
                "labels":       labels,
                "input_tokens": resp.usage.input_tokens,
                "output_tokens":resp.usage.output_tokens,
                "ok": True,
            }
        except Exception as e:
            if attempt == 2:
                return {**review, "labels": [], "ok": False, "error": str(e)}
            time.sleep(1.0 * (attempt + 1))
    return {**review, "labels": [], "ok": False, "error": "max retries"}


# Explicit thread pool sized to match concurrency — asyncio default is too small
_EXECUTOR = concurrent.futures.ThreadPoolExecutor(max_workers=CONCURRENCY)


async def label_one(semaphore: asyncio.Semaphore, review: dict) -> dict:
    async with semaphore:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(_EXECUTOR, _label_sync, review)


# ── Data loading ──────────────────────────────────────────────────────────────

def load_reviews(mode: str, sample_n: int | None = None) -> list[dict]:
    conn = duckdb.connect("data/voc.duckdb", read_only=True)

    if mode == "test":
        # 每个分数段随机取2条（随机分布，用于费用估算准确性）
        rows = conn.execute(f"""
            WITH ranked AS (
                SELECT *, ROW_NUMBER() OVER (PARTITION BY FLOOR(score) ORDER BY RANDOM()) as rn
                FROM reviews WHERE LENGTH(comment) >= {MIN_CHARS}
            )
            SELECT review_id, hotel_id, hotel_name, comment, score
            FROM ranked WHERE rn <= 2
            ORDER BY score, rn
            LIMIT 10
        """).fetchall()

    elif mode == "full":
        rows = conn.execute(f"""
            SELECT review_id, hotel_id, hotel_name, comment, score
            FROM reviews WHERE LENGTH(comment) >= {MIN_CHARS}
            ORDER BY review_id
        """).fetchall()

    else:  # stratified sample
        n = sample_n or 120000
        # 策略：全部低分评论 + 适量中高分
        low_cnt  = conn.execute(f"SELECT COUNT(*) FROM reviews WHERE score<=3 AND LENGTH(comment)>={MIN_CHARS}").fetchone()[0]
        mid_cnt  = conn.execute(f"SELECT COUNT(*) FROM reviews WHERE score=4  AND LENGTH(comment)>={MIN_CHARS}").fetchone()[0]
        low_n    = min(low_cnt, n // 6)       # 最多1/6来自低分
        mid_n    = min(mid_cnt, n // 5)       # 最多1/5来自中分
        high_n   = n - low_n - mid_n          # 其余来自5星

        rows = conn.execute(f"""
            SELECT review_id, hotel_id, hotel_name, comment, score FROM (
                SELECT *, ROW_NUMBER() OVER (ORDER BY RANDOM()) as rn
                FROM reviews WHERE score <= 3 AND LENGTH(comment) >= {MIN_CHARS}
            ) WHERE rn <= {low_n}
            UNION ALL
            SELECT review_id, hotel_id, hotel_name, comment, score FROM (
                SELECT *, ROW_NUMBER() OVER (ORDER BY RANDOM()) as rn
                FROM reviews WHERE score = 4 AND LENGTH(comment) >= {MIN_CHARS}
            ) WHERE rn <= {mid_n}
            UNION ALL
            SELECT review_id, hotel_id, hotel_name, comment, score FROM (
                SELECT *, ROW_NUMBER() OVER (ORDER BY RANDOM()) as rn
                FROM reviews WHERE score = 5 AND LENGTH(comment) >= {MIN_CHARS}
            ) WHERE rn <= {high_n}
        """).fetchall()

    conn.close()
    cols = ["review_id", "hotel_id", "hotel_name", "comment", "score"]
    return [dict(zip(cols, r)) for r in rows]


# ── Test mode ─────────────────────────────────────────────────────────────────

async def run_test():
    print("=" * 60)
    print(f"ABSA 标注测试 — 10条样本")
    print(f"模型: {MODEL}  enable_thinking={ENABLE_THINK}")
    print("=" * 60)

    if not API_KEY:
        print("ERROR: DEEPSEEK_API_KEY not set in .env")
        return

    reviews = load_reviews("test")
    semaphore = asyncio.Semaphore(5)
    coros = [label_one(semaphore, r) for r in reviews]
    results = await asyncio.gather(*coros)

    total_in = total_out = ok = 0
    for res in results:
        score = res.get("score", "?")
        comment = res.get("comment", "")[:60]
        labels = res.get("labels", [])
        in_t = res.get("input_tokens", 0) or 0
        out_t = res.get("output_tokens", 0) or 0
        status = "✓" if res.get("ok") else "✗"
        error = res.get("error", "")
        print(f"\n{status} [score={score}] {comment}{'...' if len(res.get('comment',''))>60 else ''}")
        print(f"  labels:  {labels}")
        print(f"  tokens:  in={in_t} out={out_t}" + (f"  error={error}" if error else ""))
        if res.get("ok"):
            ok += 1
            total_in += in_t
            total_out += out_t

    avg_in  = total_in  / max(ok, 1)
    avg_out = total_out / max(ok, 1)
    print(f"\n{'='*60}")
    print(f"结果: {ok}/{len(results)} 成功")
    print(f"平均token: input={avg_in:.0f}  output={avg_out:.0f}  (output含thinking)")
    print()

    # 全量费用预估（实测：DashScope不自动缓存，全部input按1元/M计）
    for n, label in [(120000, "12万条（分层采样）"), (357664, "全量（过滤短评后）")]:
        c_input  = n * avg_in  / 1e6 * 1.0    # 全部input无缓存折扣
        c_output = n * avg_out / 1e6 * 2.0
        c_total  = c_input + c_output
        secs = n / CONCURRENCY * 1.1
        print(f"  {label}: ¥{c_total:.1f}  (~{secs/60:.0f}分钟)")
    print()
    print("✓ 测试完成。全量运行：")
    print("  python scripts/label_absa.py --sample 120000")
    print("  python scripts/label_absa.py --full")


# ── Batch mode ────────────────────────────────────────────────────────────────

async def run_batch(mode: str, sample_n: int | None = None):
    if not API_KEY:
        print("ERROR: DEEPSEEK_API_KEY not set in .env")
        return

    try:
        from tqdm import tqdm
        HAS_TQDM = True
    except ImportError:
        HAS_TQDM = False

    reviews = load_reviews(mode, sample_n)
    done_ids = load_checkpoint()
    todo = [r for r in reviews if r["review_id"] not in done_ids]
    print(f"总计={len(reviews):,}  已完成={len(done_ids):,}  待处理={len(todo):,}")
    if not todo:
        print("全部已完成！")
        return

    semaphore = asyncio.Semaphore(CONCURRENCY)
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    ok_count = total_in = total_out = 0
    t_start = time.time()
    bar = tqdm(total=len(todo), unit="条") if HAS_TQDM else None

    with open(OUTPUT_FILE, "a", encoding="utf-8") as f:
        coros = [label_one(semaphore, r) for r in todo]
        for i, coro in enumerate(asyncio.as_completed(coros), 1):
            res = await coro

            if res.get("ok"):
                # 只存必要字段，减小文件大小
                record = {
                    "review_id":    res["review_id"],
                    "hotel_id":     res.get("hotel_id"),
                    "score":        res.get("score"),
                    "labels":       res["labels"],
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                done_ids.add(res["review_id"])
                ok_count += 1
                total_in  += res.get("input_tokens", 0) or 0
                total_out += res.get("output_tokens", 0) or 0

            if bar:
                bar.update(1)

            if i % SAVE_EVERY == 0:
                f.flush()
                save_checkpoint(done_ids)
                elapsed = time.time() - t_start
                rps = i / elapsed
                eta = (len(todo) - i) / rps if rps > 0 else 0
                cost = (total_in/1e6*1.0 + total_out/1e6*2.0)
                if not bar:
                    print(f"  [{i:>7}/{len(todo)}] ok={ok_count} ¥{cost:.2f} "
                          f"{rps:.1f}req/s ETA {eta/60:.1f}min")
                elif i % (SAVE_EVERY * 5) == 0:
                    bar.set_postfix(ok=ok_count, cost=f"¥{cost:.2f}", rps=f"{rps:.1f}")

    if bar:
        bar.close()
    save_checkpoint(done_ids)

    elapsed = time.time() - t_start
    total_cost = total_in/1e6*1.0 + total_out/1e6*2.0
    print(f"\n完成: {ok_count}/{len(todo)} 成功")
    print(f"总费用: ¥{total_cost:.2f}  耗时: {elapsed/60:.1f}分钟")
    print(f"输出: {OUTPUT_FILE}  ({OUTPUT_FILE.stat().st_size/1e6:.1f} MB)")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--test",   action="store_true", help="测试10条（先跑）")
    g.add_argument("--full",   action="store_true", help="全量打标（~104元）")
    g.add_argument("--sample", type=int, metavar="N", help="分层采样N条，推荐120000（~30元）")
    args = parser.parse_args()

    if args.test:
        asyncio.run(run_test())
    elif args.full:
        asyncio.run(run_batch("full"))
    else:
        asyncio.run(run_batch("sample", args.sample))


if __name__ == "__main__":
    main()

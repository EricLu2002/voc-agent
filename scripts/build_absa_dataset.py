"""
Post-process ABSA labels → training-ready dataset for RoBERTa fine-tuning.

Steps:
  1. Load absa_labels.jsonl + join original comments from DuckDB
  2. Dedup: same aspect in one review → keep highest |sentiment|, tie→negative wins
  3. Convert to multi-label classification format (8-dim label vector)
  4. Split train/val/test (80/10/10), stratified by score bucket
  5. Save as:
       data/absa_train.jsonl   (for server fine-tuning)
       data/absa_val.jsonl
       data/absa_test.jsonl
       data/absa_stats.json    (distribution report)

Usage:
    python scripts/build_absa_dataset.py
"""

from __future__ import annotations

import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import duckdb

# ── Config ────────────────────────────────────────────────────────────────────

LABELS_FILE = Path("data/absa_labels.jsonl")
DB_PATH     = Path("data/voc.duckdb")
OUT_DIR     = Path("data")

ASPECTS = ["卫生", "服务", "位置", "设施", "餐饮", "性价比", "噪音", "停车"]
ASPECT_IDX = {a: i for i, a in enumerate(ASPECTS)}

TRAIN_RATIO = 0.80
VAL_RATIO   = 0.10
# TEST_RATIO  = 0.10 (remainder)

SEED = 42

# ── Helpers ───────────────────────────────────────────────────────────────────

def dedup_labels(labels: list[list]) -> list[list]:
    """
    Per aspect, keep single sentiment:
    - If conflicting sentiments exist, negative (-1) wins (complaints matter more)
    - If same sentiment, deduplicate
    """
    best: dict[str, int] = {}
    for item in labels:
        if not (isinstance(item, list) and len(item) == 2):
            continue
        asp, sent = item[0], int(item[1])
        if asp not in ASPECT_IDX:
            continue
        if asp not in best:
            best[asp] = sent
        else:
            # Conflict resolution: negative wins, else keep existing
            if sent == -1:
                best[asp] = -1
            elif sent == 1 and best[asp] != -1:
                best[asp] = 1
            # sent == 0: don't overwrite existing stronger signal
    return [[a, s] for a, s in best.items()]


def to_label_vector(labels: list[list]) -> list[int]:
    """
    Convert label list to 8-dim int vector.
    Values: 1=positive  -1=negative  0=not_mentioned
    Order follows ASPECTS list.
    """
    vec = [0] * len(ASPECTS)
    for asp, sent in labels:
        if asp in ASPECT_IDX:
            vec[ASPECT_IDX[asp]] = max(-1, min(1, int(sent)))  # clamp to {-1,0,1}
    return vec


def score_bucket(score) -> str:
    """Coarse score bucket for stratified split."""
    try:
        s = float(score)
    except (TypeError, ValueError):
        return "unknown"
    if s >= 4.5:
        return "high"
    elif s >= 3.0:
        return "mid"
    else:
        return "low"


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    # 1. Load labels
    print("加载标注文件...")
    raw: dict[str, dict] = {}
    with open(LABELS_FILE, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
                rid = r.get("review_id")
                if rid:
                    raw[rid] = r
            except Exception:
                pass
    print(f"  原始记录: {len(raw):,} 条")

    # 2. Load comments from DuckDB
    print("从 DuckDB 关联原始评论...")
    conn = duckdb.connect(str(DB_PATH), read_only=True)
    ids_list = list(raw.keys())

    # Batch query in chunks of 10000 to avoid parameter limits
    comment_map: dict[str, dict] = {}
    chunk = 10000
    for i in range(0, len(ids_list), chunk):
        batch = ids_list[i:i+chunk]
        placeholders = ",".join("?" * len(batch))
        rows = conn.execute(
            f"SELECT review_id, comment, score, hotel_id, hotel_name, travel_type "
            f"FROM reviews WHERE review_id IN ({placeholders})",
            batch
        ).fetchall()
        for row in rows:
            comment_map[row[0]] = {
                "comment":     row[1],
                "score":       row[2],
                "hotel_id":    row[3],
                "hotel_name":  row[4],
                "travel_type": row[5],
            }
    conn.close()
    print(f"  匹配到原始评论: {len(comment_map):,} 条")

    # 3. Build records: dedup + vectorize
    print("去重并转换为多标签向量...")
    records = []
    skipped_no_comment = 0
    skipped_empty_label = 0
    dup_fixed = 0

    for rid, label_rec in raw.items():
        if rid not in comment_map:
            skipped_no_comment += 1
            continue

        raw_labels = [[l[0], l[1]] for l in label_rec.get("labels", [])
                      if isinstance(l, list) and len(l) == 2]

        clean_labels = dedup_labels(raw_labels)
        if len(clean_labels) != len(raw_labels):
            dup_fixed += 1

        # Skip reviews with zero useful labels
        if not clean_labels:
            skipped_empty_label += 1
            continue

        meta = comment_map[rid]
        vec = to_label_vector(clean_labels)

        records.append({
            "review_id":   rid,
            "text":        meta["comment"],
            "labels":      clean_labels,        # human-readable: [["卫生",-1],...]
            "label_vector": vec,                # model input: [0,0,1,-1,0,0,0,0]
            "score":       meta["score"],
            "hotel_id":    meta["hotel_id"],
            "hotel_name":  meta["hotel_name"],
            "travel_type": meta["travel_type"],
            "bucket":      score_bucket(meta["score"]),
        })

    print(f"  有效记录: {len(records):,}")
    print(f"  去重修正: {dup_fixed:,} 条")
    print(f"  跳过（无评论匹配）: {skipped_no_comment:,}")
    print(f"  跳过（空标注）: {skipped_empty_label:,}")

    # 4. Stratified split by score bucket
    print("\n分层切分 train/val/test...")
    random.seed(SEED)
    random.shuffle(records)

    buckets: dict[str, list] = defaultdict(list)
    for r in records:
        buckets[r["bucket"]].append(r)

    train, val, test = [], [], []
    for bucket, recs in buckets.items():
        n = len(recs)
        n_val  = max(1, int(n * VAL_RATIO))
        n_test = max(1, int(n * (1 - TRAIN_RATIO - VAL_RATIO)))
        val.extend(recs[:n_val])
        test.extend(recs[n_val:n_val+n_test])
        train.extend(recs[n_val+n_test:])

    random.shuffle(train)
    random.shuffle(val)
    random.shuffle(test)

    print(f"  train: {len(train):,}  val: {len(val):,}  test: {len(test):,}")

    # 5. Save splits
    OUT_DIR.mkdir(exist_ok=True)
    for name, split in [("train", train), ("val", val), ("test", test)]:
        out_path = OUT_DIR / f"absa_{name}.jsonl"
        with open(out_path, "w", encoding="utf-8") as f:
            for r in split:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"  保存 {out_path}: {len(split):,} 条")

    # 6. Statistics report
    print("\n生成统计报告...")
    all_vecs = [r["label_vector"] for r in records]

    aspect_stats = {}
    for i, asp in enumerate(ASPECTS):
        pos = sum(1 for v in all_vecs if v[i] == 1)
        neg = sum(1 for v in all_vecs if v[i] == -1)
        total = pos + neg
        aspect_stats[asp] = {
            "positive": pos, "negative": neg, "total": total,
            "coverage_pct": round(total / len(records) * 100, 1),
            "neg_ratio_pct": round(neg / total * 100, 1) if total else 0,
        }

    score_dist = Counter(r["bucket"] for r in records)
    sentiment_overall = Counter()
    for r in records:
        for s in r["label_vector"]:
            if s != 0:
                sentiment_overall[s] += 1

    stats = {
        "total_records": len(records),
        "splits": {"train": len(train), "val": len(val), "test": len(test)},
        "aspects": ASPECTS,
        "aspect_stats": aspect_stats,
        "score_distribution": dict(score_dist),
        "sentiment_overall": {
            "positive": sentiment_overall[1],
            "negative": sentiment_overall[-1],
        },
        "avg_aspects_per_review": round(
            sum(sum(1 for v in r["label_vector"] if v != 0) for r in records)
            / len(records), 2
        ),
    }

    stats_path = OUT_DIR / "absa_stats.json"
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    # Pretty print summary
    print(f"\n{'='*55}")
    print(f"ABSA 数据集构建完成")
    print(f"{'='*55}")
    print(f"总计: {len(records):,} 条  平均 {stats['avg_aspects_per_review']} 维度/条")
    print(f"Train/Val/Test: {len(train):,} / {len(val):,} / {len(test):,}")
    print()
    print(f"{'维度':<8} {'覆盖率':>8} {'负面占比':>8} {'正':>8} {'负':>8}")
    print("-" * 45)
    for asp, s in sorted(aspect_stats.items(), key=lambda x: -x[1]["total"]):
        print(f"{asp:<8} {s['coverage_pct']:>7.1f}% {s['neg_ratio_pct']:>7.1f}%"
              f" {s['positive']:>8,} {s['negative']:>8,}")
    print(f"\n统计报告: {stats_path}")
    print(f"\n下一步（服务器）:")
    print(f"  scp -r data/absa_*.jsonl user@server:/path/to/voc-agent/data/")
    print(f"  python scripts/train_absa.py  # LoRA fine-tune RoBERTa")


if __name__ == "__main__":
    main()

"""
Offline ABSA indexer — run model on all reviews and write results to DuckDB.
Creates `absa_labels` table used by /aspects/timeseries endpoint.

Runtime: ~10-15 min on CPU (Mac), ~2 min on 3090.

Usage:
    python scripts/build_absa_index.py              # all reviews
    python scripts/build_absa_index.py --limit 5000 # quick smoke-test
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import duckdb
from tqdm import tqdm

from voc_agent.workers.absa_infer import ASPECTS, get_engine

DB_PATH   = Path("data/voc.duckdb")
CKPT_DIR  = Path("checkpoints/absa/best")
BATCH     = 256   # inference batch size


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None,
                        help="Process only first N reviews (for testing)")
    parser.add_argument("--rebuild", action="store_true",
                        help="Drop and rebuild even if table exists")
    args = parser.parse_args()

    conn = duckdb.connect(str(DB_PATH))

    # Check if already done
    tables = {t[0] for t in conn.execute("SHOW TABLES").fetchall()}
    if "absa_labels" in tables and not args.rebuild:
        n = conn.execute("SELECT COUNT(*) FROM absa_labels").fetchone()[0]
        print(f"absa_labels 已存在 ({n:,} 行)，跳过。用 --rebuild 强制重建。")
        conn.close()
        return

    # Load reviews
    print("加载评论...")
    query = "SELECT review_id, hotel_id, comment, score, publish_date FROM reviews"
    if args.limit:
        query += f" LIMIT {args.limit}"
    rows = conn.execute(query).fetchall()
    print(f"  待推理: {len(rows):,} 条")

    # Load model
    print(f"\n加载 ABSA 模型: {CKPT_DIR}")
    engine = get_engine(CKPT_DIR)
    engine._load()
    print(f"  模型就绪，device={engine._dev}")

    # Run inference — PURE GPU loop, no DB writes (DuckDB row-insert is slow and
    # would block the GPU). Accumulate results in memory, bulk-insert at the end.
    print("\n开始推理（纯 GPU，结束后批量写入）...")
    t0 = time.time()
    all_rows: list = []   # (review_id, hotel_id, publish_date, score, aspect, sentiment)

    ids       = [r[0] for r in rows]
    hotel_ids = [r[1] for r in rows]
    texts     = [r[2] for r in rows]
    scores    = [r[3] for r in rows]
    dates     = [r[4] for r in rows]

    for i in tqdm(range(0, len(rows), BATCH), unit="batch"):
        batch_texts = texts[i:i+BATCH]
        batch_ids   = ids[i:i+BATCH]
        results = engine.predict(batch_texts, review_ids=batch_ids, batch_size=BATCH)

        for j, res in enumerate(results):
            idx = i + j
            sc = float(scores[idx]) if scores[idx] else None
            for asp, sent in res.labels:
                all_rows.append((res.review_id, hotel_ids[idx], dates[idx], sc, asp, sent))

    infer_elapsed = time.time() - t0
    print(f"\n推理完成: {len(rows):,} 条 → {len(all_rows):,} 个 aspect 标注  "
          f"({infer_elapsed:.0f}s, {len(rows)/infer_elapsed:.0f} 条/秒)")

    # Bulk insert via pandas DataFrame — DuckDB ingests Arrow zero-copy, ~1s for 1.5M rows.
    print("批量写入 DuckDB（DataFrame 零拷贝）...")
    t1 = time.time()
    import pandas as pd
    df_labels = pd.DataFrame(
        all_rows,
        columns=["review_id", "hotel_id", "publish_date", "score", "aspect", "sentiment"],
    )
    conn.execute("DROP TABLE IF EXISTS absa_labels")
    conn.register("df_labels_view", df_labels)   # explicit registration (version-safe)
    conn.execute("CREATE TABLE absa_labels AS SELECT * FROM df_labels_view")
    conn.unregister("df_labels_view")
    print(f"  写入耗时: {time.time()-t1:.1f}s")

    # Build indexes after all data is written
    print("建立索引...")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_abl_hotel  ON absa_labels(hotel_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_abl_aspect ON absa_labels(aspect)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_abl_date   ON absa_labels(publish_date)")

    n = conn.execute("SELECT COUNT(*) FROM absa_labels").fetchone()[0]
    print(f"  写入完成: {n:,} 行")

    # Quick sanity check
    print("\n各维度情感分布:")
    rows_check = conn.execute("""
        SELECT aspect,
               SUM(CASE WHEN sentiment=1  THEN 1 ELSE 0 END) as pos,
               SUM(CASE WHEN sentiment=-1 THEN 1 ELSE 0 END) as neg
        FROM absa_labels
        GROUP BY aspect ORDER BY pos+neg DESC
    """).fetchall()
    for asp, pos, neg in rows_check:
        total = pos + neg
        print(f"  {asp:<6}: 正{pos:>6,} 负{neg:>6,}  负面率{neg/total*100:.1f}%")

    conn.close()
    print(f"\n✓ absa_labels 索引构建完成，/aspects/timeseries 现在使用真实模型数据。")


if __name__ == "__main__":
    main()

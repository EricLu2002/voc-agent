"""
Build the review vector index (PDF 方向8) — run on the SERVER (GPU).

Embeds all reviews with bge-small-zh-v1.5 → FAISS IndexFlatIP (cosine via
L2-normalised vectors). Output transferred back to local for the Agentic RAG
vector strategy.

Server setup:
    pip install sentence-transformers faiss-cpu modelscope
    # download embedding model (no HF on server):
    python -c "from modelscope import snapshot_download; \
        snapshot_download('BAAI/bge-small-zh-v1.5', \
        local_dir='/root/models/bge-small-zh-v1.5')"
    export EMBED_MODEL=/root/models/bge-small-zh-v1.5
    python scripts/build_vector_index.py

Output (data/vector_index/): reviews.faiss, ids.npy, meta.json
Transfer back:
    scp -P 52092 -r root@<ip>:/root/voc-agent/data/vector_index data/

Runtime: ~5-10 min on 3090 for 414K short reviews.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import duckdb
import numpy as np

OUT_DIR    = Path("data/vector_index")
DB_PATH    = Path("data/voc.duckdb")
MIN_CHARS  = 20
BATCH      = 512


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="quick test on N reviews")
    parser.add_argument("--model", default=os.environ.get("EMBED_MODEL",
                                                          "BAAI/bge-small-zh-v1.5"))
    args = parser.parse_args()

    import faiss
    from sentence_transformers import SentenceTransformer

    print(f"加载评论...")
    conn = duckdb.connect(str(DB_PATH), read_only=True)
    q = f"SELECT review_id, comment FROM reviews WHERE LENGTH(comment) >= {MIN_CHARS}"
    if args.limit:
        q += f" LIMIT {args.limit}"
    rows = conn.execute(q).fetchall()
    conn.close()
    ids   = [r[0] for r in rows]
    texts = [r[1] for r in rows]
    print(f"  {len(texts):,} 条")

    print(f"加载 embedding 模型: {args.model}")
    model = SentenceTransformer(args.model)
    dim = model.get_sentence_embedding_dimension()
    print(f"  dim={dim}, device={model.device}")

    print("编码中...")
    t0 = time.time()
    embs = model.encode(
        texts, batch_size=BATCH, normalize_embeddings=True,
        show_progress_bar=True, convert_to_numpy=True,
    ).astype("float32")
    print(f"  编码完成: {embs.shape}  ({time.time()-t0:.0f}s)")

    print("构建 FAISS 索引 (IndexFlatIP)...")
    index = faiss.IndexFlatIP(dim)   # inner product on normalised = cosine
    index.add(embs)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(OUT_DIR / "reviews.faiss"))
    np.save(OUT_DIR / "ids.npy", np.array(ids, dtype=object))
    with open(OUT_DIR / "meta.json", "w", encoding="utf-8") as f:
        json.dump({"model": args.model, "dim": dim, "count": len(ids)},
                  f, ensure_ascii=False, indent=2)

    size_mb = (OUT_DIR / "reviews.faiss").stat().st_size / 1e6
    print(f"\n✓ 向量索引就绪: {OUT_DIR}  ({size_mb:.0f} MB, {len(ids):,} 向量)")
    print(f"  回传本地: scp -P 52092 -r root@<ip>:/root/voc-agent/data/vector_index data/")


if __name__ == "__main__":
    main()

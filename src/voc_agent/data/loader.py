"""Load comments.csv into DuckDB and build search indexes."""

from __future__ import annotations

import os
import time
from pathlib import Path

import duckdb


def get_db_path(config: dict | None = None) -> Path:
    if config:
        return Path(config["data"]["db_path"])
    return Path(os.environ.get("VOC_DB_PATH", "data/voc.duckdb"))


def get_csv_path(config: dict | None = None) -> Path:
    if config:
        return Path(config["data"]["csv_path"])
    return Path(os.environ.get("VOC_CSV_PATH", "data/comments.csv"))


def load_csv_to_duckdb(
    csv_path: Path | str | None = None,
    db_path: Path | str | None = None,
    config: dict | None = None,
    force: bool = False,
) -> duckdb.DuckDBPyConnection:
    """
    Import CSV into DuckDB, create FTS and helper indexes.
    Idempotent: skips if table already exists unless force=True.
    Returns an open connection.
    """
    csv_path = Path(csv_path) if csv_path else get_csv_path(config)
    db_path = Path(db_path) if db_path else get_db_path(config)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    conn = duckdb.connect(str(db_path))

    if not force:
        tables = conn.execute("SHOW TABLES").fetchall()
        if any(t[0] == "reviews" for t in tables):
            return conn

    print(f"Loading {csv_path} → {db_path} ...")
    t0 = time.time()

    conn.execute("DROP TABLE IF EXISTS reviews")
    conn.execute(f"""
        CREATE TABLE reviews AS
        SELECT
            _id              AS review_id,
            comment,
            CAST(hotel_id AS VARCHAR)  AS hotel_id,
            hotel_name,
            publish_date,
            publish_location,
            review_count,
            room_type,
            CAST(score AS DOUBLE)      AS score,
            stay_date,
            travel_type,
            CAST(useful_count AS INTEGER) AS useful_count,
            user_name
        FROM read_csv_auto('{csv_path}', header=true, quote='"', escape='"')
    """)

    row_count = conn.execute("SELECT COUNT(*) FROM reviews").fetchone()[0]
    print(f"  Loaded {row_count:,} rows in {time.time()-t0:.1f}s")

    # Basic indexes
    conn.execute("CREATE INDEX IF NOT EXISTS idx_hotel_id ON reviews(hotel_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_score   ON reviews(score)")

    # FTS via DuckDB full-text search extension
    try:
        conn.execute("INSTALL fts; LOAD fts;")
        conn.execute("""
            PRAGMA create_fts_index(
                'reviews', 'review_id', 'comment', 'hotel_name',
                overwrite=1
            )
        """)
        print("  FTS index built.")
    except Exception as e:
        print(f"  FTS index skipped ({e}); keyword search will use LIKE.")

    # Hotel stats summary table
    conn.execute("DROP TABLE IF EXISTS hotel_stats")
    conn.execute("""
        CREATE TABLE hotel_stats AS
        SELECT
            hotel_id,
            ANY_VALUE(hotel_name)  AS hotel_name,
            COUNT(*)               AS review_count,
            AVG(score)             AS avg_score,
            MIN(publish_date)      AS earliest_date,
            MAX(publish_date)      AS latest_date
        FROM reviews
        GROUP BY hotel_id
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_hs_hotel ON hotel_stats(hotel_id)")
    print(f"  hotel_stats: {conn.execute('SELECT COUNT(*) FROM hotel_stats').fetchone()[0]:,} hotels")

    return conn


def get_connection(config: dict | None = None) -> duckdb.DuckDBPyConnection:
    """Return an open read-write connection to the VOC database."""
    db_path = get_db_path(config)
    if not db_path.exists():
        raise RuntimeError(
            f"Database not found at {db_path}. Run: python scripts/setup_data.py"
        )
    return duckdb.connect(str(db_path))

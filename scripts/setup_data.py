"""
One-time data setup: load comments.csv → DuckDB.
Run after creating the conda env and installing dependencies.

Usage:
    conda activate voc-agent
    python scripts/setup_data.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Allow running from project root
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import yaml


def main():
    cfg_path = os.environ.get("VOC_CONFIG", "config/default.yaml")
    with open(cfg_path, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    from voc_agent.data.loader import load_csv_to_duckdb

    conn = load_csv_to_duckdb(config=config, force=False)
    count = conn.execute("SELECT COUNT(*) FROM reviews").fetchone()[0]
    hotels = conn.execute("SELECT COUNT(*) FROM hotel_stats").fetchone()[0]
    print(f"\n✓ Database ready: {count:,} reviews, {hotels:,} hotels")
    print(f"  DB path: {config['data']['db_path']}")
    conn.close()


if __name__ == "__main__":
    main()

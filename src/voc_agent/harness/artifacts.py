"""Artifact storage — save charts and tables produced by Calculator code."""

from __future__ import annotations

import json
import uuid
from pathlib import Path

ARTIFACT_DIR = Path("data/artifacts")


def save_artifact(data: dict) -> str:
    """Persist an artifact dict and return its ID."""
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    artifact_id = str(uuid.uuid4())[:8]
    path = ARTIFACT_DIR / f"{artifact_id}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"id": artifact_id, **data}, f, ensure_ascii=False, default=str)
    return artifact_id


def load_artifact(artifact_id: str) -> dict | None:
    path = ARTIFACT_DIR / f"{artifact_id}.json"
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)

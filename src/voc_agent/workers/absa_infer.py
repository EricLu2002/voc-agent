"""
ABSA inference engine — loads trained RoBERTa checkpoint and runs batch prediction.
Used by ABSAWorker and the offline aspect-timeseries indexer.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple

import numpy as np

ASPECTS = ["卫生", "服务", "位置", "设施", "餐饮", "性价比", "噪音", "停车"]
# class index → sentiment value
CLASS_TO_SENT = {0: -1, 1: 0, 2: 1}

DEFAULT_CKPT = Path("checkpoints/absa/best")


class ABSAResult(NamedTuple):
    review_id: str
    labels: list[tuple[str, int]]   # [("卫生", -1), ("服务", 1), ...]
    label_vector: list[int]          # 8-dim [-1/0/1]


class ABSAInferenceEngine:
    """
    Singleton-friendly inference engine.
    Lazy-loads model on first call; CPU-only for Mac, GPU on server.
    """

    def __init__(self, ckpt_dir: Path | str = DEFAULT_CKPT, device: str | None = None):
        self.ckpt_dir = Path(ckpt_dir)
        self._device = device
        self._model = None
        self._tokenizer = None
        self._ready = False

    # ── Lazy load ─────────────────────────────────────────────────────────────

    def _load(self) -> None:
        import torch
        import torch.nn as nn
        from transformers import AutoModel, AutoTokenizer

        if not self.ckpt_dir.exists():
            raise RuntimeError(
                f"ABSA checkpoint not found: {self.ckpt_dir}\n"
                "Run scripts/train_absa.py on the server first."
            )

        device_str = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._dev = torch.device(device_str)

        self._tokenizer = AutoTokenizer.from_pretrained(str(self.ckpt_dir))

        encoder = AutoModel.from_pretrained(str(self.ckpt_dir))
        hidden = encoder.config.hidden_size

        class _ABSAModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = encoder
                self.classifiers = nn.ModuleList([nn.Linear(hidden, 3)
                                                  for _ in range(len(ASPECTS))])
                self.dropout = nn.Dropout(0.1)

            def forward(self, input_ids, attention_mask, token_type_ids=None):
                out = self.encoder(input_ids=input_ids, attention_mask=attention_mask,
                                   token_type_ids=token_type_ids)
                cls = self.dropout(out.last_hidden_state[:, 0, :])
                logits = torch.stack([c(cls) for c in self.classifiers], dim=1)
                return logits  # [B, 8, 3]

        model = _ABSAModel()
        clf_weights = torch.load(self.ckpt_dir / "classifiers.pt",
                                 map_location=self._dev, weights_only=True)
        model.classifiers.load_state_dict(clf_weights)
        model = model.to(self._dev)
        model.eval()

        self._model = model
        self._ready = True

    # ── Public API ────────────────────────────────────────────────────────────

    def predict(
        self,
        texts: list[str],
        review_ids: list[str] | None = None,
        batch_size: int = 128,
        max_len: int = 128,
    ) -> list[ABSAResult]:
        """
        Predict aspect sentiments for a list of texts.
        Returns one ABSAResult per input text.
        """
        if not self._ready:
            self._load()

        import torch

        ids = review_ids or [""] * len(texts)
        results: list[ABSAResult] = []

        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            batch_ids   = ids[i:i + batch_size]

            enc = self._tokenizer(
                batch_texts,
                max_length=max_len,
                padding=True,
                truncation=True,
                return_tensors="pt",
            )
            enc = {k: v.to(self._dev) for k, v in enc.items()}

            with torch.no_grad():
                logits = self._model(**enc)          # [B, 8, 3]
                preds  = logits.argmax(dim=-1).cpu().numpy()  # [B, 8]

            for j, (rid, row) in enumerate(zip(batch_ids, preds)):
                vec    = [CLASS_TO_SENT[int(c)] for c in row]
                labels = [(asp, sent) for asp, sent in zip(ASPECTS, vec) if sent != 0]
                results.append(ABSAResult(review_id=rid, labels=labels, label_vector=vec))

        return results

    def predict_one(self, text: str, review_id: str = "") -> ABSAResult:
        return self.predict([text], [review_id])[0]

    @property
    def ready(self) -> bool:
        return self._ready


# Module-level singleton
_engine: ABSAInferenceEngine | None = None


def get_engine(ckpt_dir: Path | str = DEFAULT_CKPT) -> ABSAInferenceEngine:
    global _engine
    if _engine is None:
        _engine = ABSAInferenceEngine(ckpt_dir)
    return _engine

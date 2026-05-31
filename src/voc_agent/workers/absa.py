"""
ABSA Worker — uses trained RoBERTa checkpoint for aspect-level sentiment analysis.
M1 feature: replaces the stub with real inference.
"""

from __future__ import annotations

import time
from pathlib import Path

from voc_agent.orchestrator.state import SubTask, WorkerResult
from voc_agent.workers.absa_infer import ASPECTS, get_engine


class ABSAWorker:
    name = "absa"

    def __init__(self, ckpt_dir: str | Path = "checkpoints/absa/best"):
        self._ckpt_dir = Path(ckpt_dir)

    async def run(
        self,
        task: SubTask,
        ctx: dict,
        config: dict | None = None,
    ) -> WorkerResult:
        """
        Input (via ctx["prior_results"] from Retriever):
            reviews: list[dict] with "review_id" and "comment" keys

        Output:
            data: list[dict] — each review annotated with aspect labels
            evidence: list[dict] — negative-sentiment items as evidence
        """
        t0 = time.time()

        # Collect reviews from dependencies
        reviews: list[dict] = []
        for dep_data in ctx.get("prior_results", {}).values():
            if isinstance(dep_data, list):
                reviews.extend(dep_data)

        if not reviews:
            return WorkerResult(task_id=task.id, worker=self.name, success=True,
                                data=[], evidence=[],
                                latency_ms=(time.time() - t0) * 1000)

        # Load engine (lazy, cached)
        try:
            engine = get_engine(self._ckpt_dir)
        except RuntimeError as e:
            return WorkerResult(task_id=task.id, worker=self.name, success=False,
                                error=str(e))

        texts = [r.get("comment", "") for r in reviews]
        ids   = [r.get("review_id", "") for r in reviews]

        results = engine.predict(texts, review_ids=ids, batch_size=64)

        # Annotate reviews and collect negative evidence
        annotated = []
        evidence  = []
        focus_aspect = task.params.get("focus_aspect")

        for review, absa in zip(reviews, results):
            row = {**review, "absa_labels": absa.labels, "label_vector": absa.label_vector}
            annotated.append(row)

            # Emit as evidence if negative on the focus aspect (or any aspect)
            for asp, sent in absa.labels:
                if sent == -1:
                    if focus_aspect is None or asp == focus_aspect:
                        evidence.append({
                            "review_id":  absa.review_id,
                            "quote":      review.get("comment", "")[:100],
                            "hotel_id":   review.get("hotel_id"),
                            "hotel_name": review.get("hotel_name"),
                            "score":      review.get("score"),
                            "publish_date": review.get("publish_date"),
                            "aspect":     asp,
                            "sentiment":  sent,
                        })

        return WorkerResult(
            task_id=task.id,
            worker=self.name,
            success=True,
            data=annotated,
            evidence=evidence,
            latency_ms=(time.time() - t0) * 1000,
        )

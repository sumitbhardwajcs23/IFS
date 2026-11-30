"""Phase 9A: Multilingual Cross-Encoder Stage-2 Reranker."""

from __future__ import annotations

from typing import Any

from src.config import RERANKER_MODEL_NAME


class CrossEncoderReranker:
    """Stage-2 multilingual cross-encoder reranker over Stage-1 RRF candidates."""

    def __init__(
        self,
        model_name: str = RERANKER_MODEL_NAME,
        model: Any | None = None,
    ) -> None:
        self.model_name = model_name
        self._model = model

    @property
    def model(self) -> Any:
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name, max_length=160)
        return self._model

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        top_k: int = 10,
        rrf_blend_k: int = 60,
        blend_with_stage1: bool = True,
    ) -> list[dict[str, Any]]:
        """Score candidate passages with CrossEncoder and return top_k reranked results."""
        if not candidates or top_k <= 0:
            return []

        short_query = (query or "").strip()[:180]
        pairs = [
            (
                short_query,
                f"{c.get('heading', '')[:80]} | {c.get('ministry', '')[:60]} | {c.get('text', '')[:420]}",
            )
            for c in candidates
        ]
        try:
            import torch

            with torch.inference_mode():
                raw_scores = self.model.predict(pairs, batch_size=32, show_progress_bar=False)
        except ImportError:
            raw_scores = self.model.predict(pairs, batch_size=32, show_progress_bar=False)
        scores = [float(s) for s in raw_scores]

        scored_items: list[dict[str, Any]] = []
        for idx, (cand, ce_score) in enumerate(zip(candidates, scores), start=1):
            item = dict(cand)
            item["stage1_rank"] = cand.get("rank", idx)
            item["rerank_score"] = round(ce_score, 6)
            scored_items.append(item)

        # Assign pure Cross-Encoder rank
        by_ce = sorted(scored_items, key=lambda x: x["rerank_score"], reverse=True)
        for ce_rank, item in enumerate(by_ce, start=1):
            item["rerank_rank"] = ce_rank
            if blend_with_stage1:
                # Stage-2 RRF fusion preserves exact Stage-1 signals while promoting CE winners
                item["final_score"] = round(
                    1.0 / (rrf_blend_k + item["stage1_rank"]) + 1.5 / (rrf_blend_k + ce_rank),
                    6,
                )
            else:
                item["final_score"] = item["rerank_score"]

        final_sorted = sorted(
            by_ce,
            key=lambda x: (x["final_score"], x["rerank_score"]),
            reverse=True,
        )

        output: list[dict[str, Any]] = []
        for final_rank, item in enumerate(final_sorted[:top_k], start=1):
            item["rank"] = final_rank
            output.append(item)
        return output

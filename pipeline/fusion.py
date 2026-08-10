"""Dependency-light retrieval fusion primitives."""

from __future__ import annotations

from typing import Any


def reciprocal_rank_fusion(
    dense_results: list[dict[str, Any]],
    bm25_results: list[dict[str, Any]],
    rank_constant: int = 60,
) -> list[dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = {}
    scores: dict[str, float] = {}
    sources: dict[str, set[str]] = {}

    for source_name, results in (("dense", dense_results), ("bm25", bm25_results)):
        for rank, result in enumerate(results, start=1):
            chunk_id = result["id"]
            if chunk_id not in by_id:
                by_id[chunk_id] = dict(result)
            else:
                for key in ("bm25_score", "distance"):
                    if key in result:
                        by_id[chunk_id][key] = result[key]
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (rank_constant + rank)
            sources.setdefault(chunk_id, set()).add(source_name)

    fused = []
    for chunk_id, result in by_id.items():
        result["rrf_score"] = scores[chunk_id]
        membership = sources[chunk_id]
        result["retrieval_source"] = (
            "both" if len(membership) == 2 else next(iter(membership))
        )
        fused.append(result)
    fused.sort(key=lambda item: item["rrf_score"], reverse=True)
    return fused

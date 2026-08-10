"""Resilient hybrid retrieval with RRF fallback and optional neural reranking."""

from __future__ import annotations

import logging
from typing import Any

import config
from . import bm25_store, chroma_store, docstore, embedder, reranker
from .fusion import reciprocal_rank_fusion


logger = logging.getLogger(__name__)


def search(
    query: str,
    top_k: int = 5,
    filter_pdf_stems: list[str] | None = None,
) -> list[dict[str, Any]]:
    top_k = max(1, min(int(top_k), config.MAX_TOP_K))

    dense_results: list[dict[str, Any]] = []
    try:
        query_embedding = embedder.embed_query(query)
        if query_embedding:
            dense_results = chroma_store.query(
                query_embedding,
                config.VECTOR_CANDIDATES,
                filter_pdf_stems,
            )
        else:
            logger.warning("Dense query embedding was empty; continuing with BM25.")
    except Exception:
        logger.exception("Dense retrieval failed; continuing with BM25.")

    bm25_results: list[dict[str, Any]] = []
    try:
        bm25_results = bm25_store.query(
            query,
            config.BM25_CANDIDATES,
            filter_pdf_stems,
        )
    except Exception:
        logger.exception("BM25 retrieval failed; continuing with dense results.")

    merged = reciprocal_rank_fusion(dense_results, bm25_results)
    if not merged:
        return []

    for result in merged:
        chunk_data = docstore.get_chunk(result["id"])
        if chunk_data:
            result["raw_content"] = chunk_data.get(
                "raw_content", result.get("content", "")
            )
        else:
            logger.warning("Chunk ID %s is missing from docstore", result["id"])
            result["raw_content"] = result.get("content", "")

    logger.info(
        "Hybrid retrieval dense=%s bm25=%s unique=%s top_k=%s",
        len(dense_results),
        len(bm25_results),
        len(merged),
        top_k,
    )
    try:
        return reranker.rerank(
            query,
            merged,
            top_n=top_k,
            batch_size=config.RERANK_BATCH,
        )
    except Exception:
        logger.exception("Reranking failed; returning RRF-ranked results.")
        return merged[:top_k]

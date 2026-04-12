"""
hybrid_retriever.py — Tier 2: Hybrid Search Engine
Combines semantic (FAISS vector) + keyword (BM25) search, merged via
Reciprocal Rank Fusion (RRF), then re-ranked by a Cross-Encoder.

Why hybrid: semantic search finds conceptually similar chunks but can miss
exact policy terms ("COD limit", "Rs. 149", "minimum order"). BM25 catches
exact matches that embeddings generalise over. RRF merges both ranked lists
without needing score normalisation across incompatible scales.

Pipeline:
  query
    ├─ FAISS semantic search  → top-K candidates
    ├─ BM25 keyword search    → top-K candidates
    ├─ RRF merge              → unified ranked list
    └─ Cross-Encoder re-rank  → final top-k results with confidence scores
"""

from typing import Optional
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from src.config import (
    TOP_K_RESULTS,
    TOP_K_RETRIEVAL,
    RRF_K,
    RERANKER_MODEL,
    ENABLE_CROSS_ENCODER,
    SIMILARITY_THRESHOLD,
)
from src.vector_store import retrieve_chunks as faiss_retrieve


# ── Module-level caches ───────────────────────────────────────────────────────
_bm25_index:   Optional[BM25Okapi] = None
_bm25_corpus:  Optional[list[dict]] = None
_cross_encoder: Optional[CrossEncoder] = None


# ─────────────────────────────────────────────────────────────────────────────
# INDEX BUILDERS
# ─────────────────────────────────────────────────────────────────────────────

def build_bm25_index(collection: dict) -> None:
    """
    Build an in-memory BM25 index from all chunks in the metadata store.
    Called once after collection is loaded. BM25 tokenises on whitespace +
    lowercase — preserves exact terms like "Rs. 100", "COD", "cancellation".
    """
    global _bm25_index, _bm25_corpus
    metadata      = collection["metadata"]
    _bm25_corpus  = metadata
    tokenised     = [chunk["text"].lower().split() for chunk in metadata]
    _bm25_index   = BM25Okapi(tokenised)
    print(f"  [BM25] Index built over {len(metadata)} documents.")


def get_cross_encoder() -> CrossEncoder:
    """Load and cache the Cross-Encoder re-ranker model."""
    global _cross_encoder
    if _cross_encoder is None:
        print(f"  [CrossEncoder] Loading model: {RERANKER_MODEL}")
        _cross_encoder = CrossEncoder(RERANKER_MODEL)
    return _cross_encoder


# ─────────────────────────────────────────────────────────────────────────────
# INDIVIDUAL RETRIEVERS
# ─────────────────────────────────────────────────────────────────────────────

def _retrieve_semantic(query: str, collection: dict, top_k: int) -> list[dict]:
    """Semantic retrieval via FAISS cosine similarity."""
    return faiss_retrieve(query=query, collection=collection, top_k=top_k)


def _retrieve_bm25(query: str, top_k: int) -> list[dict]:
    """
    Keyword retrieval via BM25Okapi.
    Returns top_k chunks sorted by BM25 score. Chunks with zero score
    (no term overlap with query) are excluded — they add noise to RRF.
    """
    if _bm25_index is None or _bm25_corpus is None:
        return []

    tokenised_query = query.lower().split()
    scores          = _bm25_index.get_scores(tokenised_query)
    scored          = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:top_k]
    max_score       = scored[0][1] if scored and scored[0][1] > 0 else 1.0

    results = []
    for idx, score in scored:
        if score <= 0:
            break
        chunk = _bm25_corpus[idx]
        results.append({
            "text":       chunk["text"],
            "metadata":   chunk,
            "similarity": round(score / max_score, 4),
            "bm25_score": round(float(score), 4),
        })
    return results


# ─────────────────────────────────────────────────────────────────────────────
# RECIPROCAL RANK FUSION
# ─────────────────────────────────────────────────────────────────────────────

def _reciprocal_rank_fusion(
    semantic_results: list[dict],
    bm25_results:     list[dict],
    top_k:            int,
) -> list[dict]:
    """
    Merge two ranked lists using Reciprocal Rank Fusion.

    RRF score(d) = Σ 1 / (RRF_K + rank(d))  for each list the doc appears in.

    Documents are matched by the first 120 chars of their text as a stable key.
    This is rank-based (not score-based), so cosine and BM25 scale differences
    are irrelevant — only relative ordering matters.
    """
    rrf_scores: dict[str, dict] = {}

    def _key(chunk: dict) -> str:
        return chunk["text"][:120]

    for rank, chunk in enumerate(semantic_results, start=1):
        k = _key(chunk)
        if k not in rrf_scores:
            rrf_scores[k] = {"chunk": chunk, "rrf_score": 0.0,
                             "semantic_rank": None, "bm25_rank": None}
        rrf_scores[k]["rrf_score"]    += 1.0 / (RRF_K + rank)
        rrf_scores[k]["semantic_rank"] = rank

    for rank, chunk in enumerate(bm25_results, start=1):
        k = _key(chunk)
        if k not in rrf_scores:
            rrf_scores[k] = {"chunk": chunk, "rrf_score": 0.0,
                             "semantic_rank": None, "bm25_rank": None}
        rrf_scores[k]["rrf_score"] += 1.0 / (RRF_K + rank)
        rrf_scores[k]["bm25_rank"]  = rank

    merged = sorted(rrf_scores.values(), key=lambda x: x["rrf_score"], reverse=True)

    results = []
    for entry in merged[:top_k]:
        chunk = entry["chunk"].copy()
        chunk["rrf_score"]      = round(entry["rrf_score"], 6)
        chunk["semantic_rank"]  = entry["semantic_rank"]
        chunk["bm25_rank"]      = entry["bm25_rank"]
        results.append(chunk)
    return results


# ─────────────────────────────────────────────────────────────────────────────
# CROSS-ENCODER RE-RANKER
# ─────────────────────────────────────────────────────────────────────────────

def _rerank(query: str, candidates: list[dict]) -> list[dict]:
    """
    Re-rank candidates using a Cross-Encoder.

    Cross-Encoders process (query, passage) pairs jointly, giving much higher
    relevance accuracy than bi-encoder cosine similarity — at the cost of
    being too slow for full-corpus search (which is why we pre-filter with
    FAISS+BM25 first, then re-rank only the top candidates).

    Output scores are raw logits from ms-marco model, mapped to 0.0–1.0
    via sigmoid so they can be compared against SIMILARITY_THRESHOLD.
    """
    if not candidates:
        return []

    if not ENABLE_CROSS_ENCODER:
        # Render free instances can be memory constrained; keep RRF ordering.
        return sorted(candidates, key=lambda x: x.get("similarity", 0.0), reverse=True)

    try:
        ce       = get_cross_encoder()
        pairs    = [(query, c["text"]) for c in candidates]
        scores   = ce.predict(pairs)                   # Raw logits (unbounded)
    except Exception as exc:
        print(f"  [CrossEncoder] Re-rank disabled due to runtime error: {exc}")
        return sorted(candidates, key=lambda x: x.get("similarity", 0.0), reverse=True)

    # Sigmoid maps logits to 0–1 probability of relevance
    import math
    def sigmoid(x: float) -> float:
        return 1.0 / (1.0 + math.exp(-x))

    ranked = sorted(
        zip(candidates, scores),
        key=lambda x: x[1],
        reverse=True,
    )

    results = []
    for chunk, raw_score in ranked:
        chunk = chunk.copy()
        chunk["similarity"]  = round(sigmoid(float(raw_score)), 4)  # Confidence
        chunk["rerank_score"] = round(float(raw_score), 4)          # Raw logit kept for debug
        results.append(chunk)
    return results


# ─────────────────────────────────────────────────────────────────────────────
# PUBLIC INTERFACE
# ─────────────────────────────────────────────────────────────────────────────

def hybrid_retrieve(
    query:      str,
    collection: dict,
    top_k:      int = TOP_K_RESULTS,
) -> list[dict]:
    """
    Full Tier 2 retrieval pipeline:
      1. FAISS semantic search  (TOP_K_RETRIEVAL candidates)
      2. BM25 keyword search    (TOP_K_RETRIEVAL candidates)
      3. RRF merge              (top_k * 2 candidates)
      4. Cross-Encoder re-rank  (final top_k results)

    Returns chunks sorted by cross-encoder confidence (similarity field).
    Each result carries: text, metadata, similarity, rrf_score, rerank_score,
    semantic_rank, bm25_rank for full retrieval transparency.
    """
    semantic = _retrieve_semantic(query, collection, top_k=TOP_K_RETRIEVAL)
    bm25     = _retrieve_bm25(query, top_k=TOP_K_RETRIEVAL)
    merged   = _reciprocal_rank_fusion(semantic, bm25, top_k=top_k * 2)
    reranked = _rerank(query, merged)
    return reranked[:top_k]

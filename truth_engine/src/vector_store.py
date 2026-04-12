"""
vector_store.py — FAISS Persistence Layer
Uses faiss-cpu (pre-built Windows wheels) instead of ChromaDB.
Metadata stored in a parallel JSON file since FAISS is vector-only.
"""

import json
import numpy as np
import faiss
from pathlib import Path
from typing import Optional
from sentence_transformers import SentenceTransformer

from src.config import (
    FAISS_DIR,
    FAISS_INDEX_PATH,
    FAISS_META_PATH,
    EMBEDDING_MODEL,
    TOP_K_RESULTS,
    SIMILARITY_THRESHOLD,
)
from src.ingestor import ChunkWithMetadata

# ── Module-level model cache (load once per process) ─────────────────────────
_embedding_model: Optional[SentenceTransformer] = None


def get_embedding_model() -> SentenceTransformer:
    """Load and cache the sentence-transformer model."""
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = SentenceTransformer(EMBEDDING_MODEL)
    return _embedding_model


def _embed(texts: list[str]) -> np.ndarray:
    """Return L2-normalised embeddings as float32 numpy array."""
    model = get_embedding_model()
    embeddings = model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
    embeddings = embeddings.astype(np.float32)
    # Normalise so inner-product == cosine similarity
    faiss.normalize_L2(embeddings)
    return embeddings


# ─────────────────────────────────────────────────────────────────────────────
# BUILD
# ─────────────────────────────────────────────────────────────────────────────

def build_vector_store(chunks: list[ChunkWithMetadata]) -> dict:
    """
    Embed all chunks, build a FAISS IndexFlatIP, and persist to disk.
    Returns a dict with 'index' and 'metadata' keys.
    """
    FAISS_DIR.mkdir(parents=True, exist_ok=True)

    texts = [c["text"] for c in chunks]
    print(f"  [VectorStore] Embedding {len(texts)} chunks...")
    embeddings = _embed(texts)

    dim   = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    faiss.write_index(index, str(FAISS_INDEX_PATH))

    metadata_store = [
        {
            "text":        c["text"],
            "chunk_id":    c.get("chunk_id", str(i)),
            "source":      c.get("source"),
            "priority":    c.get("priority"),
            "type":        c.get("type"),
            "label":       c.get("label"),
            "origin_file": c.get("origin_file"),
            "section":     c.get("section"),
            "archived":    c.get("archived"),
            "ticket_id":   c.get("ticket_id"),
            "date":        c.get("date"),
        }
        for i, c in enumerate(chunks)
    ]
    FAISS_META_PATH.write_text(json.dumps(metadata_store, indent=2), encoding="utf-8")
    print(f"  [VectorStore] FAISS index built. {index.ntotal} vectors stored.")
    return {"index": index, "metadata": metadata_store}


# ─────────────────────────────────────────────────────────────────────────────
# LOAD
# ─────────────────────────────────────────────────────────────────────────────

def load_existing_collection() -> Optional[dict]:
    """Load persisted FAISS index and metadata from disk."""
    if not FAISS_INDEX_PATH.exists() or not FAISS_META_PATH.exists():
        return None
    try:
        index    = faiss.read_index(str(FAISS_INDEX_PATH))
        metadata = json.loads(FAISS_META_PATH.read_text(encoding="utf-8"))
        print(f"  [VectorStore] Loaded FAISS index ({index.ntotal} vectors).")
        return {"index": index, "metadata": metadata}
    except Exception as exc:
        print(f"  [VectorStore] Load failed: {exc}")
        return None


def collection_exists() -> bool:
    """Return True if a persisted index exists on disk."""
    return FAISS_INDEX_PATH.exists() and FAISS_META_PATH.exists()


# ─────────────────────────────────────────────────────────────────────────────
# RETRIEVAL
# ─────────────────────────────────────────────────────────────────────────────

def retrieve_chunks(
    query: str,
    collection: dict,
    top_k: int = TOP_K_RESULTS,
    min_priority: Optional[int] = None,
) -> list[dict]:
    """
    Query the FAISS index and return ranked chunks with similarity scores.
    Filters by priority metadata post-retrieval (FAISS is vector-only).
    """
    index    = collection["index"]
    metadata = collection["metadata"]

    query_vec = _embed([query])
    search_k  = top_k * 4 if min_priority else top_k * 3
    scores, indices = index.search(query_vec, min(search_k, index.ntotal))

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        meta = metadata[idx]
        if min_priority and meta.get("priority", 99) > min_priority:
            continue
        results.append({
            "text":       meta["text"],
            "metadata":   meta,
            "similarity": round(float(score), 4),
        })
        if len(results) >= top_k:
            break

    results.sort(
        key=lambda x: (x["similarity"], -x["metadata"].get("priority", 99)),
        reverse=True,
    )
    return results

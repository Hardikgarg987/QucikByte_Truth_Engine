"""
rag_engine.py — Core RAG Q&A Pipeline (Tier 3 — Truth Resolver)
Tier 3 additions vs Tier 2:
  - Runs conflict_detector on every retrieved chunk set
  - Conflicts are embedded in the RAGResponse and surfaced to all outputs
  - LLM context includes explicit conflict warnings so it cannot follow
    deprecated Source C values even if they appear in retrieved chunks
"""

from typing import Optional

from src.config import SIMILARITY_THRESHOLD, TOP_K_RESULTS
from src.hybrid_retriever import hybrid_retrieve
from src.llm_router import generate_answer
from src.conflict_detector import detect_conflicts, ConflictReport


# ─────────────────────────────────────────────────────────────────────────────
# RESPONSE SCHEMA
# ─────────────────────────────────────────────────────────────────────────────

RAGResponse = dict
# New Tier 3 fields added to schema:
# {
#   ...all Tier 2 fields...
#   "conflicts":        list[dict],   # Serialised ConflictReport objects
#   "conflict_count":   int,
# }


# ─────────────────────────────────────────────────────────────────────────────
# MAIN QUERY HANDLER
# ─────────────────────────────────────────────────────────────────────────────

def query(
    user_query:  str,
    collection:  dict,
    provider:    str,
    api_key:     Optional[str] = None,
    top_k:       int = TOP_K_RESULTS,
) -> RAGResponse:
    """
    Full Tier 3 RAG pipeline:
      1. Hybrid retrieval (FAISS + BM25 + RRF + Cross-Encoder)
      2. Confidence gate
      3. Conflict detection across retrieved chunks
      4. Context formatting — conflicts injected as explicit warnings
      5. LLM generation
      6. Package RAGResponse with conflict reports
    """
    user_query = user_query.strip()
    if not user_query:
        return _build_error_response(user_query, "Empty query received.")

    # ── Stage 1: Hybrid retrieval ─────────────────────────────────────────────
    retrieved_chunks = hybrid_retrieve(
        query=user_query, collection=collection, top_k=top_k,
    )

    if not retrieved_chunks:
        return _build_refusal_response(
            query=user_query,
            reason="No chunks retrieved. Knowledge base may be empty.",
            confidence=0.0,
        )

    # ── Stage 2: Confidence gate ──────────────────────────────────────────────
    max_confidence = max(c["similarity"] for c in retrieved_chunks)
    if max_confidence < SIMILARITY_THRESHOLD:
        return _build_refusal_response(
            query=user_query,
            reason=(
                f"Top confidence was {max_confidence:.3f}, "
                f"below threshold {SIMILARITY_THRESHOLD}. "
                "I don't have reliable information on this topic in the knowledge base."
            ),
            confidence=max_confidence,
            retrieved_chunks=retrieved_chunks,
        )

    # ── Stage 3: Conflict detection ───────────────────────────────────────────
    # Run detector on ALL retrieved chunks — not just the top one.
    # A conflict between chunk #3 and chunk #5 is still a real conflict.
    conflicts: list[ConflictReport] = detect_conflicts(retrieved_chunks)

    # ── Stage 4: Context formatting with conflict warnings ────────────────────
    formatted_context = _format_context_for_llm(retrieved_chunks, conflicts)

    # ── Stage 5: LLM generation ───────────────────────────────────────────────
    answer = generate_answer(
        provider=provider,
        user_query=user_query,
        context=formatted_context,
        api_key=api_key,
    )

    # ── Stage 6: Package response ─────────────────────────────────────────────
    return {
        "query":            user_query,
        "answer":           answer,
        "confidence":       round(max_confidence, 4),
        "citations":        _extract_citations(retrieved_chunks),
        "retrieved_chunks": retrieved_chunks,
        "conflicts":        [c.to_dict() for c in conflicts],
        "conflict_count":   len(conflicts),
        "low_confidence":   False,
        "refused":          False,
    }


# ─────────────────────────────────────────────────────────────────────────────
# CONTEXT FORMATTER — Tier 3 version injects conflict warnings
# ─────────────────────────────────────────────────────────────────────────────

def _format_context_for_llm(
    chunks: list[dict],
    conflicts: list[ConflictReport],
) -> str:
    """
    Format retrieved chunks with explicit conflict warnings injected at the top.

    Why inject conflicts into context: the LLM sees Source C chunks alongside
    Source A chunks. Without explicit warnings, it might synthesise an answer
    that blends both — silently using the wrong (deprecated) value. Injecting
    conflict warnings forces the LLM to acknowledge and reject the lower-priority
    value even if it appears in the retrieved context.
    """
    parts = []

    # Inject conflict block FIRST so LLM reads it before the chunks
    if conflicts:
        conflict_block = "⚠ CONFLICT WARNINGS — Read before answering:\n"
        for c in conflicts:
            conflict_block += (
                f"  CONFLICT [{c.conflict_type.upper()}]: {c.topic}\n"
                f"    Source {c.source_winner} [Priority {c.winner_priority}] = {c.winner_value}  ← USE THIS\n"
                f"    Source {c.source_loser}  [Priority {c.loser_priority}] = {c.loser_value}  ← IGNORE (deprecated)\n"
            )
        conflict_block += "\nApply Source A values in all conflicts above. Do not use the overridden values.\n"
        parts.append(conflict_block)

    # Then append the chunks with their metadata
    for i, chunk in enumerate(chunks, start=1):
        meta     = chunk["metadata"]
        label    = meta.get("label", "Unknown Source")
        source   = meta.get("source", "?")
        priority = meta.get("priority", 9)
        conf     = chunk["similarity"]
        archived = meta.get("archived", "false")

        archived_tag = "  ⚠ ARCHIVED — values may be deprecated" if archived == "true" else ""
        header = (
            f"[{i}] Source {source} — {label} "
            f"| Priority: {priority} "
            f"| Confidence: {conf:.3f}"
            f"{archived_tag}"
        )
        parts.append(f"{header}\n{chunk['text']}")

    return "\n\n---\n\n".join(parts)


# ─────────────────────────────────────────────────────────────────────────────
# CITATION EXTRACTOR
# ─────────────────────────────────────────────────────────────────────────────

def _extract_citations(chunks: list[dict]) -> list[dict]:
    """Deduplicated citations sorted by priority."""
    seen: set[str] = set()
    citations: list[dict] = []
    for chunk in chunks:
        meta   = chunk["metadata"]
        source = meta.get("source", "?")
        if source not in seen:
            seen.add(source)
            citations.append({
                "source":       source,
                "label":        meta.get("label", "Unknown"),
                "priority":     meta.get("priority", 9),
                "similarity":   chunk["similarity"],
                "text_snippet": chunk["text"][:200] + "..." if len(chunk["text"]) > 200 else chunk["text"],
            })
    citations.sort(key=lambda c: c["priority"])
    return citations


# ─────────────────────────────────────────────────────────────────────────────
# RESPONSE BUILDERS
# ─────────────────────────────────────────────────────────────────────────────

def _build_refusal_response(
    query: str, reason: str, confidence: float,
    retrieved_chunks: Optional[list] = None,
) -> RAGResponse:
    return {
        "query":            query,
        "answer":           f"I don't have reliable information on this topic in the knowledge base. {reason}",
        "confidence":       round(confidence, 4),
        "citations":        [],
        "retrieved_chunks": retrieved_chunks or [],
        "conflicts":        [],
        "conflict_count":   0,
        "low_confidence":   True,
        "refused":          True,
    }


def _build_error_response(query: str, error_msg: str) -> RAGResponse:
    return {
        "query":            query,
        "answer":           f"[Pipeline Error] {error_msg}",
        "confidence":       0.0,
        "citations":        [],
        "retrieved_chunks": [],
        "conflicts":        [],
        "conflict_count":   0,
        "low_confidence":   True,
        "refused":          True,
    }


# ─────────────────────────────────────────────────────────────────────────────
# OUTPUT FORMATTERS
# ─────────────────────────────────────────────────────────────────────────────

def format_response_cli(response: RAGResponse) -> str:
    """Format RAGResponse as CLI string with conflict block."""
    lines = [
        "=" * 70,
        f"QUERY:      {response['query']}",
        f"CONFIDENCE: {response['confidence']:.3f}",
    ]

    if response.get("conflict_count", 0) > 0:
        lines.append("-" * 70)
        lines.append(f"CONFLICTS DETECTED: {response['conflict_count']}")
        for c in response["conflicts"]:
            lines.append(
                f"  ⚠  CONFLICT DETECTED\n"
                f"     Topic     : {c['topic']}\n"
                f"     Source {c['authoritative']['source']} [Priority {c['authoritative'].get('priority','?')}] states : {c['authoritative']['value']}\n"
                f"     Source {c['conflicting']['source']}  states : {c['conflicting']['value']}\n"
                f"     → {c['resolution']}"
            )

    lines.append("-" * 70)
    lines.append(f"ANSWER:\n{response['answer']}")

    if response["citations"]:
        lines.append("-" * 70)
        lines.append("CITATIONS:")
        for cit in response["citations"]:
            lines.append(
                f"  [{cit['source']}] {cit['label']} "
                f"(Priority {cit['priority']}, Confidence {cit['similarity']:.3f})"
            )

    if response.get("refused"):
        lines.append("-" * 70)
        lines.append("⚠  Response REFUSED — confidence below threshold.")

    lines.append("=" * 70)
    return "\n".join(lines)


def format_response_json(response: RAGResponse) -> dict:
    """JSON-serialisable RAGResponse including conflicts."""
    return {
        "query":          response["query"],
        "answer":         response["answer"],
        "confidence":     response["confidence"],
        "refused":        response["refused"],
        "low_confidence": response["low_confidence"],
        "conflict_count": response.get("conflict_count", 0),
        "conflicts":      response.get("conflicts", []),
        "citations": [
            {"source": c["source"], "label": c["label"], "priority": c["priority"]}
            for c in response["citations"]
        ],
    }

"""
ingestor.py — Multi-Format Document Ingestor
Handles Source A (.txt/PDF-sim), Source B (.json), Source C (.md).
Every chunk exits this module carrying immutable priority metadata.

Design principle: metadata is the source of truth for authority —
NOT the LLM prompt. This prevents hallucinated priority overrides.
"""

import json
import re
from pathlib import Path
from typing import Generator

from src.config import (
    SOURCE_A_PATH, SOURCE_B_PATH, SOURCE_C_PATH,
    SOURCE_REGISTRY, CHUNK_OVERLAP_CHARS, MIN_CHUNK_CHARS,
)


# ── Type alias for a chunk with metadata ──────────────────────────────────────
ChunkWithMetadata = dict  # {"text": str, "source": str, "priority": int, ...}


# ─────────────────────────────────────────────────────────────────────────────
# TABLE EXTRACTION — Source A specific
# ─────────────────────────────────────────────────────────────────────────────

def extract_table_rows(raw_text: str) -> list[ChunkWithMetadata]:
    """
    Extract rows from the plain-text specification table in Source A.

    Why separate table extraction: table rows contain the most critical
    numeric specs (prices, limits, timelines). Embedding them as individual
    chunks ensures they surface on targeted numeric queries rather than
    being diluted inside large section chunks.

    Returns one chunk per data row (skips header/separator lines).
    """
    table_chunks: list[ChunkWithMetadata] = []
    source_meta = SOURCE_REGISTRY["A"]

    # Locate the table block between the header row and the end of the section
    table_pattern = re.compile(
        r"(Component\s*\|.*?)(?=\n\d+\.|\Z)", re.DOTALL
    )
    table_match = table_pattern.search(raw_text)
    if not table_match:
        return table_chunks

    table_text = table_match.group(1)
    lines = table_text.strip().splitlines()

    for line in lines:
        # Skip header row and separator rows (contain only dashes/pipes)
        stripped = line.strip()
        if not stripped or set(stripped.replace("|", "").replace("-", "").strip()) == set():
            continue
        if stripped.startswith("Component") or stripped.startswith("---"):
            continue

        parts = [p.strip() for p in stripped.split("|")]
        if len(parts) < 3:
            continue

        # Reconstruct a natural-language sentence so embeddings are meaningful
        component, spec, tolerance, *rest = parts
        interval = rest[0] if rest else "—"
        chunk_text = (
            f"Specification — {component}: "
            f"Value is {spec}, tolerance {tolerance}, interval {interval}."
        )

        if len(chunk_text) < MIN_CHUNK_CHARS:
            continue

        table_chunks.append({
            "text":          chunk_text,
            "source":        source_meta["source"],
            "priority":      source_meta["priority"],
            "type":          "table_row",
            "label":         source_meta["label"],
            "origin_file":   SOURCE_A_PATH.name,
            "section":       "Component Specification Table",
        })

    return table_chunks


# ─────────────────────────────────────────────────────────────────────────────
# SOURCE A — Technical Manual (PDF-simulated as .txt)
# Chunking strategy: split by numbered section header, preserve table rows
# ─────────────────────────────────────────────────────────────────────────────

def ingest_source_a() -> list[ChunkWithMetadata]:
    """
    Ingest the Technical Manual (Source A, Priority 1).

    Chunking: split on top-level section headers (e.g. "1. SYSTEM OVERVIEW").
    Table rows are extracted separately and appended as individual chunks.
    Each chunk receives source="A", priority=1 in metadata.
    """
    raw_text = SOURCE_A_PATH.read_text(encoding="utf-8")
    source_meta = SOURCE_REGISTRY["A"]
    chunks: list[ChunkWithMetadata] = []

    # Split on section headers like "1. SECTION TITLE\n---..."
    section_pattern = re.compile(r"\n(\d+\.\s+[A-Z][^\n]+)\n[-─=]+", re.MULTILINE)
    section_splits = section_pattern.split(raw_text)

    # section_splits alternates: [preamble, title, body, title, body, ...]
    # Pair titles with their bodies
    i = 1
    while i < len(section_splits) - 1:
        section_title = section_splits[i].strip()
        section_body  = section_splits[i + 1].strip() if i + 1 < len(section_splits) else ""
        i += 2

        if len(section_body) < MIN_CHUNK_CHARS:
            continue

        # Split long sections into overlapping sub-chunks
        for sub_chunk_text in _sliding_window_chunks(section_body, window=1200):
            if len(sub_chunk_text) < MIN_CHUNK_CHARS:
                continue
            chunks.append({
                "text":        f"[{section_title}]\n{sub_chunk_text}",
                "source":      source_meta["source"],
                "priority":    source_meta["priority"],
                "type":        "manual_section",
                "label":       source_meta["label"],
                "origin_file": SOURCE_A_PATH.name,
                "section":     section_title,
            })

    # Append table rows as dedicated chunks
    chunks.extend(extract_table_rows(raw_text))
    return chunks


# ─────────────────────────────────────────────────────────────────────────────
# SOURCE B — Support Logs (JSON)
# Chunking strategy: one chunk per log entry (already granular)
# ─────────────────────────────────────────────────────────────────────────────

def ingest_source_b() -> list[ChunkWithMetadata]:
    """
    Ingest Support Logs (Source B, Priority 2).

    Each JSON ticket becomes one chunk. Fields are serialised into
    natural language so the embedding model captures full semantics.
    ticket_id and date are surfaced in metadata for audit traceability.
    """
    raw_json = SOURCE_B_PATH.read_text(encoding="utf-8")
    logs: list[dict] = json.loads(raw_json)
    source_meta = SOURCE_REGISTRY["B"]
    chunks: list[ChunkWithMetadata] = []

    for entry in logs:
        ticket_id  = entry.get("ticket_id", "UNKNOWN")
        date       = entry.get("date", "")
        aircraft   = entry.get("aircraft", "")
        issue      = entry.get("issue", "")
        resolution = entry.get("resolution", "")
        notes      = entry.get("notes", "")
        technician = entry.get("technician", "")

        chunk_text = (
            f"Support Log {ticket_id} ({date}) — Aircraft: {aircraft}. "
            f"Issue: {issue} "
            f"Resolution: {resolution} "
            f"Technician notes: {notes} "
            f"Performed by: {technician}."
        )

        if len(chunk_text) < MIN_CHUNK_CHARS:
            continue

        chunks.append({
            "text":        chunk_text,
            "source":      source_meta["source"],
            "priority":    source_meta["priority"],
            "type":        "support_log",
            "label":       source_meta["label"],
            "origin_file": SOURCE_B_PATH.name,
            "ticket_id":   ticket_id,
            "date":        date,
        })

    return chunks


# ─────────────────────────────────────────────────────────────────────────────
# SOURCE C — Legacy Wiki (Markdown)
# Chunking strategy: split by markdown header (## H2 level)
# ─────────────────────────────────────────────────────────────────────────────

def ingest_source_c() -> list[ChunkWithMetadata]:
    """
    Ingest Legacy Wiki (Source C, Priority 3).

    Chunking: split on ## H2 markdown headers.
    Each chunk is marked archived=True so Tier 3 conflict detection
    can immediately flag Source C content without re-parsing.
    """
    raw_text = SOURCE_C_PATH.read_text(encoding="utf-8")
    source_meta = SOURCE_REGISTRY["C"]
    chunks: list[ChunkWithMetadata] = []

    # Split on H2 headers
    sections = re.split(r"\n## ", raw_text)

    for section in sections:
        if not section.strip():
            continue

        lines = section.strip().splitlines()
        section_title = lines[0].lstrip("#").strip() if lines else "Unknown Section"
        section_body  = "\n".join(lines[1:]).strip()

        if len(section_body) < MIN_CHUNK_CHARS:
            continue

        for sub_chunk_text in _sliding_window_chunks(section_body, window=1000):
            if len(sub_chunk_text) < MIN_CHUNK_CHARS:
                continue
            chunks.append({
                "text":        f"[Wiki: {section_title}]\n{sub_chunk_text}",
                "source":      source_meta["source"],
                "priority":    source_meta["priority"],
                "type":        "wiki_section",
                "label":       source_meta["label"],
                "origin_file": SOURCE_C_PATH.name,
                "section":     section_title,
                "archived":    "true",   # ChromaDB metadata must be str/int/float/bool
            })

    return chunks


# ─────────────────────────────────────────────────────────────────────────────
# UNIFIED INGESTOR
# ─────────────────────────────────────────────────────────────────────────────

def ingest_all_sources() -> list[ChunkWithMetadata]:
    """
    Run all three ingestors and return a single merged list of chunks.
    Chunk IDs are assigned here to guarantee global uniqueness.
    """
    all_chunks: list[ChunkWithMetadata] = []

    print("  [Ingestor] Source A (Technical Manual)...")
    all_chunks.extend(ingest_source_a())

    print("  [Ingestor] Source B (Support Logs)...")
    all_chunks.extend(ingest_source_b())

    print("  [Ingestor] Source C (Legacy Wiki)...")
    all_chunks.extend(ingest_source_c())

    # Assign stable unique IDs — used as ChromaDB document IDs
    for idx, chunk in enumerate(all_chunks):
        chunk["chunk_id"] = f"chunk_{idx:04d}"

    print(f"  [Ingestor] Total chunks produced: {len(all_chunks)}")
    return all_chunks


# ─────────────────────────────────────────────────────────────────────────────
# UTILITY
# ─────────────────────────────────────────────────────────────────────────────

def _sliding_window_chunks(text: str, window: int = 1000) -> Generator[str, None, None]:
    """
    Yield overlapping text windows to prevent information loss at chunk boundaries.
    Overlap size is defined by CHUNK_OVERLAP_CHARS in config.
    """
    start = 0
    text_len = len(text)
    while start < text_len:
        end = min(start + window, text_len)
        yield text[start:end]
        if end == text_len:
            break
        # Step forward by (window - overlap) so adjacent chunks share context
        start += window - CHUNK_OVERLAP_CHARS

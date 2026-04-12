"""
config.py — Truth Engine Global Configuration
All constants are defined here. No magic numbers anywhere else in the codebase.
"""

import os
from pathlib import Path

# ── Directory layout ──────────────────────────────────────────────────────────
ROOT_DIR        = Path(__file__).parent.parent   # project root (one level above src/)
DATA_DIR        = ROOT_DIR / "data"
FAISS_DIR       = ROOT_DIR / "faiss_store"
FAISS_INDEX_PATH = ROOT_DIR / "faiss_store" / "index.faiss"
FAISS_META_PATH  = ROOT_DIR / "faiss_store" / "metadata.json"

# ── Source file paths ─────────────────────────────────────────────────────────
SOURCE_A_PATH   = DATA_DIR / "technical_manual.txt"
SOURCE_B_PATH   = DATA_DIR / "support_logs.json"
SOURCE_C_PATH   = DATA_DIR / "legacy_wiki.md"

# ── Source authority metadata (immutable hierarchy) ───────────────────────────
# These values are burned into every chunk at ingestion — never derived from prompts.
SOURCE_REGISTRY = {
    "A": {"source": "A", "priority": 1, "type": "manual",   "label": "QuickBite Policy Manual (v5)"},
    "B": {"source": "B", "priority": 2, "type": "support",  "label": "Customer Support Tickets"},
    "C": {"source": "C", "priority": 3, "type": "wiki",     "label": "Help Wiki (2021 — Archived)"},
}

# ── Embedding model (local, no API key) ───────────────────────────────────────
EMBEDDING_MODEL         = "all-MiniLM-L6-v2"

# ── Cross-Encoder re-ranker model ─────────────────────────────────────────────
# ms-marco is trained on passage relevance — ideal for technical Q&A re-ranking
RERANKER_MODEL          = "cross-encoder/ms-marco-MiniLM-L-6-v2"
ENABLE_CROSS_ENCODER   = os.getenv("ENABLE_CROSS_ENCODER", "true").strip().lower() == "true"

# ── Retrieval settings ────────────────────────────────────────────────────────
TOP_K_RESULTS           = 5       # Final results returned to user after re-ranking
TOP_K_RETRIEVAL         = 15      # Candidates fetched before re-ranking (must be > TOP_K_RESULTS)
SIMILARITY_THRESHOLD    = 0.40    # Below this → refuse to answer (applied after re-ranking)
RRF_K                   = 60      # Reciprocal Rank Fusion smoothing constant

# ── Chunking settings ─────────────────────────────────────────────────────────
CHUNK_OVERLAP_CHARS     = 80
MIN_CHUNK_CHARS         = 60

# ── LLM provider options ──────────────────────────────────────────────────────
LLM_PROVIDERS           = ["Gemini", "Groq"]
DEFAULT_LLM_PROVIDER    = "Gemini"

GEMINI_MODEL            = "gemini-2.5-flash"
GROQ_MODEL              = "llama-3.1-8b-instant"

# ── Answer prompt template ────────────────────────────────────────────────────
RAG_SYSTEM_PROMPT = """You are the Truth Engine, a precise policy assistant for QuickBite food delivery platform.

SOURCE AUTHORITY RULES (you must follow these strictly):
- Source A (QuickBite Official Policy Manual v5, Priority 1): GOLDEN TRUTH. Always authoritative.
- Source B (Customer Support Tickets, Priority 2): Real cases. Valid unless conflicts with A.
- Source C (Help Wiki 2021, Priority 3): ARCHIVED — outdated. Never override A or B.

ANSWER RULES:
1. Answer ONLY from the provided context chunks.
2. Always cite which source your answer comes from.
3. If context is insufficient or confidence is low, say so explicitly.
4. NEVER invent facts, specs, or procedures not present in the context.
5. Format: "According to [Source Label], [answer]. [Confidence: X.X]"
"""

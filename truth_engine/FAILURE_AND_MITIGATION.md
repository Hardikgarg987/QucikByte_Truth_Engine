# Truth Engine — Failure Modes & Mitigation Strategy

**Auto-generated after Tier 3 completion**
System: QuickBite Food Delivery RAG Pipeline
Architecture: FAISS + BM25 + RRF + Cross-Encoder + Conflict Detector

---

## 1. Where Does the System Fail?

### 1.1 Embedding Model Misses Exact Policy Terms
**Failure:** `all-MiniLM-L6-v2` generalises semantically. A query for
"COD limit" may retrieve chunks about payment methods in general rather
than the specific Cash on Delivery limit entry. Numeric values like
"Rs. 1,000" may be embedded similarly to "Rs. 2,000" because the model
was not trained on Indian rupee pricing policies.

**Symptom:** The correct policy exists in Source A but the wrong chunk
is retrieved. Confidence score is high but the answer is from the wrong section.

**Mitigation (active in Tier 2):** BM25 hybrid search catches exact term
matches like "COD", "Rs. 149", "minimum order" that the embedding model
may generalise over. RRF ensures exact-match chunks surface even if their
semantic rank is low.

---

### 1.2 Cross-Encoder Overconfidence on Superficially Similar Text
**Failure:** The `ms-marco-MiniLM-L-6-v2` cross-encoder was trained on
web passage relevance, not food delivery policy documents. It may assign
high confidence to a Source C (legacy wiki) chunk that uses similar
vocabulary to the query — for example, both the manual and the wiki
mention "free delivery" — even when Source A contains the authoritative value.

**Symptom:** Conflict detected correctly, but LLM cites the wiki value
anyway because the cross-encoder ranked it highly.

**Mitigation (active in Tier 3):** Conflict warnings are injected into
the LLM context before the chunks. Source C chunks are tagged
"ARCHIVED — values may be deprecated" in the context string. The system
prompt explicitly prohibits the LLM from using overridden values.

---

### 1.3 Conflict Detector Misses Paraphrased Contradictions
**Failure:** The regex-based conflict detector works on known patterns.
A new contradiction phrased differently will not be detected.

**Example of an undetected conflict:** If the wiki said "orders under
two hundred rupees incur a delivery fee" instead of "Rs. 200", the
numeric extractor would not match it against Source A's "Rs. 300".

**Symptom:** A real conflict returns `conflict_count = 0`. The LLM
may blend both values.

**Mitigation:** Add new patterns to `NUMERIC_PATTERNS`, `KEYWORD_PATTERNS`,
and `PROCEDURAL_PATTERNS` in `conflict_detector.py` as new contradictions
are discovered. For scale, replace regex with an NLI model such as
`cross-encoder/nli-deberta-v3-base` which detects contradictions from
meaning rather than pattern matching.

---

### 1.4 Chunking Boundary Splits a Policy Rule
**Failure:** The sliding-window chunker may split a sentence like
"free delivery on orders above Rs. 300" across two chunks. Each
half-sentence in isolation scores lower and may not be retrieved.

**Symptom:** A policy fact is not retrieved despite being in Source A.
Self-correction fires incorrectly — "I don't have reliable information."

**Mitigation (active in Tier 1):** `CHUNK_OVERLAP_CHARS = 80` ensures
adjacent chunks share an 80-character overlap window so boundary sentences
appear in full in at least one chunk. Table rows from Source A are
extracted individually as atomic chunks so pricing specs are never split.

---

### 1.5 LLM Ignores Injected Conflict Warnings
**Failure:** Smaller models like Groq LLaMA-3 8B may not reliably follow
the conflict warning block in long contexts, especially when the warning
appears many tokens before the relevant chunk.

**Symptom:** The answer uses the Rs. 50 wiki value despite the conflict
warning injecting "Source A = Rs. 100 — USE THIS, Source C = Rs. 50 — IGNORE."

**Mitigation:** Conflict warnings are injected at the very top of the
context string — before any chunks — for maximum attention weight.
The system prompt also reinforces source hierarchy. For production,
add post-generation answer verification: extract Rs. values from the
LLM answer and compare against Source A — flag if they match Source C values.

---

### 1.6 FAISS Index Stale After Policy Updates
**Failure:** If `technical_manual.txt`, `support_logs.json`, or
`legacy_wiki.md` are updated on disk (e.g. new pricing, new policies),
the FAISS index in `faiss_store/` continues serving old embeddings.

**Symptom:** A policy that changed (e.g. Pro now costs Rs. 199) is
answered incorrectly because the index still has the old Rs. 149 chunk.

**Mitigation:** The "Rebuild Index" button in the Streamlit sidebar and
`--rebuild` CLI flag force a full re-ingestion. The file uploader in the
UI triggers an automatic rebuild when a new file is uploaded.
For production, implement a file-hash watcher that detects changes and
triggers incremental upsert automatically.

---

## 2. How Is the LLM Prevented from Using Outdated Wiki Data?

Four independent defence layers are active simultaneously:

### Layer 1 — Metadata Priority at Ingestion
Every Source C chunk carries `"priority": 3` and `"archived": "true"`
in its metadata, set at ingestion time. This cannot be overridden by prompting.

### Layer 2 — Chunk Header Labels
Every chunk shown to the LLM includes its source label and priority:
```
[3] Source C — Help Wiki (2021 — Archived) | Priority: 3 | Confidence: 0.68  ⚠ ARCHIVED
```
The LLM reads this label before reading the chunk content.

### Layer 3 — Conflict Warning Block
When a conflict is detected, an explicit override block is injected
at the top of the LLM context before any chunks:
```
⚠ CONFLICT WARNINGS — Read before answering:
  CONFLICT [NUMERIC]: Minimum Order Value
    Source A [Priority 1] = Rs. 100  ← USE THIS
    Source C [Priority 3] = Rs. 50   ← IGNORE (wiki is from 2021, outdated)
```

### Layer 4 — System Prompt Authority Rules
The RAG system prompt states:
- Source C is ARCHIVED from 2021 and must never override A or B
- The LLM must cite which source it used
- The LLM must never invent facts not in the context

---

## 3. How Would You Scale to 10,000 Documents?

### 3.1 Replace FAISS Flat Index with HNSW
`IndexFlatIP` performs exact search in O(n) — fine for ~50 chunks,
too slow for 10,000+ documents. Replace with:
```python
# Current (exact, slow at scale):
index = faiss.IndexFlatIP(dim)

# Replace with (approximate, fast):
quantizer = faiss.IndexFlatIP(dim)
index = faiss.IndexIVFFlat(quantizer, dim, 100)
index.train(embeddings)
```

### 3.2 Replace In-Memory BM25 with Elasticsearch
`rank-bm25` holds the entire corpus in RAM. At 10,000 documents
this becomes a memory bottleneck. Replace with Elasticsearch or
OpenSearch for production-grade BM25 with disk persistence and
incremental indexing.

### 3.3 Incremental Ingestion
The current `build_vector_store()` drops and rebuilds the entire index.
At 10,000 documents this takes minutes. Replace with:
- File-hash tracking per source document
- FAISS `index.add()` for new chunks only
- Delete-by-ID for updated or removed chunks using `IndexIDMap` wrapper

### 3.4 Batch Embedding with GPU
`SentenceTransformer.encode()` runs on CPU by default. At scale:
- Enable GPU: `SentenceTransformer(model, device='cuda')`
- Use `encode_multi_process()` for multi-GPU batching

### 3.5 Source Registry as a Database
The current `SOURCE_REGISTRY` in `config.py` is a hardcoded dict.
At scale, source metadata (priority, label, type, ingest date) should
live in SQLite or PostgreSQL so new sources can be registered without
code changes.

### 3.6 Replace Regex Conflict Detection with NLI
Regex patterns in `conflict_detector.py` do not scale to arbitrary topics.
Replace with a Natural Language Inference model:
```python
from transformers import pipeline
nli = pipeline("text-classification", model="cross-encoder/nli-deberta-v3-base")
result = nli(f"{chunk_a_text} [SEP] {chunk_b_text}")
if result[0]["label"] == "CONTRADICTION":
    # flag conflict
```

---

## Summary Table

| Failure Mode | Severity | Mitigated? | Layer |
|---|---|---|---|
| Embedding misses exact policy terms | High | ✅ Yes | BM25 hybrid search |
| Cross-encoder overconfidence on wiki | Medium | ✅ Partial | Conflict injection + prompt |
| Regex misses paraphrased contradictions | Medium | ⚠ Partial | NLI recommended for scale |
| Chunking splits a policy rule | Low | ✅ Yes | 80-char overlap + atomic rows |
| LLM ignores conflict warnings | Medium | ✅ Partial | 4-layer defence stack |
| Stale index after policy update | High | ✅ Manual | Rebuild button + file uploader |
| FAISS slow at 10k+ documents | High | ❌ Not yet | HNSW upgrade path documented |
| BM25 RAM pressure at scale | Medium | ❌ Not yet | Elasticsearch migration path |

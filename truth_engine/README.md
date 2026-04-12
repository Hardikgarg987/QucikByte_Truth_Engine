# Truth Engine

Multi-source RAG system for the QuickBite Food Delivery platform.
Reconciles three knowledge sources with strict source authority enforcement,
hybrid search, cross-encoder re-ranking, and automatic conflict detection.

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Add your API keys to .env
cp .env.example .env
# Edit .env with your Gemini or Groq API key

# 3. Launch Streamlit UI
python -m streamlit run app.py

# 4. Or use the CLI
python cli.py                                              # interactive mode
python cli.py --query "What is the minimum order amount?" # single query
python cli.py --provider Groq --query "..."               # specify provider
python cli.py --rebuild                                    # force re-index
python cli.py --json-output --query "..."                  # JSON output
```

## Deploy On Render (Streamlit)

This repo is deployable on Render with the included blueprint file:

- `render.yaml` at repository root
- `rootDir: truth_engine` (because the app lives in a subfolder)
- Start command binds to Render's dynamic port:
  `streamlit run app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true`

### Steps

1. Push your repo to GitHub.
2. In Render, click **New +** -> **Blueprint**.
3. Connect the repo and deploy.
4. In Render service settings, set secrets:
   - `GEMINI_API_KEY` (if using Gemini)
   - `GROQ_API_KEY` (if using Groq)

### Notes

- Python is pinned in `render.yaml` via `PYTHON_VERSION=3.10.14` for compatibility.
- `faiss_store/` is gitignored; index files are rebuilt at startup from `data/`.
- First deploy can take longer due to model downloads and index creation.

### If Deploy Opens With `numpy.core.multiarray failed to import`

This usually means FAISS was installed with an incompatible NumPy major version.
This project pins NumPy to `1.26.4` for FAISS compatibility.

After pulling latest changes:

1. In Render, open your service.
2. Click **Manual Deploy** -> **Clear build cache & deploy**.
3. Wait for rebuild, then open the service URL again.

### Console Logs: `ERR_BLOCKED_BY_CLIENT`, `Segment snippet included twice`, `502 /_stcore/health`

- `ERR_BLOCKED_BY_CLIENT` is usually a browser extension (ad blocker/privacy blocker), not an app bug.
- `Segment snippet included twice` is telemetry script noise and is non-fatal.
- `502` on `/_stcore/health` or `/_stcore/host-config` means Streamlit backend is not healthy yet (startup, restart, or crash).

This project now includes Render-safe defaults:

- `ENABLE_CROSS_ENCODER=false` in `render.yaml` (reduces memory pressure on free instances)
- `healthCheckPath: /_stcore/health` in `render.yaml`
- Streamlit usage telemetry disabled (`--browser.gatherUsageStats false` + `.streamlit/config.toml`)
- App automatically builds the knowledge base on first startup (if FAISS index doesn't exist)

### First-Time Startup (Render)

On first deploy, the app shows `🔄 Building knowledge base (first startup)...` while embedding and indexing all source files. This takes 2–3 minutes on Render free tier. **Be patient** — page will load once complete. Subsequent startups are instant (loads prebuilt index from disk).

### Non-Critical Console Warnings

**`torch.classes._path._path` error** (PyTorch)  
Appears repeatedly in logs: *"Tried to instantiate class '__path__._path', but it does not exist!"*  
→ Harmless. Comes from sentence-transformers internals. Model loads and works correctly.

**`WebSocket is already in CLOSING or CLOSED state`**  
→ Harmless. Normal Streamlit client reconnection attempt.

**`Gather usage stats: false`**  
→ Expected. Telemetry is disabled by `.streamlit/config.toml`.

**Font preload warnings** (*"was preloaded using link preload but not used..."*)  
→ Harmless. Browser warning about Streamlit's font loading timing. No impact on app.

## Source Hierarchy

| Source | File | Priority | Description |
|--------|------|----------|-------------|
| A | technical_manual.txt | 1 (GOLDEN) | QuickBite Official Policy Manual v5 |
| B | support_logs.json | 2 | Customer Support Tickets (12 real cases) |
| C | legacy_wiki.md | 3 | Help Wiki (2021 — Archived, outdated) |

## Contradiction Map

These are the deliberate conflicts between Source A and Source C
that the Truth Engine is designed to detect and resolve:

| Topic | Source A (correct) | Source C (wrong) |
|---|---|---|
| Minimum order amount | Rs. 100 | Rs. 50 |
| Free delivery threshold | Orders above Rs. 300 | Orders above Rs. 200 |
| Delivery charge | Rs. 30 | Rs. 20 |
| Free cancellation window | 3 minutes | 5 minutes |
| Late delivery compensation | Rs. 50 auto-credit | Contact support, agent decides |
| Restaurant cancellation credit | Rs. 75 | Rs. 30 |
| Credit card refund timeline | 5–7 business days | 7–14 business days |
| Pro monthly price | Rs. 149 | Rs. 99 |
| Pro annual price | Rs. 999 | Rs. 799 |
| Pro refund window | 7 days | 3 days |
| COD order limit | Rs. 1,000 | Rs. 2,000 |
| COD handling fee | Rs. 10 | Free (no fee) |
| Delivery partner min age | 18 years | 21 years |
| Delivery partner base pay | Rs. 25 per delivery | Rs. 15 per delivery |

## Project Structure

```
truth_engine/
├── app.py                  # Streamlit web UI
├── cli.py                  # Command-line interface
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
├── FAILURE_AND_MITIGATION.md
├── data/
│   ├── technical_manual.txt   # Source A — Official Policy Manual
│   ├── support_logs.json      # Source B — Customer Support Tickets
│   └── legacy_wiki.md         # Source C — Archived 2021 Help Wiki
└── src/
    ├── __init__.py
    ├── config.py           # All constants — no magic numbers elsewhere
    ├── ingestor.py         # Multi-format chunking + metadata attachment
    ├── vector_store.py     # FAISS persistence + retrieval
    ├── hybrid_retriever.py # BM25 + FAISS + RRF + Cross-Encoder (Tier 2)
    ├── conflict_detector.py # Conflict detection + source prioritization (Tier 3)
    ├── rag_engine.py       # RAG pipeline + response packaging
    └── llm_router.py       # Gemini / Groq abstraction
```

## Architecture Notes

- **Metadata-first authority:** Source priority is encoded at ingestion as
  integer metadata (`priority: 1/2/3`). The LLM cannot override this.
- **Hybrid retrieval:** FAISS semantic search + BM25 keyword search merged
  via Reciprocal Rank Fusion, then re-ranked by a Cross-Encoder.
- **Confidence gate:** If max cross-encoder score < 0.40, the system refuses
  to answer rather than hallucinate.
- **Conflict detection:** Source A always wins. Source C conflicts are flagged
  as archived/outdated with the exact contradicting values shown to the user.
- **File uploaders:** Replace any source file via the UI — index rebuilds automatically.

## Switching Domains

Only one file needs to change when you switch topics:
`src/conflict_detector.py` — update the three pattern lists
(`NUMERIC_PATTERNS`, `KEYWORD_PATTERNS`, `PROCEDURAL_PATTERNS`)
to match the contradiction-prone facts in your new domain.
Everything else — chunking, embedding, retrieval, UI — is topic-agnostic.

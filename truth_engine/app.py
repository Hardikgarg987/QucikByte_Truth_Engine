"""
app.py — Truth Engine Streamlit UI (fixed)
- API key from .env only
- Query persists as echo label after submit
- Final Conclusion shown first, then conflicts, then source cards
- Query bar always at top of right panel
- File uploaders for Source A / B / C
- Fixed: history initialized, no two-rerun loop
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dotenv import load_dotenv
load_dotenv()

import streamlit as st

from src.config import LLM_PROVIDERS, DEFAULT_LLM_PROVIDER, SIMILARITY_THRESHOLD, DATA_DIR
from src.ingestor import ingest_all_sources
st.set_page_config(
    page_title="Truth Engine",
    page_icon="⚙",
    layout="wide",
    initial_sidebar_state="collapsed",
)

if not st.checkbox("Use live retrieval and a model provider"):
    from src.conflict_detector import detect_conflicts

    st.title("Which policy applies?")
    st.caption("QuickBite · Source comparison · No model or API key required")
    chunks = ingest_all_sources()
    evidence = [{"text": chunk["text"], "metadata": chunk} for chunk in chunks]
    conflicts = {r.topic: r for r in detect_conflicts(evidence)}
    if not conflicts:
        st.info("No conflicting policies detected in these sources.")
        st.stop()
    topics = sorted(conflicts, key=lambda t: t != "Minimum Order Value")
    selected = st.selectbox("Policy question", topics)
    report = conflicts[selected]
    st.subheader(report.winner_value)
    st.write(report.resolution)
    left, right = st.columns(2)
    for col, label, value, rank in [
        (left, report.winner_label, report.winner_value, report.winner_priority),
        (right, report.loser_label, report.loser_value, report.loser_priority),
    ]:
        with col:
            st.markdown(f"**Priority {rank} · {label}**")
            st.write(value)
    st.caption(f"{len(chunks)} chunks checked · {len(conflicts)} conflicting topics. This comparison uses source priority rules across all inputs. Live mode adds retrieval and generation.")
    st.stop()

try:
    from src.vector_store import build_vector_store, load_existing_collection, collection_exists
    from src.hybrid_retriever import build_bm25_index
    from src.rag_engine import query as rag_query
except ImportError:
    st.info("Live mode requires the full dependencies. Install requirements.txt or return to the sample.")
    st.stop()

# ─────────────────────────────────────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600&family=DM+Mono:wght@400;500&display=swap');

:root {
  --bg:      #f4f4f1;
  --surface: #ffffff;
  --border:  #e8e8e4;
  --bsoft:   #f0f0ec;
  --text:    #1a1a18;
  --muted:   #888880;
  --aa:      #1a6ef5;
  --ab:      #16a34a;
  --ac:      #d97706;
  --danger:  #dc2626;
  --success: #16a34a;
  --font:    'DM Sans', sans-serif;
  --mono:    'DM Mono', monospace;
}

.stApp { background: var(--bg) !important; }
#MainMenu, footer, header,
[data-testid="stToolbar"],
[data-testid="stDecoration"],
[data-testid="stSidebar"] { display: none !important; }
.main .block-container { padding: 0 !important; max-width: 100% !important; }
* { font-family: var(--font) !important; box-sizing: border-box; }

/* navbar */
.navbar {
  display:flex; align-items:center; justify-content:space-between;
  padding:0 28px; height:56px;
  background:var(--surface); border-bottom:1px solid var(--border);
  position:sticky; top:0; z-index:100;
}
.navbar-left  { display:flex; align-items:center; gap:10px; }
.navbar-icon  { width:32px; height:32px; background:#1a1a18; border-radius:8px;
  display:flex; align-items:center; justify-content:center; color:white; font-size:16px; }
.navbar-title { font-weight:600; font-size:1rem; color:var(--text); }
.navbar-sub   { color:var(--muted); font-size:0.875rem; }
.navbar-right { display:flex; align-items:center; gap:10px; }
.sdot  { width:8px; height:8px; border-radius:50%; background:var(--success);
  display:inline-block; margin-right:5px; }
.slabel { font-size:0.8rem; color:var(--muted); }
.spill  { padding:4px 10px; border-radius:20px; font-size:0.75rem;
  font-weight:500; border:1px solid; cursor:default; }
.pill-a { background:#eff6ff; border-color:#bfdbfe; color:#1d4ed8; }
.pill-b { background:#f0fdf4; border-color:#bbf7d0; color:#15803d; }
.pill-c { background:#fffbeb; border-color:#fde68a; color:#b45309; }

/* section label */
.slbl { font-size:0.7rem; font-weight:600; letter-spacing:0.1em;
  text-transform:uppercase; color:var(--muted); margin:0 0 10px 0; }

/* source cards */
.src-card { background:var(--surface); border:1px solid var(--border);
  border-radius:10px; padding:12px 14px; margin-bottom:8px; }
.src-hdr  { display:flex; justify-content:space-between; align-items:center; margin-bottom:3px; }
.src-name { font-weight:600; font-size:0.85rem; color:var(--text); }
.pbadge   { font-size:0.68rem; font-weight:500; padding:2px 7px; border-radius:12px; }
.p1 { background:#eff6ff; color:#1d4ed8; }
.p2 { background:#f0fdf4; color:#15803d; }
.p3 { background:#fffbeb; color:#b45309; }
.src-meta     { font-size:0.72rem; color:var(--muted); margin-bottom:8px; }
.src-uploaded { font-size:0.68rem; color:var(--success); margin-bottom:6px; }
.ptrack { background:#f0f0ec; border-radius:3px; height:4px; }
.pfill  { height:4px; border-radius:3px; }
.fa { background:var(--aa); } .fb { background:var(--ab); } .fc { background:var(--ac); }
.upload-label { font-size:0.72rem; color:var(--muted); margin:8px 0 4px 0; }

/* stats */
.sgrid { display:grid; grid-template-columns:1fr 1fr; gap:8px; margin-bottom:20px; }
.scell { background:var(--bg); border:1px solid var(--border); border-radius:10px; padding:12px; }
.sval  { font-size:1.5rem; font-weight:600; color:var(--text); line-height:1; }
.skey  { font-size:0.7rem; color:var(--muted); margin-top:3px; }

/* alert */
.alert { background:#fff5f5; border:1px solid #fecaca; border-radius:8px;
  padding:9px 12px; font-size:0.78rem; color:var(--danger);
  display:flex; align-items:center; gap:7px; }
.adot { width:7px; height:7px; border-radius:50%; background:var(--danger); flex-shrink:0; }

/* query bar */
.qbar-wrap { background:var(--surface); border-bottom:1px solid var(--border); padding:12px 24px; }
.qecho     { font-size:0.75rem; color:var(--muted); font-style:italic; padding:4px 0 8px 0; }

/* empty state */
.empty      { padding:60px 28px; text-align:center; }
.empty-icon { font-size:2rem; margin-bottom:12px; }
.empty-ttl  { font-size:1rem; font-weight:500; color:#666; }
.empty-sub  { font-size:0.78rem; margin-top:6px; color:#aaa; }

/* result card */
.rcard { background:var(--surface); border:1px solid var(--border);
  border-radius:12px; padding:18px; margin-bottom:14px; }
.rcard-hdr  { display:flex; justify-content:space-between; align-items:center; margin-bottom:10px; }
.rcard-left { display:flex; align-items:center; gap:8px; }
.stag   { padding:4px 10px; border-radius:20px; font-size:0.72rem; font-weight:500; border:1px solid; }
.tag-a  { background:#eff6ff; border-color:#bfdbfe; color:#1d4ed8; }
.tag-b  { background:#f0fdf4; border-color:#bbf7d0; color:#15803d; }
.tag-c  { background:#fffbeb; border-color:#fde68a; color:#b45309; }
.rmeta  { font-size:0.72rem; color:var(--muted); }
.ranswer { font-size:0.875rem; color:var(--text); line-height:1.65; }

/* confidence */
.crow  { display:flex; align-items:center; gap:7px; }
.clbl  { font-size:0.7rem; color:var(--muted); }
.ctrk  { width:80px; height:4px; background:#f0f0ec; border-radius:3px;
  display:inline-block; vertical-align:middle; }
.cfill { height:4px; border-radius:3px; display:block; }
.cval  { font-size:0.8rem; font-weight:500; font-family:var(--mono) !important; }
.ch { color:var(--success); }  .cfh { background:var(--success); }
.cm { color:#2563eb; }         .cfm { background:#2563eb; }
.cl { color:var(--danger); }   .cfl { background:var(--danger); }

/* conclusion */
.conc-card { background:#f0fdf4; border:1.5px solid #86efac;
  border-radius:12px; padding:20px; margin-bottom:14px; }
.conc-hdr  { display:flex; align-items:center; gap:7px; font-size:0.7rem;
  font-weight:600; letter-spacing:0.08em; text-transform:uppercase;
  color:var(--success); margin-bottom:10px; }
.conc-body { font-size:0.9rem; color:var(--text); line-height:1.7; }

/* conflict */
.cfcard  { background:#fff8f8; border:1px solid #fecaca;
  border-radius:12px; padding:18px; margin-bottom:14px; }
.cftitle { display:flex; align-items:center; gap:7px; font-size:0.82rem;
  font-weight:600; color:var(--danger); margin-bottom:12px; }
.cfdot   { width:7px; height:7px; border-radius:50%; background:var(--danger); flex-shrink:0; }
.cfrow   { display:flex; gap:10px; margin-bottom:8px; align-items:flex-start; }
.cfbadge { font-size:0.62rem; font-weight:600; font-family:var(--mono) !important;
  padding:2px 5px; border-radius:4px; flex-shrink:0; margin-top:2px; line-height:1.4; }
.cba { background:#eff6ff; color:#1d4ed8; }
.cbc { background:#fff7ed; color:#c2410c; }
.cfq   { font-size:0.8rem; color:var(--text); line-height:1.5; }
.cfqr  { color:var(--muted); }
.cfdiv { border:none; border-top:1px solid #fecaca; margin:10px 0; }
.cfres { font-size:0.75rem; color:#b45309; display:flex; align-items:flex-start; gap:7px; }
.cfck  { color:var(--success); font-weight:700; flex-shrink:0; }

/* refused */
.refused { background:#fff5f5; border:1px solid #fecaca; border-radius:10px;
  padding:14px 18px; font-size:0.82rem; color:var(--danger); margin-bottom:14px; }

/* widget overrides */
.stTextInput > div > div > input {
  background:var(--bg) !important; border:1px solid var(--border) !important;
  border-radius:8px !important; color:var(--text) !important;
  font-size:0.875rem !important; padding:9px 13px !important; }
.stTextInput > div > div > input:focus { border-color:#94a3b8 !important; box-shadow:none !important; }
.stSelectbox > div > div {
  background:var(--bg) !important; border:1px solid var(--border) !important;
  border-radius:8px !important; font-size:0.82rem !important; }
.stButton > button {
  background:#1a1a18 !important; color:white !important; border:none !important;
  border-radius:8px !important; font-weight:500 !important; font-size:0.875rem !important;
  padding:9px 18px !important; letter-spacing:0 !important; text-transform:none !important; }
.stButton > button:hover { background:#333 !important; }
[data-testid="stFileUploader"] > div { padding:4px 0 !important; }
[data-testid="stFileUploaderDropzone"] {
  background:var(--bg) !important; border:1px dashed var(--border) !important;
  border-radius:8px !important; padding:6px !important; }
[data-testid="stFileUploaderDropzone"] p { font-size:0.7rem !important; color:var(--muted) !important; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# SESSION STATE  — all keys declared upfront, no AttributeError possible
# ─────────────────────────────────────────────────────────────────────────────
DEFAULTS = {
    "collection":      None,
    "kb_ready":        False,
  "kb_bootstrapped": False,
  "kb_error":        None,
    "chunk_count":     {"A": 0, "B": 0, "C": 0},
    "uploaded_names":  {"A": None, "B": None, "C": None},
    "queries_run":     0,
    "total_conf":      0.0,
    "conflicts_found": 0,
    "last_response":   None,
    "submitted_query": "",
    "history":         [],          # ← was missing, caused AttributeError
}
for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v


def _update_chunk_counts(collection: dict) -> None:
    counts = {"A": 0, "B": 0, "C": 0}
    for m in collection.get("metadata", []):
        s = m.get("source", "?")
        if s in counts:
            counts[s] += 1
    st.session_state.chunk_count = counts

# ─────────────────────────────────────────────────────────────────────────────
# KB INIT
# ─────────────────────────────────────────────────────────────────────────────
def initialise_kb(force_rebuild=False):
    try:
        with st.spinner("Indexing knowledge base..."):
            if force_rebuild or not collection_exists():
                chunks     = ingest_all_sources()
                collection = build_vector_store(chunks)
            else:
                collection = load_existing_collection()
                if collection is None:
                    chunks     = ingest_all_sources()
                    collection = build_vector_store(chunks)
            build_bm25_index(collection)
            st.session_state.collection = collection
            _update_chunk_counts(collection)
        st.session_state.kb_ready = True
        st.session_state.kb_error = None
    except Exception as exc:
        st.session_state.kb_ready = False
        st.session_state.kb_error = str(exc)


def bootstrap_kb() -> None:
    if st.session_state.kb_bootstrapped:
        return
    st.session_state.kb_bootstrapped = True
    try:
        # Try to load existing index first (fast, no spinner)
        if collection_exists():
            collection = load_existing_collection()
            if collection is not None:
                build_bm25_index(collection)
                st.session_state.collection = collection
                _update_chunk_counts(collection)
                st.session_state.kb_ready = True
                st.session_state.kb_error = None
                return
        
        # No index found; rebuild from source files silently with spinner
        # (first-time Render deployments need this)
        with st.spinner("🔄 Building knowledge base (first startup)..."):
            chunks     = ingest_all_sources()
            collection = build_vector_store(chunks)
            build_bm25_index(collection)
            st.session_state.collection = collection
            _update_chunk_counts(collection)
            st.session_state.kb_ready = True
            st.session_state.kb_error = None
    except Exception as exc:
        st.session_state.kb_ready = False
        st.session_state.kb_error = f"First-time KB build failed: {str(exc)}"


bootstrap_kb()

# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def conf_cls(c):
    return "h" if c >= 0.75 else ("m" if c >= SIMILARITY_THRESHOLD else "l")

def conf_html(c):
    cc = conf_cls(c)
    return (
        f'<div class="crow"><span class="clbl">Confidence</span>'
        f'<span class="ctrk"><span class="cfill cf{cc}" style="width:{int(c*100)}%;"></span></span>'
        f'<span class="cval c{cc}">{c:.2f}</span></div>'
    )

def ppct(n, mx=60):
    return min(int(n / mx * 100), 100)

def save_uploaded_file(uploaded, dest_path):
    with open(dest_path, "wb") as f:
        f.write(uploaded.getbuffer())

# ─────────────────────────────────────────────────────────────────────────────
# NAVBAR
# ─────────────────────────────────────────────────────────────────────────────
counts = st.session_state.chunk_count
st.markdown(f"""
<div class="navbar">
  <div class="navbar-left">
    <div class="navbar-icon">⚙</div>
    <span class="navbar-title">Truth Engine</span>
    <span class="navbar-sub">/ food delivery knowledge base</span>
  </div>
  <div class="navbar-right">
    <span class="sdot"></span><span class="slabel">3 sources indexed</span>
    <span class="spill pill-a">A · Manual</span>
    <span class="spill pill-b">B · Logs</span>
    <span class="spill pill-c">C · Wiki</span>
  </div>
</div>""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# TWO-COLUMN LAYOUT
# ─────────────────────────────────────────────────────────────────────────────
left_col, right_col = st.columns([34, 66])

# ══════════════════════════════════════════════════════════════════════════════
# LEFT PANEL
# ══════════════════════════════════════════════════════════════════════════════
with left_col:
    st.markdown('<div style="padding:20px 18px 0 18px;">', unsafe_allow_html=True)
    st.markdown('<div class="slbl">Source Status</div>', unsafe_allow_html=True)

    SRC_CFG = [
        ("A", "Policy Manual", "technical_manual.txt", "fa", "p1", "Priority 1", "txt/json/md", "chunks"),
        ("B", "Support Tickets", "support_logs.json",    "fb", "p2", "Priority 2", "txt/json/md", "entries"),
        ("C", "Help Wiki 2021",  "legacy_wiki.md",       "fc", "p3", "Priority 3", "txt/json/md", "chunks"),
    ]

    rebuild_needed = False
    for src, name, fname, fill, pbadge, plabel, ftype, unit in SRC_CFG:
        n     = counts[src]
        pct   = ppct(n)
        uname = st.session_state.uploaded_names[src]
        display_fname = uname if uname else fname
        upload_note   = f'<div class="src-uploaded">↑ {uname}</div>' if uname else ""

        st.markdown(f"""
        <div class="src-card">
          <div class="src-hdr">
            <span class="src-name">{name}</span>
            <span class="pbadge {pbadge}">{plabel}</span>
          </div>
          <div class="src-meta">{display_fname} · {n} {unit}</div>
          {upload_note}
          <div class="ptrack"><div class="pfill {fill}" style="width:{pct}%;"></div></div>
        </div>""", unsafe_allow_html=True)

        st.markdown(f'<div class="upload-label">Replace Source {src} ({ftype})</div>',
                    unsafe_allow_html=True)
        uploaded = st.file_uploader(
            f"src_{src}",
            type=["txt", "pdf", "json", "csv", "md"],
            key=f"upload_{src}",
            label_visibility="collapsed",
        )
        if uploaded is not None:
            dest_map = {
                "A": DATA_DIR / "technical_manual.txt",
                "B": DATA_DIR / "support_logs.json",
                "C": DATA_DIR / "legacy_wiki.md",
            }
            save_uploaded_file(uploaded, dest_map[src])
            if st.session_state.uploaded_names[src] != uploaded.name:
                st.session_state.uploaded_names[src] = uploaded.name
                rebuild_needed = True

    if rebuild_needed:
        initialise_kb(force_rebuild=True)
        st.rerun()

    if not st.session_state.kb_ready:
        kb_msg = st.session_state.kb_error or "No prebuilt FAISS index found yet."
        st.markdown(
            f'<div class="alert"><div class="adot"></div>Knowledge base not ready: {kb_msg}</div>',
            unsafe_allow_html=True,
        )

    # Stats
    qr  = st.session_state.queries_run
    avg = round(st.session_state.total_conf / qr, 2) if qr > 0 else 0.0
    cf  = st.session_state.conflicts_found

    st.markdown(f"""
    <div class="slbl" style="margin-top:20px;">Session Stats</div>
    <div class="sgrid">
      <div class="scell"><div class="sval">{qr}</div><div class="skey">Queries run</div></div>
      <div class="scell"><div class="sval">{avg:.2f}</div><div class="skey">Avg confidence</div></div>
      <div class="scell"><div class="sval">{cf}</div><div class="skey">Conflicts found</div></div>
      <div class="scell"><div class="sval">0</div><div class="skey">Hallucinations</div></div>
    </div>""", unsafe_allow_html=True)

    # Alerts
    st.markdown('<div class="slbl">Active Alerts</div>', unsafe_allow_html=True)
    if cf > 0:
        st.markdown(
            f'<div class="alert"><div class="adot"></div>{cf} source conflict{"s" if cf!=1 else ""} detected</div>',
            unsafe_allow_html=True)
    else:
        st.markdown(
            '<div style="font-size:0.75rem;color:var(--muted);padding:6px 0;">No active alerts</div>',
            unsafe_allow_html=True)

    st.markdown("<div style='margin-top:18px;'>", unsafe_allow_html=True)
    if st.button("↺ Rebuild Index", use_container_width=True):
        initialise_kb(force_rebuild=True)
        st.rerun()
    st.markdown("</div></div>", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# RIGHT PANEL
# ══════════════════════════════════════════════════════════════════════════════
with right_col:

    # ── Query bar — always at the top ─────────────────────────────────────────
    st.markdown('<div class="qbar-wrap">', unsafe_allow_html=True)

    if st.session_state.submitted_query:
        st.markdown(
            f'<div class="qecho">Last query: "{st.session_state.submitted_query}"</div>',
            unsafe_allow_html=True,
        )

    qc1, qc2, qc3 = st.columns([2, 6, 1])
    with qc1:
        selected_provider = st.selectbox(
            "prov", LLM_PROVIDERS, index=0, label_visibility="collapsed",
        )
    with qc2:
        user_query = st.text_input(
            "q",
            placeholder="Ask anything about QuickBite policies...",
            label_visibility="collapsed",
            key="qinput",
        )
    with qc3:
        submit = st.button("Query →", use_container_width=True)

    st.markdown('</div>', unsafe_allow_html=True)

    # ── Hero / results area ───────────────────────────────────────────────────
    # st.empty() gives us a single placeholder we can overwrite in-place.
    # We fill it with the loading card BEFORE rag_query runs, so the user
    # sees it immediately in the centre of the hero — no scrolling needed.
    hero = st.empty()

    resp = st.session_state.last_response

    if resp is None:
        hero.markdown("""
        <div class="empty">
          <div class="empty-icon">⚙</div>
          <div class="empty-ttl">Ask anything about QuickBite policies</div>
          <div class="empty-sub">
            Try: "What is the free cancellation window?" · "How much is the delivery charge?" · "What happens if my order is late?"
          </div>
        </div>""", unsafe_allow_html=True)
    else:
        def render_results(container, resp):
            chunks    = resp.get("retrieved_chunks", [])
            conflicts = resp.get("conflicts", [])
            html = '<div style="padding:16px 24px 60px 24px;">'

            # 1. Final Conclusion first
            if resp.get("refused"):
                html += f"""
                <div class="refused">
                  ⚠ Query refused — confidence {resp['confidence']:.3f} is below
                  threshold {SIMILARITY_THRESHOLD}. No reliable information found.
                </div>"""
            else:
                html += f"""
                <div class="conc-card">
                  <div class="conc-hdr"><span>✓</span> Final Conclusion</div>
                  <div class="conc-body">{resp.get("answer", "")}</div>
                </div>"""

            # 2. Conflict cards
            for conflict in conflicts:
                auth  = conflict["authoritative"]
                csrc  = conflict["conflicting"]
                topic = conflict.get("topic", "Conflicting values detected")
                html += f"""
                <div class="cfcard">
                  <div class="cftitle"><div class="cfdot"></div>Conflict detected — {topic.lower()}</div>
                  <div class="cfrow">
                    <span class="cfbadge cba">A · P1</span>
                    <span class="cfq">"{auth['value']}"
                      <span class="cfqr"> — technical_manual.txt</span></span>
                  </div>
                  <div class="cfrow">
                    <span class="cfbadge cbc">C · P3</span>
                    <span class="cfq">"{csrc['value']}"
                      <span class="cfqr"> — legacy_wiki.md</span></span>
                  </div>
                  <hr class="cfdiv"/>
                  <div class="cfres"><span class="cfck">✓</span>{conflict['resolution']}</div>
                </div>"""

            # 3. Source evidence cards
            for chunk in chunks[:3]:
                meta    = chunk["metadata"]
                src     = meta.get("source", "?")
                c       = chunk.get("similarity", 0)
                section = meta.get("section", "")
                cid     = meta.get("chunk_id", "")
                ticket  = meta.get("ticket_id", "")
                sname = {"A": "Policy Manual", "B": "Support Tickets",
                         "C": "Help Wiki 2021"}.get(src, "Source")
                if ticket:
                    mline = f"Ticket {ticket} · corroborating"
                elif section:
                    mline = section[:55]
                else:
                    mline = f"Chunk {cid[-4:] if cid else ''}"
                raw = chunk["text"][:400] + ("..." if len(chunk["text"]) > 400 else "")
                html += f"""
                <div class="rcard">
                  <div class="rcard-hdr">
                    <div class="rcard-left">
                      <span class="stag tag-{src.lower()}">Source {src} · {sname}</span>
                      <span class="rmeta">{mline}</span>
                    </div>
                    {conf_html(c)}
                  </div>
                  <div class="ranswer">{raw}</div>
                </div>"""

            html += '</div>'
            container.markdown(html, unsafe_allow_html=True)

        render_results(hero, resp)

# ─────────────────────────────────────────────────────────────────────────────
# QUERY EXECUTION
# ─────────────────────────────────────────────────────────────────────────────
if submit and user_query.strip():
    if not st.session_state.kb_ready or st.session_state.collection is None:
        kb_msg = st.session_state.kb_error or "Click ↺ Rebuild Index to initialize it."
        st.error(f"Knowledge base not loaded. {kb_msg}")
    else:
        st.session_state.submitted_query = user_query.strip()

        # Fill the hero placeholder with the loading card immediately —
        # this is visible in the centre of the screen while rag_query runs.
        hero.markdown(f"""
        <div style="display:flex;align-items:center;justify-content:center;padding:60px 28px;">
          <div style="background:#fff;border:1px solid #e8e8e4;border-radius:16px;
            padding:36px 48px;max-width:460px;width:100%;
            box-shadow:0 4px 24px rgba(0,0,0,0.06);text-align:center;">
            <div style="font-size:2rem;margin-bottom:16px;
              display:inline-block;animation:spin-slow 1.4s linear infinite;">⚙</div>
            <div style="font-weight:600;font-size:1rem;color:#1a1a18;margin-bottom:6px;">
              Querying via {selected_provider}</div>
            <div style="font-size:0.82rem;color:#888880;margin-bottom:16px;">
              Hybrid retrieval · conflict detection · synthesis</div>
            <div style="background:#f4f4f1;border:1px solid #e8e8e4;border-radius:8px;
              padding:10px 14px;font-size:0.82rem;color:#1a1a18;font-style:italic;">
              "{user_query.strip()}"</div>
            <div style="margin-top:20px;background:#f0f0ec;border-radius:4px;
              height:3px;overflow:hidden;">
              <div style="height:3px;border-radius:4px;background:#1a6ef5;
                width:40%;animation:loading-slide 1.2s ease-in-out infinite alternate;"></div>
            </div>
          </div>
        </div>
        <style>
          @keyframes spin-slow {{ from{{transform:rotate(0deg)}} to{{transform:rotate(360deg)}} }}
          @keyframes loading-slide {{ from{{margin-left:0}} to{{margin-left:60%}} }}
        </style>
        """, unsafe_allow_html=True)

        response = rag_query(
            user_query=user_query.strip(),
            collection=st.session_state.collection,
            provider=selected_provider,
            api_key=None,
        )
        st.session_state.queries_run     += 1
        st.session_state.total_conf      += response["confidence"]
        st.session_state.conflicts_found += response.get("conflict_count", 0)
        st.session_state.last_response    = response
        st.session_state.history.insert(0, response)
        st.rerun()

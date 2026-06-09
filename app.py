import streamlit as st
import os
from pathlib import Path
from rag_pipeline import FinancialRAGPipeline

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Financial RAG System",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .main-header {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 50%, #0f172a 100%);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 2rem 2.5rem;
        margin-bottom: 1.5rem;
        position: relative;
        overflow: hidden;
    }
    .main-header::before {
        content: '';
        position: absolute;
        top: 0; left: 0; right: 0; height: 2px;
        background: linear-gradient(90deg, #3b82f6, #8b5cf6, #06b6d4);
    }
    .main-header h1 {
        color: #f1f5f9;
        font-size: 1.75rem;
        font-weight: 700;
        margin: 0 0 0.25rem 0;
        letter-spacing: -0.02em;
    }
    .main-header p { color: #94a3b8; font-size: 0.875rem; margin: 0; }

    .metric-card {
        background: #1e293b;
        border: 1px solid #334155;
        border-radius: 8px;
        padding: 1rem 1.25rem;
        text-align: center;
    }
    .metric-card .value { color: #3b82f6; font-size: 1.5rem; font-weight: 700; }
    .metric-card .label { color: #64748b; font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.05em; }

    .answer-block {
        background: #0f172a;
        border: 1px solid #1e3a5f;
        border-left: 3px solid #3b82f6;
        border-radius: 8px;
        padding: 1.25rem 1.5rem;
        font-size: 0.9375rem;
        line-height: 1.7;
        color: #e2e8f0;
    }

    .source-chip {
        display: inline-block;
        background: #1e293b;
        border: 1px solid #334155;
        border-radius: 4px;
        padding: 0.2rem 0.6rem;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.75rem;
        color: #94a3b8;
        margin: 0.2rem 0.2rem 0 0;
    }

    .chunk-expander {
        background: #0f172a;
        border: 1px solid #1e293b;
        border-radius: 6px;
        padding: 0.75rem 1rem;
        font-size: 0.8125rem;
        color: #94a3b8;
        font-family: 'JetBrains Mono', monospace;
        line-height: 1.6;
        white-space: pre-wrap;
    }

    .score-badge {
        background: #14532d;
        color: #4ade80;
        border-radius: 3px;
        padding: 0.1rem 0.4rem;
        font-size: 0.75rem;
        font-weight: 600;
    }

    div[data-testid="stButton"] button {
        background: linear-gradient(135deg, #2563eb, #1d4ed8);
        color: white;
        border: none;
        border-radius: 6px;
        font-weight: 600;
        padding: 0.5rem 1.5rem;
        transition: opacity 0.2s;
    }
    div[data-testid="stButton"] button:hover { opacity: 0.9; }

    .stTextInput > div > div > input {
        background: #1e293b !important;
        border: 1px solid #334155 !important;
        color: #f1f5f9 !important;
        border-radius: 6px !important;
    }

    [data-testid="stSidebar"] {
        background: #0f172a;
        border-right: 1px solid #1e293b;
    }
</style>
""", unsafe_allow_html=True)

# ── Session state ──────────────────────────────────────────────────────────────
if "pipeline" not in st.session_state:
    st.session_state.pipeline = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []

# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>📊 Enterprise Financial RAG</h1>
    <p>Semantic Q&A over SEC filings, annual reports, and financial documents</p>
</div>
""", unsafe_allow_html=True)

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Configuration")

    openai_key = st.text_input("OpenAI API Key", type="password",
                               value=os.getenv("OPENAI_API_KEY", ""),
                               help="Required for LLM responses")

    st.markdown("---")
    st.markdown("### 📁 Document Ingestion")

    uploaded_files = st.file_uploader(
        "Upload PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
        help="SEC filings, annual reports, 10-K, 10-Q, etc."
    )

    col1, col2 = st.columns(2)
    with col1:
        chunk_size = st.number_input("Chunk size", min_value=256, max_value=2048,
                                     value=512, step=128)
    with col2:
        chunk_overlap = st.number_input("Overlap", min_value=0, max_value=512,
                                        value=64, step=32)

    top_k = st.slider("Top-K retrieval", min_value=1, max_value=10, value=4)

    if st.button("🔍 Build Index", use_container_width=True):
        if not openai_key:
            st.error("Please enter your OpenAI API key.")
        elif not uploaded_files:
            st.warning("Please upload at least one PDF.")
        else:
            with st.spinner("Processing documents & building FAISS index…"):
                try:
                    pipeline = FinancialRAGPipeline(
                        openai_api_key=openai_key,
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                        top_k=top_k,
                    )
                    # Save uploads temporarily
                    tmp_paths = []
                    for uf in uploaded_files:
                        tmp_path = Path(f"/tmp/{uf.name}")
                        tmp_path.write_bytes(uf.read())
                        tmp_paths.append(str(tmp_path))

                    pipeline.ingest_documents(tmp_paths)
                    st.session_state.pipeline = pipeline
                    st.session_state.indexed_files = [uf.name for uf in uploaded_files]
                    st.session_state.chat_history = []
                    st.success(f"✅ Indexed {len(uploaded_files)} document(s)!")
                except Exception as e:
                    st.error(f"Ingestion failed: {e}")

    if st.session_state.indexed_files:
        st.markdown("**Indexed documents:**")
        for f in st.session_state.indexed_files:
            st.markdown(f"- 📄 `{f}`")

    st.markdown("---")
    st.markdown("### 📖 Sample Questions")
    samples = [
        "What was the total revenue for fiscal year 2023?",
        "Summarize the key risk factors disclosed.",
        "What are the main segments and their margins?",
        "Describe the company's debt obligations.",
        "What guidance did management provide for next year?",
    ]
    for q in samples:
        if st.button(q, key=q, use_container_width=True):
            st.session_state["prefill_query"] = q

# ── Main area: metrics row ──────────────────────────────────────────────────────
if st.session_state.pipeline:
    stats = st.session_state.pipeline.get_stats()
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f'<div class="metric-card"><div class="value">{stats["num_docs"]}</div><div class="label">Documents</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="metric-card"><div class="value">{stats["num_chunks"]}</div><div class="label">Chunks</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="metric-card"><div class="value">{stats["embedding_dim"]}</div><div class="label">Embedding Dim</div></div>', unsafe_allow_html=True)
    with c4:
        st.markdown(f'<div class="metric-card"><div class="value">{stats["index_size"]} MB</div><div class="label">Index Size</div></div>', unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

# ── Chat history ───────────────────────────────────────────────────────────────
for turn in st.session_state.chat_history:
    with st.chat_message("user"):
        st.write(turn["question"])
    with st.chat_message("assistant"):
        st.markdown(f'<div class="answer-block">{turn["answer"]}</div>', unsafe_allow_html=True)
        with st.expander(f"📎 Retrieved chunks ({len(turn['sources'])})"):
            for i, src in enumerate(turn["sources"], 1):
                st.markdown(
                    f'<span class="source-chip">📄 {src["source"]}</span>'
                    f'<span class="source-chip">p.{src["page"]}</span>'
                    f'<span class="score-badge">score {src["score"]:.3f}</span>',
                    unsafe_allow_html=True
                )
                st.markdown(f'<div class="chunk-expander">{src["text"][:600]}{"…" if len(src["text"])>600 else ""}</div>', unsafe_allow_html=True)
                if i < len(turn["sources"]):
                    st.markdown("---")

# ── Query input ────────────────────────────────────────────────────────────────
prefill = st.session_state.pop("prefill_query", "")
query = st.chat_input("Ask a question about your financial documents…") or prefill

if query:
    if not st.session_state.pipeline:
        st.warning("⬅️ Please upload documents and build the index first.")
    else:
        with st.chat_message("user"):
            st.write(query)
        with st.chat_message("assistant"):
            with st.spinner("Retrieving relevant chunks and generating answer…"):
                try:
                    result = st.session_state.pipeline.query(query)
                    st.markdown(f'<div class="answer-block">{result["answer"]}</div>', unsafe_allow_html=True)
                    with st.expander(f"📎 Retrieved chunks ({len(result['sources'])})"):
                        for i, src in enumerate(result["sources"], 1):
                            st.markdown(
                                f'<span class="source-chip">📄 {src["source"]}</span>'
                                f'<span class="source-chip">p.{src["page"]}</span>'
                                f'<span class="score-badge">score {src["score"]:.3f}</span>',
                                unsafe_allow_html=True
                            )
                            st.markdown(f'<div class="chunk-expander">{src["text"][:600]}{"…" if len(src["text"])>600 else ""}</div>', unsafe_allow_html=True)
                            if i < len(result["sources"]):
                                st.markdown("---")
                    st.session_state.chat_history.append({
                        "question": query,
                        "answer": result["answer"],
                        "sources": result["sources"],
                    })
                except Exception as e:
                    st.error(f"Query failed: {e}")

# Enterprise Financial RAG System

LLM-powered Retrieval-Augmented Generation pipeline for semantic search over
financial reports and SEC filings.

## Stack

| Layer | Technology |
|-------|-----------|
| PDF Parsing | `pypdf` |
| Chunking | LangChain `RecursiveCharacterTextSplitter` |
| Embeddings | HuggingFace `all-MiniLM-L6-v2` (runs locally) |
| Vector Index | `FAISS` (CPU) |
| LLM | OpenAI `gpt-4o-mini` via LangChain |
| Frontend | `Streamlit` |

## Architecture

```
PDFs
 │
 ▼
PyPDF (page-level extraction)
 │
 ▼
RecursiveCharacterTextSplitter  ← chunk_size / chunk_overlap
 │  (512 tokens, 64 overlap)
 ▼
HuggingFace Embeddings          ← all-MiniLM-L6-v2 (384-dim)
 │
 ▼
FAISS Index  ◄──────────────────────────────────────────┐
 │                                                       │
 │  similarity_search_with_score(query, k=top_k)         │
 ▼                                                       │
Top-K Chunks                                             │
 │                                                       │
 ▼                                                       │
RetrievalQA Chain (stuff)  ← custom financial prompt     │
 │                                                       │
 ▼                                                       │
OpenAI GPT-4o-mini                                       │
 │                                                       │
 ▼                                                       │
Answer + Source Chunks  →  Streamlit UI ─────────────────┘
```

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** `torch` + `sentence-transformers` are the heaviest dependencies.
> For a lighter setup, replace `HuggingFaceEmbeddings` in `rag_pipeline.py`
> with `OpenAIEmbeddings` and remove those packages.

### 2. Set your OpenAI API key

Either export it:
```bash
export OPENAI_API_KEY="sk-..."
```
Or enter it directly in the Streamlit sidebar.

### 3. Run

```bash
streamlit run app.py
```

Then open http://localhost:8501 in your browser.

## Usage

1. Upload one or more PDF files (10-K, 10-Q, annual reports, etc.)
2. Adjust chunk size / overlap / top-K in the sidebar if needed
3. Click **Build Index** — this extracts text, chunks it, embeds, and indexes
4. Type a question in the chat box or pick a sample question
5. The answer appears with the retrieved source chunks and similarity scores

## Key Design Decisions

### RecursiveCharacterTextSplitter
Preferred over `CharacterTextSplitter` because it tries progressively smaller
separators (`\n\n` → `\n` → `. ` → ` `) before hard-cutting, which preserves
financial table rows and sentence boundaries better.

### all-MiniLM-L6-v2
384-dimensional embeddings. Fast, runs on CPU, strong semantic quality for
English financial text. No API cost. Swap for `text-embedding-3-small` via
`OpenAIEmbeddings` if you need multi-lingual support.

### FAISS flat L2 index
Exact nearest-neighbor search. For corpora < ~100k chunks this is fast enough
(< 100 ms) without an ANN approximation. Upgrade to `IndexIVFFlat` with
`nlist=100` for larger corpora.

### Stuff chain
All top-K chunks are stuffed into a single prompt. Simple and effective for
k ≤ 6. Switch to `map_reduce` or `refine` chain type in `rag_pipeline.py`
if you need k > 8 and hit context-length limits.

## File Structure

```
rag_system/
├── app.py            # Streamlit frontend
├── rag_pipeline.py   # Core RAG logic (ingestion + query)
├── requirements.txt
└── README.md
```

## Environment Variables

| Variable | Description |
|----------|-------------|
| `OPENAI_API_KEY` | OpenAI API key (can also be entered in sidebar) |

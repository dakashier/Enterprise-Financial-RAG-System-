"""
FinancialRAGPipeline
────────────────────
End-to-end RAG pipeline for financial document Q&A.

Stack
  - PDF loading   : PyPDF (pypdf)
  - Chunking      : LangChain RecursiveCharacterTextSplitter
  - Embeddings    : HuggingFace sentence-transformers (all-MiniLM-L6-v2)
  - Vector store  : FAISS (cpu)
  - LLM           : OpenAI GPT-4o-mini via LangChain
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

# ── Third-party ────────────────────────────────────────────────────────────────
from pypdf import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.schema import Document
from langchain_openai import ChatOpenAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate


# ── Financial-domain prompt ────────────────────────────────────────────────────
FINANCIAL_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are a senior financial analyst with expertise in SEC filings,
annual reports, and corporate finance. Answer the question below using ONLY the
provided context excerpts. Be precise with numbers, cite figures verbatim, and
flag any uncertainty.

If the answer cannot be found in the context, state clearly:
"This information is not available in the provided documents."

Do not speculate beyond what the documents state.

──────────────────────────────
CONTEXT EXCERPTS:
{context}
──────────────────────────────

QUESTION: {question}

ANSWER (cite specific figures and sections where relevant):"""
)


class FinancialRAGPipeline:
    """
    Full RAG pipeline: ingest PDFs → chunk → embed → FAISS index → LLM Q&A.
    """

    EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

    def __init__(
        self,
        openai_api_key: str,
        chunk_size: int = 512,
        chunk_overlap: int = 64,
        top_k: int = 4,
        llm_model: str = "gpt-4o-mini",
        temperature: float = 0.0,
    ) -> None:
        os.environ["OPENAI_API_KEY"] = openai_api_key

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.top_k = top_k

        # Text splitter — recursive splitter preserves paragraph / sentence
        # boundaries better than naive character splits for dense financial text.
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
            length_function=len,
        )

        # Embeddings (runs locally, no API cost)
        self.embeddings = HuggingFaceEmbeddings(
            model_name=self.EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

        # LLM
        self.llm = ChatOpenAI(
            model=llm_model,
            temperature=temperature,
            max_tokens=1024,
        )

        self.vectorstore: FAISS | None = None
        self._docs: list[Document] = []
        self._chunks: list[Document] = []
        self._num_source_docs = 0

    # ── Ingestion ──────────────────────────────────────────────────────────────

    def _load_pdf(self, path: str) -> list[Document]:
        """Extract text from every page of a PDF, returning one Document/page."""
        reader = PdfReader(path)
        source_name = Path(path).name
        docs: list[Document] = []
        for page_num, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            text = text.strip()
            if not text:
                continue
            docs.append(
                Document(
                    page_content=text,
                    metadata={"source": source_name, "page": page_num},
                )
            )
        return docs

    def ingest_documents(self, pdf_paths: list[str]) -> None:
        """Load PDFs, chunk, embed, and build FAISS index."""
        all_docs: list[Document] = []
        for path in pdf_paths:
            docs = self._load_pdf(path)
            all_docs.extend(docs)

        if not all_docs:
            raise ValueError("No text could be extracted from the provided PDFs.")

        self._num_source_docs = len(pdf_paths)

        # Chunk
        self._chunks = self.splitter.split_documents(all_docs)

        # Build FAISS index from chunks
        self.vectorstore = FAISS.from_documents(self._chunks, self.embeddings)

    # ── Query ──────────────────────────────────────────────────────────────────

    def query(self, question: str) -> dict[str, Any]:
        """
        Run a RAG query.

        Returns
        -------
        dict with keys:
            answer   – str  (LLM response)
            sources  – list[dict]  (chunk text + metadata + similarity score)
        """
        if self.vectorstore is None:
            raise RuntimeError("No index built. Call ingest_documents() first.")

        retriever = self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": self.top_k},
        )

        # Fetch chunks WITH scores for display
        scored_docs = self.vectorstore.similarity_search_with_score(
            question, k=self.top_k
        )

        # Build RetrievalQA chain with custom prompt
        qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=retriever,
            chain_type_kwargs={"prompt": FINANCIAL_PROMPT},
            return_source_documents=False,
        )

        result = qa_chain.invoke({"query": question})
        answer = result.get("result", "").strip()

        # Format source chunks for the UI
        sources = [
            {
                "text": doc.page_content,
                "source": doc.metadata.get("source", "unknown"),
                "page": doc.metadata.get("page", "?"),
                "score": float(score),  # L2 distance (lower = more similar)
            }
            for doc, score in scored_docs
        ]

        return {"answer": answer, "sources": sources}

    # ── Stats ──────────────────────────────────────────────────────────────────

    def get_stats(self) -> dict[str, Any]:
        """Return index metadata for the UI metrics row."""
        if self.vectorstore is None:
            return {"num_docs": 0, "num_chunks": 0, "embedding_dim": 0, "index_size": 0}

        index = self.vectorstore.index
        dim = index.d
        n = index.ntotal

        # Rough in-memory size estimate (float32 vectors)
        size_mb = round((n * dim * 4) / (1024 ** 2), 2)

        return {
            "num_docs": self._num_source_docs,
            "num_chunks": n,
            "embedding_dim": dim,
            "index_size": size_mb,
        }

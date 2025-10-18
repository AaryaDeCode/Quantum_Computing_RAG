# app.py
"""
Simple Quantum Computing RAG Chatbot with Streamlit + Gemini API
- Local FAISS vector store + sentence‐transformers embeddings
- Uses Google Gemini API for answer generation
- Supports uploading .txt/.md/.pdf files for ingestion
- Single file, minimal complexity
"""

import streamlit as st
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss
import os
import tempfile
import PyPDF2
from typing import List, Dict, Tuple
import time

# Gemini SDK import
try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except Exception:
    GEMINI_AVAILABLE = False

st.set_page_config(page_title="Quantum RAG Chatbot (Gemini)", layout="wide")

#### -----------------------
#### Helper utilities
#### -----------------------

SEED_DOCS = [
    {
        "title": "What is a qubit?",
        "source": "seed",
        "text": (
            "A qubit is the basic unit of quantum information. "
            "Unlike a classical bit that is either 0 or 1, a qubit can be in a superposition "
            "of both states simultaneously, written as alpha|0> + beta|1> where alpha and beta are complex amplitudes."
        ),
    },
    {
        "title": "Hadamard gate",
        "source": "seed",
        "text": (
            "The Hadamard gate (H) puts a single qubit into an equal superposition. "
            "Matrix form: H = 1/sqrt(2) * [[1, 1], [1, -1]]. "
            "Applying H to |0> yields (|0> + |1>) / sqrt(2)."
        ),
    },
    {
        "title": "Variational Quantum Eigensolver (VQE)",
        "source": "seed",
        "text": (
            "VQE is a hybrid quantum-classical algorithm to estimate ground‐state energies. "
            "It prepares a parameterized quantum state on the quantum computer, measures expectation values, "
            "and uses a classical optimizer to update parameters to minimize the energy."
        ),
    },
]

def chunk_text(text: str, chunk_size: int = 400, overlap: int = 80) -> List[str]:
    words = text.split()
    if len(words) <= chunk_size:
        return [" ".join(words)]
    chunks = []
    i = 0
    while i < len(words):
        chunk = words[i : i + chunk_size]
        chunks.append(" ".join(chunk))
        i += chunk_size - overlap
    return chunks

def extract_text_from_pdf(file_path: str) -> str:
    text = []
    try:
        with open(file_path, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            for p in reader.pages:
                try:
                    txt = p.extract_text()
                    if txt:
                        text.append(txt)
                except Exception:
                    continue
    except Exception as e:
        st.warning(f"Failed reading PDF {file_path}: {e}")
    return "\n".join(text)

#### -----------------------
#### Embedding + FAISS index
#### -----------------------

class SimpleRAGIndex:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", dim: int = 384):
        self.embed_model = SentenceTransformer(model_name)
        self.dim = dim
        self.index = None
        self.metadatas: List[Dict] = []
        self.embeddings = None

    def build(self, docs: List[Dict[str, str]]):
        chunks = []
        metas = []
        for doc in docs:
            text = doc.get("text", "")
            title = doc.get("title", "")
            source = doc.get("source", "")
            for c in chunk_text(text):
                chunks.append(c)
                metas.append({"title": title, "source": source, "text": c})

        if not chunks:
            raise ValueError("No text to index")

        embeddings = self.embed_model.encode(chunks, convert_to_numpy=True, show_progress_bar=False)
        embeddings = embeddings.astype("float32")
        self.embeddings = embeddings
        self.metadatas = metas

        faiss.normalize_L2(embeddings)
        self.index = faiss.IndexFlatIP(self.dim)
        self.index.add(embeddings)
        st.success(f"Indexed {len(chunks)} chunks from {len(docs)} documents.")

    def query(self, q: str, k: int = 4) -> List[Tuple[Dict, float]]:
        q_emb = self.embed_model.encode([q], convert_to_numpy=True)
        q_emb = q_emb.astype("float32")
        faiss.normalize_L2(q_emb)
        if self.index is None or self.index.ntotal == 0:
            return []
        D, I = self.index.search(q_emb, k)
        results = []
        for idx, score in zip(I[0], D[0]):
            if idx < 0 or idx >= len(self.metadatas):
                continue
            m = self.metadatas[idx]
            results.append((m, float(score)))
        return results

#### -----------------------
#### Gemini API interface
#### -----------------------

def generate_with_gemini(prompt: str, model: str = "gemini-2.5-flash", max_tokens: int = 512) -> str:
    if not GEMINI_AVAILABLE:
        raise RuntimeError("Gemini SDK (google.generativeai) not installed. Install with `pip install google-generativeai`.")
    # Read API key from environment (do NOT hardcode)
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not set in environment. Set it and restart the app.")
    # configure client and call model
    genai.configure(api_key=api_key)
    try:
        model_obj = genai.GenerativeModel(model)
        response = model_obj.generate_content(prompt)
        return getattr(response, "text", str(response)).strip()
    except Exception as e:
        # surface a clear error
        raise RuntimeError(f"Gemini generation failed: {e}")

def answer_from_retrieval(query: str, retrieved: List[Tuple[Dict, float]]) -> str:
    ctx_parts = []
    for i, (m, score) in enumerate(retrieved, 1):
        title = m.get("title", "unknown")
        src = m.get("source", "")
        text = m.get("text", "")
        snippet = text if len(text) < 800 else text[:800] + "..."
        ctx_parts.append(f"[{i}] TITLE: {title} | SOURCE: {src}\n{snippet}\n")

    context_block = "\n\n".join(ctx_parts)
    prompt = (
        f"Context excerpts (use ONLY these to answer):\n\n{context_block}\n\n"
        f"User question: {query}\n\n"
        "Instructions:\n"
        "- Answer concisely and directly using the context above.\n"
        "- Cite which excerpt you used by [number]. Example: '… (see [1]).'\n"
        "- If the context does not contain the answer, reply: 'I don’t know based on the provided sources.'\n"
        "- If you give an inference beyond the context, label it as 'Inference: …'\n"
    )
    answer = generate_with_gemini(prompt)
    return answer

#### -----------------------
#### Streamlit UI
#### -----------------------

st.title("🔮 Quantum Computing — RAG Chatbot (Gemini)")

col1, col2 = st.columns([2, 1])

with col2:
    st.markdown("### Index & Ingestion")
    st.info("Upload .txt/.md/.pdf files or use built-in seed docs.")
    uploaded_files = st.file_uploader("Upload docs (multiple)", accept_multiple_files=True, type=['txt','md','pdf'])
    use_seed = st.checkbox("Include built-in seed docs (recommended)", value=True)
    index_button = st.button("Build / Rebuild Index")

    st.markdown("---")
    st.markdown("### Settings")
    st.number_input("Retrieval top-k", min_value=1, max_value=10, value=4, key="topk")

with col1:
    if "history" not in st.session_state:
        st.session_state.history = []
    if "index_ready" not in st.session_state:
        st.session_state.index_ready = False
    if "rag" not in st.session_state:
        st.session_state.rag = None

    if index_button or not st.session_state.index_ready:
        docs = []
        if use_seed:
            docs.extend(SEED_DOCS)
        for f in uploaded_files or []:
            fname = f.name
            ext = fname.split(".")[-1].lower()
            with tempfile.NamedTemporaryFile(delete=False, suffix="."+ext) as tmp:
                tmp.write(f.getbuffer())
                tmp_path = tmp.name
            text = ""
            if ext in ("txt","md"):
                try:
                    with open(tmp_path, "r", encoding="utf8") as fh:
                        text = fh.read()
                except Exception as e:
                    st.warning(f"Could not read {fname}: {e}")
            elif ext == "pdf":
                text = extract_text_from_pdf(tmp_path)
            else:
                st.warning(f"Skipped {fname}: unsupported file type")
            if text.strip():
                docs.append({"title": fname, "source": "upload", "text": text})
        if not docs:
            st.info("No docs found yet — using built-in seed docs.")
            docs = SEED_DOCS.copy()

        with st.spinner("Building embeddings & FAISS index..."):
            try:
                rag = SimpleRAGIndex()
                rag.build(docs)
                st.session_state.rag = rag
                st.session_state.index_ready = True
            except Exception as e:
                st.error(f"Failed to build index: {e}")
                st.session_state.index_ready = False

    query = st.text_input("Ask a question about quantum computing:", key="query_input")
    if st.button("Send"):
        if not query:
            st.warning("Please type a question.")
        elif not st.session_state.index_ready:
            st.warning("Index not ready — build it first.")
        else:
            topk = st.session_state.get("topk", 4)
            rag = st.session_state.rag
            retrieved = rag.query(query, k=topk)
            with st.spinner("Generating answer..."):
                start = time.time()
                answer = answer_from_retrieval(query, retrieved)
                elapsed = time.time() - start
            st.session_state.history.append({
                "query": query,
                "answer": answer,
                "retrieved": retrieved,
                "time": elapsed
            })

    for item in reversed(st.session_state.history):
        st.markdown(f"**Q:** {item['query']}")
        st.markdown(f"**A:** {item['answer']}")
        with st.expander("Sources used (click)"):
            for j, (m, score) in enumerate(item['retrieved'], 1):
                st.markdown(f"**[{j}] {m.get('title','-')}** — source: {m.get('source','')}, score: {score:.3f}")
                snippet = m.get('text','')
                if len(snippet) > 800:
                    snippet = snippet[:800] + "..."
                st.write(snippet)
        st.caption(f"Response generated in {item['time']:.2f}s")
        st.markdown("---")

st.markdown("### Notes & Tips")
st.markdown("""
- Make sure you set environment variable `GEMINI_API_KEY` to your Google Gemini API key. :contentReference[oaicite:3]{index=3}  
- This simple app uses local embeddings and FAISS; for production you might switch to a managed vector DB, add a reranker, etc.  
- The model used is `gemini-2.5-flash` by default; you can change the `model=` parameter in `generate_with_gemini()` if you have access to others.  
- Chunking is basic; math/LaTeX heavy docs may need better handling.  
""")

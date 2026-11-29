import shutil
from pathlib import Path

import streamlit as st

from config import BASE_DIR, CHROMA_PATH, EMBEDDING_MODEL, LLM_MODEL, TOP_K, DEBUG
from ingest import run_ingestion
from src.document_qa.rag_pipeline import RAGPipeline
from src.document_qa.vector_store import  VectorStoreManager


UPLOAD_DIR = BASE_DIR / "uploads"


def save_uploads(files):
    """Replace older upload folder with the currently selected PDFs."""
    if UPLOAD_DIR.exists():
        shutil.rmtree(UPLOAD_DIR)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    for file in files:
        file_path = UPLOAD_DIR / file.name
        file_path.write_bytes(file.getbuffer())
        if DEBUG: 
            print(f"[DEBUG] - app.py - Uploaded file_name:: {file.name} in file_path :: {file_path}")
    return UPLOAD_DIR


def clear_index():
    """Delete the existing vectors so re-indexing doesn't create duplicates."""
    store = VectorStoreManager(
        persist_directory = CHROMA_PATH,
        embedding_model = EMBEDDING_MODEL,
    ).load_vector_store()
    store.delete_collection()
    if DEBUG: 
        print(f"[DEBUG] - app.py - Deleted existing vectors in {CHROMA_PATH}")


def index_documents(files):
    folder = save_uploads(files)
    clear_index()
    if DEBUG: 
        print(f"[DEBUG] - app.py - Indexing documents in {folder}")
    return run_ingestion(folder)


def ask(question):
    pipeline = RAGPipeline(
        chroma_path=CHROMA_PATH,
        embedding_model=EMBEDDING_MODEL,
        llm_model=LLM_MODEL,
        top_k=TOP_K,
    )
    return pipeline.query(question)


def format_sources(documents):
    sources = []
    for d in documents:
        text = d.page_content
        sources.append({
            "file": Path(d.metadata.get("source", "unknown")).name,
            "page": d.metadata.get("page",0)+1,
            "snippet": text[:300] + ("..." if len(text) > 300 else ""),
        })
    return sources


def render_sources(sources):
    if not sources:
        return
    with st.expander("Sources"):
        for source in sources:
            file_name = source["file"]
            page_number = source["page"]
            snippet = source["snippet"]
            st.markdown(f" ** {file_name}** - Page {page_number} ")
            st.caption(snippet)


# ---------- Session state -------------

if "messages" not in st.session_state:
    st.session_state.messages = []
if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []

# ------------Sidebar : Upload and Index ---------

with st.sidebar:
    st.header("Upload and Index")
    uploaded_files = st.file_uploader("PDF Files", type=["pdf"], accept_multiple_files=True)

    if st.button("Index Documents", disabled = not uploaded_files, type = "primary"):
        with st.spinner("Reading and indexing documents..."):
            try:
                chunks = index_documents(uploaded_files)
                st.session_state.indexed_files = [f.name for f in uploaded_files]
                st.session_state.messages = []
                st.success(f"Indexed {chunks} chunks from {len(uploaded_files)} documents")             
            except Exception as e:
                st.error(f"Error indexing documents: {str(e)}")

    if st.session_state.indexed_files:
        st.caption(" Currently indexed files:")
        for name in st.session_state.indexed_files:
            st.write(f"- {name}")

    st.divider()
    st.caption(f"Embeddings: {EMBEDDING_MODEL} . LLM: {LLM_MODEL} . Top-k: {TOP_K}")
    if st.button("Clear chat"):
        st.session_state.messages = []

#-------------------Main: Chat ------------------------------

st.title("📄 Document Q&A")

if not st.session_state.indexed_files:
    st.info("Upload one or more PDF files in the sidebar and click **Index documents** to start.")
    st.stop()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            render_sources(msg.get("sources", []))

question = st.chat_input("Ask a question about your documents.")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                result = ask(question)
                answer = result["answer"]
                sources = format_sources(result["documents"])
               
            except Exception as e:
                answer = f"Something went wrong: {e}"
                sources = []
        st.markdown(answer)
        render_sources(sources)


    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )




import streamlit as st

from src.document_loader import extract_text
from src.query_understanding import understand_query
from src.text_chunker import split_text
from src.vector_store import add_chunks, search_chunks

st.set_page_config(page_title="Knowledge Retrieval Platform", page_icon="📚", layout="wide")
st.title("AI-Based Knowledge Retrieval Platform")
st.caption("Milestone 1 | Knowledge Base Ingestion and RAG Retrieval")

st.info(
    "This is the first working baseline: upload documents, index their chunks, "
    "and retrieve relevant passages. Answer generation and multi-agent orchestration "
    "will be added in later iterations."
)

with st.sidebar:
    st.header("Knowledge base")
    uploaded_files = st.file_uploader(
        "Upload documents",
        type=["pdf", "docx", "txt", "csv"],
        accept_multiple_files=True,
    )
    chunk_size = st.number_input("Chunk size (characters)", min_value=300, max_value=2000, value=800, step=100)
    overlap = st.number_input("Chunk overlap (characters)", min_value=0, max_value=500, value=120, step=20)
    if overlap >= chunk_size:
        st.error("Overlap must be smaller than chunk size.")
        can_ingest = False
    else:
        can_ingest = True

    if st.button("Ingest uploaded documents", type="primary", disabled=not uploaded_files or not can_ingest):
        total_chunks = 0
        progress = st.progress(0)
        status = st.empty()
        for index, uploaded in enumerate(uploaded_files):
            try:
                text = extract_text(uploaded.name, uploaded.getvalue())
                chunks = split_text(text, int(chunk_size), int(overlap))
                if chunks:
                    add_chunks(chunks, uploaded.name)
                    total_chunks += len(chunks)
                    status.success(f"Indexed {uploaded.name}: {len(chunks)} chunks")
                else:
                    status.warning(f"No readable text found in {uploaded.name}")
            except Exception as exc:
                status.error(f"Could not process {uploaded.name}: {exc}")
            progress.progress((index + 1) / len(uploaded_files))
        st.session_state["last_ingested"] = total_chunks
        st.success(f"Ingestion finished. {total_chunks} chunks indexed.")

st.subheader("Ask your knowledge base")
query = st.text_input("Enter a question about your uploaded documents")
top_k = st.slider("Number of passages to retrieve", min_value=1, max_value=5, value=3)

if st.button("Search knowledge base", disabled=not query.strip()):
    try:
        query_result = understand_query(query.strip())
        with st.expander("Query understanding", expanded=False):
            st.write(f"Query type: {query_result.query_type}")
            st.write(f"Classification confidence: {query_result.classification_confidence:.0%}")
            st.write(f"Routing decision: {query_result.routing_decision}")
            st.write("Classification rule: " + " ".join(query_result.explanation))

        if query_result.requires_clarification:
            st.warning(
                "This query needs clarification before retrieval. "
                "Clarification interaction will be added in a future milestone."
            )
        else:
            results = search_chunks(query_result.original_query.strip(), top_k)

        if not query_result.requires_clarification and not results:
            st.warning("No indexed passages were found. Upload and ingest documents first.")
        elif not query_result.requires_clarification:
            for rank, item in enumerate(results, start=1):
                with st.expander(f"Result {rank} · {item['source']} · distance: {item['distance']:.4f}", expanded=(rank == 1)):
                    st.write(item["text"])
    except Exception as exc:
        st.error(f"Search failed: {exc}")

st.divider()
st.caption("Next: add two-domain evaluation, citations, response generation and agent orchestration.")

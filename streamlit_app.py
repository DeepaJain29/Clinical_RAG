"""Streamlit interface for the selected PMC-Patients Clinical RAG pipeline.

Winning config (from the experiment sweep): BGE-small, chunk 1200/150,
similarity search k=10. That chunking is already baked into the persisted
index on disk (./vector_store) -- only k / search_type / MMR lambda can be
changed at query time from this UI; chunking can't (would need a rebuild).
"""

from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone

import streamlit as st

import clinical_rag as pipeline

st.set_page_config(page_title="PMC-Patients Clinical RAG", page_icon="🩺", layout="wide")

CITATION_RE = re.compile(r"\[Patient:\s*([^\]]+)\]")


# ----------------------------------------------------------------------
# Cached resources
# ----------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading the selected Chroma index…")
def load_store():
    if not pipeline.VECTOR_STORE_DIR.exists():
        raise FileNotFoundError(f"Index not found: {pipeline.VECTOR_STORE_DIR.resolve()}")
    embeddings = pipeline.get_embedding_model()
    return pipeline.build_or_load_vectorstore(None, embeddings)


@st.cache_data(show_spinner="Reading indexed patient IDs…")
def indexed_patient_uids() -> set[str]:
    """Derive the set of indexed patient ids straight from the loaded
    collection's metadata -- no dependency on the raw corpus file being
    present on this machine. Paged to avoid SQLite's SQL-variable limit
    on large collections."""
    store = load_store()
    total = store._collection.count()
    uids: set[str] = set()
    batch_size = 1000
    for offset in range(0, total, batch_size):
        raw = store._collection.get(include=["metadatas"], limit=batch_size, offset=offset)
        uids.update(m.get("patient_uid") for m in raw["metadatas"] if m.get("patient_uid"))
    return uids


def make_retriever(store, search_type: str, k: int, fetch_k: int, lambda_mult: float):
    if search_type == "mmr":
        return store.as_retriever(
            search_type="mmr",
            search_kwargs={"k": k, "fetch_k": fetch_k, "lambda_mult": lambda_mult},
        )
    return store.as_retriever(search_type="similarity", search_kwargs={"k": k})


def unique_patient_ids(documents) -> list[str]:
    return list(dict.fromkeys(d.metadata.get("patient_uid", "unknown") for d in documents))


def highlight_citations(answer: str, valid_uids: set[str]) -> str:
    def _sub(match: re.Match) -> str:
        uid = match.group(1).strip()
        color = "#1a7f37" if uid in valid_uids else "#d1242f"
        label = "" if uid in valid_uids else " ⚠ not retrieved"
        return f":{('green' if uid in valid_uids else 'red')}[[Patient: {uid}]{label}]"
    return CITATION_RE.sub(_sub, answer)


def citation_summary(answer: str, valid_uids: set[str]) -> dict:
    cited = [m.strip() for m in CITATION_RE.findall(answer)]
    fabricated = [c for c in cited if c not in valid_uids]
    return {
        "citations_found": len(cited),
        "unique_patients_cited": len(set(cited)),
        "fabricated_citations": fabricated,
    }


# ----------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------

def main() -> None:
    st.title("PMC-Patients Clinical RAG")
    st.caption("Base index: BGE-small · chunks 1200/150 (fixed at build time)")
    st.warning(
        "Research prototype only. Retrieved cases and generated text are not medical advice "
        "and must not be used for diagnosis or treatment decisions."
    )

    try:
        store = load_store()
    except Exception as error:
        st.error(f"Could not load the persisted index: {error}")
        st.stop()

    with st.sidebar:
        st.header("Retrieval settings")
        search_type = st.selectbox("Search type", ["similarity", "mmr"], index=0)
        k = st.slider("Top-k patients", 3, 20, 10)
        fetch_k, lambda_mult = 30, 0.5
        if search_type == "mmr":
            fetch_k = st.slider("MMR candidate pool (fetch_k)", k, 60, 30)
            lambda_mult = st.slider("MMR λ (0=diverse, 1=relevant)", 0.0, 1.0, 0.5, 0.1)
        st.caption("Chunk size/overlap are baked into the index and can't change here.")

        st.divider()
        st.header("Index status")
        st.metric("Indexed chunks", store._collection.count())
        st.metric("Unique patients", len(indexed_patient_uids()))
        st.write(f"Path: `{pipeline.VECTOR_STORE_DIR}`")

        st.divider()
        if st.session_state.get("history"):
            st.header("Recent queries")
            for h in reversed(st.session_state.history[-5:]):
                st.caption(f"{h['time']} · {len(h['patient_ids'])} patients · {h['latency_ms']} ms")

    retriever = make_retriever(store, search_type, k, fetch_k, lambda_mult)

    query = st.text_area(
        "Query patient summary", height=200,
        placeholder="Paste a de-identified patient case summary here…",
    )
    retrieve = st.button("Find similar cases", type="primary", disabled=not query.strip())

    if retrieve:
        started = time.perf_counter()
        with st.spinner("Retrieving similar patient cases…"):
            documents = retriever.invoke(query.strip())
        latency_ms = round((time.perf_counter() - started) * 1000, 1)
        st.session_state.documents = documents
        st.session_state.query = query.strip()
        st.session_state.latency_ms = latency_ms
        st.session_state.setdefault("history", []).append({
            "time": datetime.now(timezone.utc).strftime("%H:%M:%S"),
            "patient_ids": unique_patient_ids(documents),
            "latency_ms": latency_ms,
        })

    if "documents" not in st.session_state:
        return

    documents = st.session_state.documents
    patient_ids = unique_patient_ids(documents)
    valid_uids = set(patient_ids)

    left, right = st.columns(2)

    with left:
        st.subheader("Retrieved patient cases")
        st.caption(f"{len(documents)} chunks from {len(patient_ids)} unique patients "
                   f"· {st.session_state.latency_ms} ms")
        st.code(", ".join(patient_ids), language=None)
        with st.expander("Inspect retrieved chunks", expanded=False):
            for rank, document in enumerate(documents, start=1):
                pid = document.metadata.get("patient_uid", "unknown")
                st.markdown(f"**#{rank} — Patient {pid}**")
                st.write(document.page_content)

    with right:
        st.subheader("Grounded explanation")
        if st.button("Generate explanation", type="secondary"):
            chain = pipeline.build_rag_chain(pipeline.get_llm())
            with st.spinner("Generating…"):
                try:
                    answer = pipeline.invoke_llm_with_retry(chain, {
                        "question": st.session_state.query,
                        "context": pipeline.format_docs_for_prompt(documents),
                    })
                    st.session_state.answer = answer
                except Exception as error:
                    st.error(f"Generation failed: {error}")

        if "answer" in st.session_state:
            answer = st.session_state.answer
            st.markdown(highlight_citations(answer, valid_uids))
            summary = citation_summary(answer, valid_uids)
            st.caption(
                f"{summary['citations_found']} citations · "
                f"{summary['unique_patients_cited']} unique patients cited"
                + (f" · ⚠ {len(summary['fabricated_citations'])} not in retrieved set"
                   if summary["fabricated_citations"] else "")
            )

            bundle = {
                "query": st.session_state.query,
                "retrieval_settings": {"search_type": search_type, "k": k,
                                        "fetch_k": fetch_k, "lambda_mult": lambda_mult},
                "retrieved_patient_ids": patient_ids,
                "answer": answer,
                "citation_check": summary,
            }
            st.download_button(
                "Download this result (JSON)",
                data=json.dumps(bundle, indent=2),
                file_name=f"clinical_rag_result_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                mime="application/json",
            )


if __name__ == "__main__":
    main()
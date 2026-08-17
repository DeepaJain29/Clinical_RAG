"""
Clinical Document Retrieval using RAG — PMC-Patients edition
==============================================================
Single-file prototype. Will be split into config/ + src/ once validated.

Dataset: PMC-Patients ReCDS benchmark, PPR (Patient-to-Patient Retrieval) task.
  - corpus.jsonl      : candidate patient summaries (what we index)
  - dev_queries.jsonl : query patient summaries (what we search with)
  - qrels_dev.tsv     : ground-truth relevance judgments (for real evaluation)

Pipeline:
  OFFLINE : load corpus -> chunk -> embed -> store in Chroma
  ONLINE  : query -> embed -> retrieve -> (a) score against qrels
                                           (b) generate a grounded explanation via Gemini
"""

from __future__ import annotations

import os
import sys
import json
import random
from pathlib import Path
from collections import defaultdict

import pandas as pd
from dotenv import load_dotenv
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


# =====================================================================
# CONFIG  (-> config/settings.py later)
# =====================================================================

load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    logger.error("GEMINI_API_KEY not found. Add it to your .env file.")
    sys.exit(1)

# --- Paths ---
PMC_DIR = Path("./PMC-Patients-ReCDS")
CORPUS_PATH = PMC_DIR / "PPR" / "corpus.jsonl"
DEV_QUERIES_PATH = PMC_DIR / "queries" / "dev_queries.jsonl"
DEV_QRELS_PATH = PMC_DIR / "PPR" / "qrels_dev.tsv"
# Winner from the retrieval sweep. This is a persisted Chroma collection, so
# the interactive application only loads it; it never re-embeds the corpus.
VECTOR_STORE_DIR = Path("./experiments/indexes/bge_small__c1200_o150")
INDEXED_CORPUS_PATH = Path("./PMC-Patients-ReCDS-sample/corpus.jsonl")

# --- Sampling (IMPORTANT: full corpus is 155.2k docs — start small) ---
CORPUS_SAMPLE_SIZE = 20000     # number of corpus patients to actually index
NUM_EVAL_QUERIES = 50         # number of dev queries to evaluate retrieval against
RANDOM_SEED = 42

# --- Chunking ---
# Patient summaries average ~400 words (~2000 chars), shorter and more
# uniform than free-text hospital notes, so we use a slightly larger
# chunk_size than the MIMIC version — many summaries will fit in 1-2 chunks.
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 150

# --- Embedding ---
EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

# --- Retrieval (interactive / generation use) ---
SEARCH_TYPE = "similarity"
K = 10

# --- Retrieval (evaluation use — raw similarity, larger pool) ---
EVAL_TOP_K = 10          # how many *unique patients* we score against qrels
EVAL_FETCH_CHUNKS = 40   # how many raw chunks to pull before de-duplicating to patients

# --- Gemini ---
GEMINI_MODEL = "gemini-2.5-flash-lite"
TEMPERATURE = 0.1
TOP_P = 0.95
TOP_K = 40
MAX_OUTPUT_TOKENS = 1024


# =====================================================================
# src/data_loader.py  (Step 3/4)
# =====================================================================

def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Could not find {path}. Check PMC_DIR is set correctly.")
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def load_corpus_sample(sample_size: int, seed: int = RANDOM_SEED) -> list[dict]:
    """
    Load the PPR corpus and take a random subsample.
    Full corpus is 155.2k patients — we sample for a fast, iterable first build.
    """
    logger.info(f"Loading corpus from {CORPUS_PATH}")
    all_docs = load_jsonl(CORPUS_PATH)
    logger.info(f"Full corpus size: {len(all_docs)}")

    if sample_size and sample_size < len(all_docs):
        random.seed(seed)
        all_docs = random.sample(all_docs, sample_size)
        logger.info(f"Subsampled corpus to {len(all_docs)} documents")

    return all_docs


def load_dev_queries() -> list[dict]:
    logger.info(f"Loading dev queries from {DEV_QUERIES_PATH}")
    queries = load_jsonl(DEV_QUERIES_PATH)
    logger.info(f"Loaded {len(queries)} dev queries")
    return queries


def load_dev_qrels() -> pd.DataFrame:
    """TREC-style qrels with query-id, corpus-id, and score columns."""
    logger.info(f"Loading qrels from {DEV_QRELS_PATH}")
    qrels = pd.read_csv(DEV_QRELS_PATH, sep="\t").rename(columns={
        "query-id": "query_id",
        "corpus-id": "corpus_id",
    })
    logger.info(f"Loaded {len(qrels)} qrel judgments")
    return qrels


# =====================================================================
# src/chunking.py  (Step 7)
# =====================================================================

def corpus_records_to_documents(records: list[dict]) -> list[Document]:
    """
    Convert raw corpus JSONL records into LangChain Documents.
    Each corpus record: {"_id": patient_uid, "title": "", "text": summary}
    We keep the original patient_uid in metadata BEFORE chunking, so that
    after chunking we can always map a chunk back to its source patient —
    critical for evaluation, since qrels are per-patient, not per-chunk.
    """
    docs = []
    for r in records:
        text = (r.get("text") or "").strip()
        if not text:
            continue
        docs.append(
            Document(
                page_content=text,
                metadata={"patient_uid": r["_id"]},
            )
        )
    logger.info(f"Converted {len(docs)} corpus records into Documents")
    return docs


def chunk_documents(docs: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    logger.info(f"Split {len(docs)} documents into {len(chunks)} chunks")
    return chunks


# =====================================================================
# src/embeddings.py  (Step 8)
# =====================================================================

class BGEHuggingFaceEmbeddings(HuggingFaceEmbeddings):
    def embed_query(self, text: str) -> list[float]:
        # Match the query representation used when the selected experiment
        # index was built.
        return super().embed_query(
            BGE_QUERY_INSTRUCTION + text.replace("\n", " ")
        )


def get_embedding_model() -> HuggingFaceEmbeddings:
    return BGEHuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={"device": "cpu", "local_files_only": True},
        encode_kwargs={"normalize_embeddings": True},
    )


# =====================================================================
# src/vectorstore.py  (Step 9)
# =====================================================================

def build_or_load_vectorstore(chunks: list[Document] | None,
                               embedding_model: HuggingFaceEmbeddings) -> Chroma:
    if VECTOR_STORE_DIR.exists() and any(VECTOR_STORE_DIR.iterdir()):
        logger.info(f"Loading existing vector store from {VECTOR_STORE_DIR}")
        vectorstore = Chroma(
            collection_name="patient_chunks",
            persist_directory=str(VECTOR_STORE_DIR),
            embedding_function=embedding_model,
        )
        if vectorstore._collection.count() > 0:
            return vectorstore
        logger.warning(f"Existing vector store at {VECTOR_STORE_DIR} is empty; rebuilding it.")

    if not chunks:
        raise ValueError("No existing vector store found and no chunks provided to build one.")

    logger.info(f"Building new vector store with {len(chunks)} chunks "
                f"(embedding {len(chunks)} chunks — this can take a few minutes on CPU)")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=str(VECTOR_STORE_DIR),
    )
    logger.info(f"Vector store persisted to {VECTOR_STORE_DIR}")
    return vectorstore


# =====================================================================
# src/retriever.py  (Step 10)
# =====================================================================

def get_similarity_retriever(vectorstore: Chroma):
    """Retrieve the ten nearest chunks for the interactive generation path."""
    return vectorstore.as_retriever(
        search_type=SEARCH_TYPE,
        search_kwargs={"k": K},
    )


def retrieve_unique_patients(vectorstore: Chroma, query_text: str,
                              top_k: int, fetch_chunks: int) -> list[str]:
    """
    Used for the evaluation path. Qrels are per-PATIENT, but our index is
    per-CHUNK (a patient summary may have been split into 1-3 chunks).
    We over-fetch chunks via plain similarity search, then de-duplicate
    down to unique patient_uids in rank order, and return the top_k.
    """
    results = vectorstore.similarity_search(query_text, k=fetch_chunks)
    seen = set()
    ranked_patients = []
    for doc in results:
        uid = doc.metadata.get("patient_uid")
        if uid and uid not in seen:
            seen.add(uid)
            ranked_patients.append(uid)
        if len(ranked_patients) >= top_k:
            break
    return ranked_patients


# =====================================================================
# src/evaluation.py  (Step 15) — real IR metrics against qrels
# =====================================================================

def build_qrels_lookup(qrels_df: pd.DataFrame) -> dict[str, set[str]]:
    """query_id -> set of relevant corpus_ids (any score >= 1 counts as relevant)."""
    lookup = defaultdict(set)
    for _, row in qrels_df.iterrows():
        lookup[row["query_id"]].add(row["corpus_id"])
    return lookup


def precision_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if not retrieved:
        return 0.0
    top_k = retrieved[:k]
    hits = sum(1 for r in top_k if r in relevant)
    return hits / len(top_k)


def recall_at_k(retrieved: list[str], relevant: set[str], k: int):
    if not relevant:
        return None  # undefined — no ground truth to recall against
    top_k = retrieved[:k]
    hits = sum(1 for r in top_k if r in relevant)
    return hits / len(relevant)


def reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float:
    for i, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant:
            return 1.0 / i
    return 0.0


def evaluate_retrieval(vectorstore: Chroma, queries: list[dict],
                        qrels_lookup: dict, indexed_patient_uids: set,
                        num_queries: int, top_k: int, fetch_chunks: int) -> dict:
    """
    Runs retrieval for a sample of queries and computes Precision@k,
    Recall@k, and MRR against the qrels ground truth.

    IMPORTANT CAVEAT: because we only indexed a SAMPLE of the full 155.2k
    corpus, some qrels-relevant patients won't be in our index at all.
    We restrict relevant-sets to only those present in our sampled corpus,
    and report coverage so the numbers aren't misleadingly low.
    """
    evaluable_queries = []
    for q in queries:
        qid = q["_id"]
        relevant = qrels_lookup.get(qid, set())
        relevant_in_sample = relevant & indexed_patient_uids
        if relevant_in_sample:
            evaluable_queries.append((q, relevant_in_sample))

    logger.info(f"{len(evaluable_queries)} / {len(queries)} dev queries have "
                f"at least one relevant doc inside the {len(indexed_patient_uids)}-doc sample")

    if not evaluable_queries:
        logger.warning("No evaluable queries found — try a larger CORPUS_SAMPLE_SIZE.")
        return {}

    random.seed(RANDOM_SEED)
    eval_subset = random.sample(evaluable_queries, min(num_queries, len(evaluable_queries)))

    precisions, recalls, rr_scores = [], [], []
    for q, relevant_in_sample in eval_subset:
        retrieved = retrieve_unique_patients(vectorstore, q["text"], top_k, fetch_chunks)
        precisions.append(precision_at_k(retrieved, relevant_in_sample, top_k))
        recalls.append(recall_at_k(retrieved, relevant_in_sample, top_k))
        rr_scores.append(reciprocal_rank(retrieved, relevant_in_sample))

    return {
        "num_queries_evaluated": len(eval_subset),
        "coverage_pct": round(100 * len(evaluable_queries) / len(queries), 1),
        f"precision_at_{top_k}": round(sum(precisions) / len(precisions), 4),
        f"recall_at_{top_k}": round(sum(recalls) / len(recalls), 4),
        "mrr": round(sum(rr_scores) / len(rr_scores), 4),
    }


# =====================================================================
# src/prompts.py  (Step 11)
# =====================================================================

RAG_PROMPT = ChatPromptTemplate.from_template(
    """You are a clinical case-comparison assistant. Given a query patient's
case summary and several retrieved similar patient cases, explain what
makes the retrieved cases clinically similar to the query. Base your answer
ONLY on the text provided — do not introduce outside medical knowledge.

Query Patient Case:
{question}

Retrieved Similar Patient Cases:
{context}

Explain the key clinical similarities and differences across these cases,
citing each retrieved patient by their ID (e.g. [Patient: 12345678-1]):"""
)


def format_docs_for_prompt(docs: list[Document]) -> str:
    formatted = []
    for d in docs:
        uid = d.metadata.get("patient_uid", "unknown")
        formatted.append(f"[Patient: {uid}]\n{d.page_content}")
    return "\n\n---\n\n".join(formatted)


# =====================================================================
# src/llm.py  (Step 12)
# =====================================================================

def get_llm() -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model=GEMINI_MODEL,
        google_api_key=GEMINI_API_KEY,
        temperature=TEMPERATURE,
        top_p=TOP_P,
        top_k=TOP_K,
        max_output_tokens=MAX_OUTPUT_TOKENS,
    )


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
def invoke_llm_with_retry(chain, inputs) -> str:
    return chain.invoke(inputs)


# =====================================================================
# src/rag_pipeline.py  (Step 13)
# =====================================================================

def build_rag_chain(llm):
    return RAG_PROMPT | llm | StrOutputParser()


# =====================================================================
# MAIN — build index, run retrieval evaluation, then interactive RAG loop
# =====================================================================

def main():
    logger.info("=== Clinical Document Retrieval using RAG — PMC-Patients (PPR) ===")

    embedding_model = get_embedding_model()

    # ---- Load the selected experiment's already-built vector store ----
    if not (VECTOR_STORE_DIR.exists() and any(VECTOR_STORE_DIR.iterdir())):
        raise FileNotFoundError(
            f"Winning experiment index not found at {VECTOR_STORE_DIR}. "
            "Extract bge_small__c1200_o150 there before running the app."
        )
    vectorstore = build_or_load_vectorstore(None, embedding_model)
    indexed_patient_uids = {record["_id"] for record in load_jsonl(INDEXED_CORPUS_PATH)}

    # ---- Retrieval evaluation against qrels ----
    logger.info("Running retrieval evaluation against dev qrels...")
    dev_queries = load_dev_queries()
    dev_qrels = load_dev_qrels()
    qrels_lookup = build_qrels_lookup(dev_qrels)

    metrics = evaluate_retrieval(
        vectorstore=vectorstore,
        queries=dev_queries,
        qrels_lookup=qrels_lookup,
        indexed_patient_uids=indexed_patient_uids,
        num_queries=NUM_EVAL_QUERIES,
        top_k=EVAL_TOP_K,
        fetch_chunks=EVAL_FETCH_CHUNKS,
    )
    logger.info(f"Retrieval evaluation results: {metrics}")
    print("\n=== RETRIEVAL EVALUATION (vs. qrels_dev.tsv) ===")
    for k, v in metrics.items():
        print(f"{k}: {v}")

    # ---- Interactive RAG generation loop ----
    retriever = get_similarity_retriever(vectorstore)
    llm = get_llm()
    chain = build_rag_chain(llm)

    print("\nPipeline ready. Paste a patient case summary to find similar "
          "cases and get an explanation (or type 'exit' to quit).")
    while True:
        question = input("\nQuery patient summary: ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue
        try:
            documents = retriever.invoke(question)
            patient_ids = list(dict.fromkeys(
                document.metadata.get("patient_uid", "unknown") for document in documents
            ))
            print(f"Retrieved patient IDs: {', '.join(patient_ids)}")
            answer = invoke_llm_with_retry(chain, {
                "question": question,
                "context": format_docs_for_prompt(documents),
            })
            print(f"\nAnswer:\n{answer}")
        except Exception as e:
            logger.error(f"Failed to generate answer: {e}")


if __name__ == "__main__":
    main()

"""
Full-Corpus Experiment Orchestrator for PMC-Patients Clinical RAG
===============================================================
Orchestrates index building, retrieval runs, metric evaluations, and state tracking.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd
import yaml
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

ROOT = Path(__file__).resolve().parent
EXPERIMENTS = ROOT / "experiments"
INDEXES = EXPERIMENTS / "indexes"
RUNS = EXPERIMENTS / "runs"
TRACKER = EXPERIMENTS / "experiment_tracker.csv"
AGGREGATE = EXPERIMENTS / "dev_aggregate.csv"
STATUS = ROOT / "EXPERIMENT_STATUS.json"
CURRENT = ROOT / "CURRENT_EXPERIMENT.md"

TRACKER_FIELDS = [
    "run_id", "model_id", "model_name", "chunk_id", "chunk_size",
    "chunk_overlap", "retriever_id", "retriever_type", "top_k", "status", "split",
    "index_dir", "run_dir", "started_at", "completed_at", "notes"
]
METRIC_FIELDS = [
    "run_id", "split", "model_id", "model_name", "chunk_id",
    "chunk_size", "chunk_overlap", "retriever_id", "retriever_type", "top_k",
    "fetch_chunks", "candidate_pool", "lambda_mult", "num_queries", "mrr",
    "precision_at_k", "recall_at_k", "ndcg_at_k", "mean_query_latency_ms",
    "index_build_seconds", "corpus_records", "indexed_chunks", "completed_at"
]


def now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def write_json(path: Path, value: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temp.replace(path)


def read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def write_csv(path: Path, fields: List[str], rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def load_config(path: Path) -> Dict[str, Any]:
    with path.open(encoding="utf-8") as file:
        return yaml.safe_load(file)


def all_combinations(config: Dict[str, Any]) -> List[Dict[str, Any]]:
    combos = []
    for model in config["embedding_models"]:
        for chunk in config["chunk_configs"]:
            for retriever in config["retrievers"]:
                combos.append({
                    "run_id": f"{model['id']}__{chunk['id']}__{retriever['id']}",
                    "index_key": f"{model['id']}__{chunk['id']}",
                    "model": model, "chunk": chunk, "retriever": retriever,
                })
    return combos


def update_status(config: Dict[str, Any], state: str, combo: Dict[str, Any] | None) -> None:
    counts: Dict[str, int] = defaultdict(int)
    tracker_rows = read_csv(TRACKER)
    for row in tracker_rows:
        counts[row["status"]] += 1
    index_dir = str(INDEXES / combo["index_key"]) if combo else None
    run_dir = str(RUNS / combo["run_id"]) if combo else None
    remaining_index_runs = []
    if index_dir:
        remaining_index_runs = [
            row["run_id"] for row in tracker_rows
            if row["index_dir"] == index_dir and row["status"] != "completed"
        ]
    removable = state == "completed" and index_dir and not remaining_index_runs
    payload = {
        "updated_at": now(), "state": state,
        "current_run_id": combo["run_id"] if combo else None,
        "current_index_dir": index_dir, "current_run_dir": run_dir,
        "counts_by_status": dict(counts), "tracker_csv": str(TRACKER),
        "aggregate_csv": str(AGGREGATE),
        "safe_to_remove": [index_dir] if removable else [],
        "remaining_runs_using_current_index": remaining_index_runs,
        "remove_only_after": "Verify output files before removing index.",
    }
    write_json(STATUS, payload)
    lines = ["# Experiment status", "", f"Updated: `{payload['updated_at']}`",
             f"State: **{state}**", f"Current run: `{payload['current_run_id'] or 'none'}`",
             "", "## Progress", ""]
    lines += [f"- {key}: {value}" for key, value in sorted(counts.items())]
    lines += ["", "## Files", "", f"- Tracker: `{TRACKER.relative_to(ROOT)}`",
              f"- Aggregate metrics: `{AGGREGATE.relative_to(ROOT)}`"]
    CURRENT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def initialise(config: Dict[str, Any]) -> None:
    existing = {row["run_id"]: row for row in read_csv(TRACKER)}
    for combo in all_combinations(config):
        if combo["run_id"] not in existing:
            model, chunk, retriever = combo["model"], combo["chunk"], combo["retriever"]
            existing[combo["run_id"]] = {
                "run_id": combo["run_id"], "model_id": model["id"], "model_name": model["model_name"],
                "chunk_id": chunk["id"], "chunk_size": chunk["chunk_size"], "chunk_overlap": chunk["chunk_overlap"],
                "retriever_id": retriever["id"], "retriever_type": retriever["type"], "top_k": retriever["top_k"],
                "status": "pending", "split": "dev", "index_dir": str(INDEXES / combo["index_key"]),
                "run_dir": str(RUNS / combo["run_id"]), "started_at": "", "completed_at": "", "notes": "",
            }
    write_csv(TRACKER, TRACKER_FIELDS, list(existing.values()))
    if not AGGREGATE.exists():
        write_csv(AGGREGATE, METRIC_FIELDS, [])
    update_status(config, "initialized", None)


def update_tracker(run_id: str, **updates: str) -> None:
    rows = read_csv(TRACKER)
    for row in rows:
        if row["run_id"] == run_id:
            row.update({key: str(value) for key, value in updates.items()})
            write_csv(TRACKER, TRACKER_FIELDS, rows)
            return
    raise KeyError(f"Unknown run ID: {run_id}")


class ExperimentEmbeddings(HuggingFaceEmbeddings):
    query_instruction: str = ""

    def embed_query(self, text: str) -> List[float]:
        prefix = self.query_instruction if self.query_instruction else ""
        return super().embed_query(prefix + text.replace("\n", " "))


def jsonl_batches(path: Path, batch_size: int, start_line: int):
    batch: List[Dict[str, Any]] = []
    line_number = 0
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if line_number <= start_line:
                continue
            record = json.loads(line)
            if not (record.get("text") or "").strip():
                continue
            batch.append(record)
            if len(batch) == batch_size:
                yield line_number, batch
                batch = []
    if batch:
        yield line_number, batch


def build_or_resume_index(combo: Dict[str, Any], config: Dict[str, Any]) -> Tuple[Chroma, Dict[str, Any]]:
    index_dir = INDEXES / combo["index_key"]
    index_dir.mkdir(parents=True, exist_ok=True)
    manifest_path, progress_path = index_dir / "index_manifest.json", index_dir / "build_progress.json"
    model, chunk = combo["model"], combo["chunk"]
    embeddings = ExperimentEmbeddings(
        query_instruction=model.get("query_instruction", ""), model_name=model["model_name"],
        model_kwargs={"device": "cuda" if os.environ.get("USE_CUDA") == "1" else "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    store = Chroma(collection_name="patient_chunks", persist_directory=str(index_dir), embedding_function=embeddings)
    progress = {"next_source_line": 0, "indexed_chunks": 0, "started_at": now()}
    if progress_path.exists():
        progress.update(json.loads(progress_path.read_text(encoding="utf-8")))
    corpus_path = ROOT / config["data"]["corpus_path"]
    total_records = sum(1 for _ in corpus_path.open(encoding="utf-8"))
    
    if progress["next_source_line"] >= total_records and manifest_path.exists():
        return store, json.loads(manifest_path.read_text(encoding="utf-8"))

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk["chunk_size"], chunk_overlap=chunk["chunk_overlap"],
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    started = time.perf_counter()
    for next_line, records in jsonl_batches(corpus_path, config["runtime"]["document_batch_size"], progress["next_source_line"]):
        source = [Document(page_content=record["text"].strip(), metadata={"patient_uid": record["_id"]}) for record in records]
        chunks = splitter.split_documents(source)
        chunks = [c for c in chunks if c.page_content and c.page_content.strip()]  # drop empty/None chunks
        CHROMA_MAX_BATCH = 4000  # safely under the 5461 cap
        for i in range(0, len(chunks), CHROMA_MAX_BATCH):
            sub_batch = chunks[i:i + CHROMA_MAX_BATCH]
            if sub_batch:
                store.add_documents(sub_batch)
                progress["indexed_chunks"] += len(sub_batch)
        progress["next_source_line"] = next_line
        progress["last_checkpoint_at"] = now()
        write_json(progress_path, progress)
        if next_line % 5000 == 0:
            print(f"Indexed {next_line}/{total_records} corpus records", flush=True)

    manifest = {
        "index_key": combo["index_key"], "embedding_model": model["model_name"],
        "query_instruction": model.get("query_instruction", ""), "chunk_size": chunk["chunk_size"],
        "chunk_overlap": chunk["chunk_overlap"], "corpus_path": str(corpus_path),
        "corpus_records": total_records, "indexed_chunks": progress["indexed_chunks"],
        "index_build_seconds": round(time.perf_counter() - started, 2), "completed_at": now(),
    }
    write_json(manifest_path, manifest)
    return store, manifest


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def relevance_lookup(path: Path) -> Dict[str, set[str]]:
    qrels = pd.read_csv(path, sep="\t", header=None, names=["query_id", "corpus_id", "score"])
    lookup: Dict[str, set[str]] = defaultdict(set)
    for row in qrels.itertuples(index=False):
        if row.score >= 1:
            lookup[str(row.query_id)].add(str(row.corpus_id))
    return lookup


def retrieve(store: Chroma, query: str, retriever: Dict[str, Any]) -> List[str]:
    if retriever["type"] == "similarity":
        documents = store.similarity_search(query, k=retriever["fetch_chunks"])
    elif retriever["type"] == "mmr":
        documents = store.max_marginal_relevance_search(
            query, k=retriever["fetch_chunks"], fetch_k=retriever["candidate_pool"],
            lambda_mult=retriever["lambda_mult"],
        )
    else:
        raise ValueError(f"Unsupported retriever: {retriever['type']}")
    ids, seen = [], set()
    for document in documents:
        patient_id = document.metadata.get("patient_uid")
        if patient_id and patient_id not in seen:
            seen.add(patient_id)
            ids.append(patient_id)
        if len(ids) == retriever["top_k"]:
            break
    return ids


def evaluate(combo: Dict[str, Any], store: Chroma, config: Dict[str, Any], split: str, manifest: Dict[str, Any]) -> Dict[str, Any]:
    queries = load_jsonl(ROOT / config["data"][f"{split}_queries_path"])
    qrels = relevance_lookup(ROOT / config["data"][f"{split}_qrels_path"])
    retriever, k = combo["retriever"], combo["retriever"]["top_k"]
    rows, mrrs, precisions, recalls, ndcgs, latencies = [], [], [], [], [], []
    for number, query in enumerate(queries, start=1):
        started = time.perf_counter()
        try:
            returned = retrieve(store, query["text"], retriever)
        except Exception as e:
            print(f"Skipping query {query['_id']} due to retrieval error: {e}", flush=True)
            continue
        latency = (time.perf_counter() - started) * 1000
        relevant = qrels.get(query["_id"], set())
        hits = [identifier in relevant for identifier in returned[:k]]
        hit_count = sum(hits)
        rr = next((1 / rank for rank, hit in enumerate(hits, start=1) if hit), 0.0)
        precision, recall = hit_count / k, hit_count / len(relevant) if relevant else 0.0
        dcg = sum(hit / math.log2(rank + 1) for rank, hit in enumerate(hits, start=1))
        ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(k, len(relevant)) + 1))
        ndcg = dcg / ideal if ideal else 0.0
        mrrs.append(rr); precisions.append(precision); recalls.append(recall); ndcgs.append(ndcg); latencies.append(latency)
        rows.append({
            "run_id": combo["run_id"], "query_id": query["_id"], "retrieved_patient_ids": json.dumps(returned),
            "relevant_patient_ids": json.dumps(sorted(relevant)), "reciprocal_rank": round(rr, 8),
            "precision_at_k": round(precision, 8), "recall_at_k": round(recall, 8),
            "ndcg_at_k": round(ndcg, 8), "latency_ms": round(latency, 2)
        })
        if number % 100 == 0:
            print(f"Evaluated {number}/{len(queries)} queries", flush=True)

    run_dir = RUNS / combo["run_id"]
    write_csv(run_dir / f"per_query_{split}.csv", list(rows[0]), rows)
    model, chunk = combo["model"], combo["chunk"]
    metrics = {
        "run_id": combo["run_id"], "split": split, "model_id": model["id"], "model_name": model["model_name"],
        "chunk_id": chunk["id"], "chunk_size": chunk["chunk_size"], "chunk_overlap": chunk["chunk_overlap"],
        "retriever_id": retriever["id"], "retriever_type": retriever["type"], "top_k": k,
        "fetch_chunks": retriever["fetch_chunks"], "candidate_pool": retriever.get("candidate_pool", ""),
        "lambda_mult": retriever.get("lambda_mult", ""), "num_queries": len(queries),
        "mrr": round(sum(mrrs) / len(mrrs), 6), "precision_at_k": round(sum(precisions) / len(precisions), 6),
        "recall_at_k": round(sum(recalls) / len(recalls), 6), "ndcg_at_k": round(sum(ndcgs) / len(ndcgs), 6),
        "mean_query_latency_ms": round(sum(latencies) / len(latencies), 2),
        "index_build_seconds": manifest["index_build_seconds"], "corpus_records": manifest["corpus_records"],
        "indexed_chunks": manifest["indexed_chunks"], "completed_at": now(),
    }
    write_json(run_dir / f"metrics_{split}.json", metrics)
    return metrics


def append_metrics(metrics: Dict[str, Any]) -> None:
    rows = [row for row in read_csv(AGGREGATE) if not (row["run_id"] == metrics["run_id"] and row["split"] == metrics["split"])]
    rows.append(metrics)
    write_csv(AGGREGATE, METRIC_FIELDS, rows)


def execute(combo: Dict[str, Any], config: Dict[str, Any], split: str) -> None:
    initialise(config)
    run_dir = RUNS / combo["run_id"]
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(run_dir / "config.json", {"model": combo["model"], "chunk": combo["chunk"], "retriever": combo["retriever"], "split": split})
    update_tracker(combo["run_id"], status="running", split=split, started_at=now(), notes="")
    update_status(config, "running", combo)
    try:
        store, manifest = build_or_resume_index(combo, config)
        metrics = evaluate(combo, store, config, split, manifest)
        append_metrics(metrics)
        update_tracker(combo["run_id"], status="completed", completed_at=now(), notes="Metrics saved.")
        update_status(config, "completed", combo)
        print(json.dumps(metrics, indent=2), flush=True)
    except BaseException as error:
        update_tracker(combo["run_id"], status="failed", notes=f"{type(error).__name__}: {error}")
        update_status(config, "failed", combo)
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiment_matrix.yaml")
    parser.add_argument("--initialize", action="store_true")
    parser.add_argument("--run-id")
    parser.add_argument("--next", action="store_true")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    args = parser.parse_args()
    config = load_config(ROOT / args.config)
    initialise(config)
    if args.initialize:
        print(f"Initialized {len(all_combinations(config))} planned runs in {TRACKER}")
        return
    combos = {combo["run_id"]: combo for combo in all_combinations(config)}
    run_id = args.run_id
    if args.next:
        completed = {row["run_id"] for row in read_csv(TRACKER) if row["status"] == "completed"}
        run_id = next((combo["run_id"] for combo in all_combinations(config) if combo["run_id"] not in completed), None)
    if not run_id:
        parser.error("Use --initialize, --run-id, or --next.")
    if run_id not in combos:
        parser.error(f"Unknown run ID: {run_id}")
    execute(combos[run_id], config, args.split)


if __name__ == "__main__":
    main()

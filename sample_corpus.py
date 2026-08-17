"""
sample_corpus.py
=================
Shrinks the PMC-Patients PPR corpus to a fixed-size, deterministic sample
WITHOUT ever holding the full 155k-record corpus in memory, and produces
matching filtered dev/test queries + qrels so every embedding-model x
chunk-config combination in experiment_matrix.yaml indexes the exact same
reduced corpus.

Why this fixes the crash:
  - Uses reservoir sampling (Algorithm R): streams corpus.jsonl line by
    line and only ever holds `sample_size` records in memory (~20k records
    x ~2KB = ~40MB), never the full 450MB+ file / 155k parsed objects.
  - This sampled corpus.jsonl becomes the ONLY corpus every experiment
    embeds. Each of the 4 embedding models x 3 chunk configs (12 unique
    index builds -- the 48 combos reuse these 12 indexes across retrievers,
    see run_experiments.py's build_or_resume_index) now embeds ~20k
    patients instead of 155k, which is what made every run crash/time out.

Usage:
    python sample_corpus.py \
        --corpus PMC-Patients-ReCDS/PPR/corpus.jsonl \
        --dev-queries PMC-Patients-ReCDS/queries/dev_queries.jsonl \
        --dev-qrels PMC-Patients-ReCDS/PPR/qrels_dev.tsv \
        --test-queries PMC-Patients-ReCDS/queries/test_queries.jsonl \
        --test-qrels PMC-Patients-ReCDS/PPR/qrels_test.tsv \
        --sample-size 20000 \
        --seed 42 \
        --out-dir PMC-Patients-ReCDS-sample

Then point experiment_matrix.yaml's data.* paths at the files written into
--out-dir. Nothing in run_experiments.py needs to change -- it just reads
whatever paths the config gives it.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path


def reservoir_sample_jsonl(path: Path, sample_size: int, seed: int) -> list[dict]:
    """
    Algorithm R reservoir sampling over a JSONL file.
    Memory use is O(sample_size), never O(total records), regardless of
    how large `path` is on disk.
    """
    rng = random.Random(seed)
    reservoir: list[dict] = []
    with path.open(encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if i < sample_size:
                reservoir.append(record)
            else:
                # Replace an existing element with probability sample_size/(i+1)
                j = rng.randint(0, i)
                if j < sample_size:
                    reservoir[j] = record
    return reservoir


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_qrels(path: Path) -> list[tuple[str, str, int]]:
    rows = []
    with path.open(encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        for row in reader:
            if not row:
                continue
            if row[0] == "query-id":
                continue
            qid, cid, score = row[0], row[1], int(row[2])
            rows.append((qid, cid, score))
    return rows


def write_qrels(path: Path, rows: list[tuple[str, str, int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerows(rows)


def filter_split(split_name: str, queries_path: Path, qrels_path: Path,
                   sampled_ids: set[str], out_dir: Path) -> dict:
    """
    Keep a qrels row only if its corpus_id survived the corpus sample.
    Keep a query only if it still has >=1 relevant doc after that filter
    (mirrors the coverage logic already used in clinical_rag.py's
    evaluate_retrieval, so numbers stay honestly comparable).
    """
    queries = load_jsonl(queries_path)
    qrels = load_qrels(qrels_path)

    kept_qrels = [(qid, cid, score) for qid, cid, score in qrels if cid in sampled_ids]
    relevant_per_query = defaultdict(int)
    for qid, _, score in kept_qrels:
        if score >= 1:
            relevant_per_query[qid] += 1

    kept_queries = [q for q in queries if relevant_per_query.get(q["_id"], 0) > 0]
    kept_query_ids = {q["_id"] for q in kept_queries}
    kept_qrels = [(qid, cid, score) for qid, cid, score in kept_qrels if qid in kept_query_ids]

    write_jsonl(out_dir / f"{split_name}_queries.jsonl", kept_queries)
    write_qrels(out_dir / f"qrels_{split_name}.tsv", kept_qrels)

    return {
        "split": split_name,
        "queries_total": len(queries),
        "queries_kept": len(kept_queries),
        "coverage_pct": round(100 * len(kept_queries) / len(queries), 1) if queries else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", required=True, type=Path)
    parser.add_argument("--dev-queries", required=True, type=Path)
    parser.add_argument("--dev-qrels", required=True, type=Path)
    parser.add_argument("--test-queries", type=Path)
    parser.add_argument("--test-qrels", type=Path)
    parser.add_argument("--sample-size", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()

    print(f"Reservoir-sampling {args.sample_size} records from {args.corpus} (seed={args.seed})...")
    sampled = reservoir_sample_jsonl(args.corpus, args.sample_size, args.seed)
    print(f"Sampled {len(sampled)} records (target was {args.sample_size}).")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out_dir / "corpus.jsonl", sampled)
    sampled_ids = {r["_id"] for r in sampled}

    reports = [filter_split("dev", args.dev_queries, args.dev_qrels, sampled_ids, args.out_dir)]
    if args.test_queries and args.test_qrels:
        reports.append(filter_split("test", args.test_queries, args.test_qrels, sampled_ids, args.out_dir))

    print("\n=== Coverage report (save this -- cite it next to any metrics you report) ===")
    for r in reports:
        print(f"{r['split']}: kept {r['queries_kept']}/{r['queries_total']} queries "
              f"({r['coverage_pct']}%) that still have >=1 relevant doc inside the sample")

    (args.out_dir / "SAMPLE_MANIFEST.json").write_text(
        json.dumps({
            "source_corpus": str(args.corpus), "sample_size": args.sample_size,
            "seed": args.seed, "actual_sampled": len(sampled), "reports": reports,
        }, indent=2),
        encoding="utf-8",
    )
    print(f"\nWrote sampled corpus + filtered queries/qrels to {args.out_dir}/")
    print("Point experiment_matrix.yaml's data.* paths at these files -- no changes needed in run_experiments.py.")


if __name__ == "__main__":
    main()

# Clinical RAG using PMC-Patients
## Project Understanding Document

> **Purpose**
>
> This document explains the complete project, architecture, experiment methodology, workflow, current progress, and remaining work. It is intended to provide enough context for any developer or LLM (ChatGPT, Claude, Gemini, Copilot, etc.) to understand and continue the project without reading the entire codebase.

---

# 1. Project Goal

## Problem Statement

Build a Clinical Retrieval-Augmented Generation (RAG) system capable of retrieving clinically similar patient cases from the PMC-Patients ReCDS Patient-to-Patient Retrieval (PPR) dataset.

Instead of choosing an embedding model or retrieval method arbitrarily, the system should scientifically compare multiple configurations and identify the best-performing one using standard Information Retrieval (IR) evaluation metrics.

The final selected configuration will power an interactive Clinical RAG application.

---

## Objectives

- Build a complete RAG pipeline.
- Compare multiple embedding models.
- Compare different chunking strategies.
- Compare retrieval methods.
- Evaluate using ground-truth relevance judgments (qrels).
- Select the best configuration.
- Build a final interactive Clinical RAG application using the winning configuration.

---

# 2. Dataset

Dataset:
PMC-Patients ReCDS (PPR)

Main files:

```
corpus.jsonl
```

Contains all patient summaries that will be indexed.

---

```
dev_queries.jsonl
```

Patient summaries used for development evaluation.

---

```
test_queries.jsonl
```

Patient summaries used only for final evaluation.

---

```
qrels_dev.tsv
```

Ground truth relevance labels for development.

---

```
qrels_test.tsv
```

Ground truth relevance labels for final testing.

---

# 3. High-Level Architecture

```
                    OFFLINE

Corpus
   │
   ▼
Chunk Documents
   │
   ▼
Generate Embeddings
   │
   ▼
Store in Chroma
   │
   ▼
Experiment Evaluation


                    ONLINE

User Query
     │
     ▼
Embedding
     │
     ▼
Retriever
     │
     ▼
Top Similar Patients
     │
     ▼
Gemini
     │
     ▼
Grounded Explanation
```

---

# 4. Overall Project Flow

```
Load Dataset

↓

Choose Experiment Configuration

↓

Chunk Documents

↓

Generate Embeddings

↓

Create Chroma Index

↓

Run Retrieval

↓

Evaluate against qrels

↓

Compute Metrics

↓

Save Results

↓

Repeat for Next Configuration

↓

Select Best Configuration

↓

Run Test Evaluation

↓

Final Clinical RAG

↓

Streamlit UI
```

---

# 5. Inputs

The project primarily consumes:

### Dataset

- corpus.jsonl
- dev_queries.jsonl
- test_queries.jsonl
- qrels_dev.tsv
- qrels_test.tsv

### Configuration

Experiment configuration defines:

- embedding model
- chunk size
- chunk overlap
- retrieval method
- retrieval parameters

### User Input

For the final application:

A patient case summary entered by the user.

---

# 6. Outputs

Every experiment generates:

```
Index
```

Persistent Chroma vector database.

---

```
metrics.json
```

Aggregate evaluation metrics.

---

```
per_query.csv
```

Metrics for every query.

---

```
config.json
```

Configuration used for the experiment.

---

```
run.log
```

Execution logs.

---

```
dev_aggregate.csv
```

Final comparison table containing every completed experiment.

---

```
experiment_tracker.csv
```

Tracks completed, running, and pending experiments.

---

# 7. Experiment Design

Each experiment is defined by:

```
Embedding Model
        ×
Chunk Size
        ×
Chunk Overlap
        ×
Retriever Configuration
```

Each unique combination creates exactly one index.

Example:

```
bge-small
800/100
Similarity
```

Another example:

```
bge-small
800/100
MMR λ=0.5
```

The second experiment reuses the same index because only the retrieval strategy changes.

---

# 8. Lifecycle of One Experiment

```
Choose Configuration

↓

Build Chroma Index

↓

Run ALL Retrieval Variants

↓

Evaluate using qrels

↓

Compute Metrics

↓

Save Results

↓

Append Aggregate CSV

↓

Archive Results

↓

Delete Index (only if no remaining retrieval variant requires it)

↓

Move to Next Experiment
```

---

## Important Rule

An index **must never be deleted immediately after retrieval**.

It can only be deleted after:

- every planned retrieval variant has finished
- evaluation has completed
- metrics have been saved
- results have been verified

---

# 9. Evaluation

Each experiment is evaluated using:

### Precision@K

Measures how many retrieved patients are relevant.

---

### Recall@K

Measures how many relevant patients were retrieved.

---

### Mean Reciprocal Rank (MRR)

Measures how early the first relevant patient appears.

---

### nDCG

Measures ranking quality.

---

### Query Latency

Average retrieval time.

---

The best configuration is selected using these metrics (primarily MRR, Recall, Precision, nDCG, and latency).

---

# 10. Final RAG Pipeline

After selecting the best experiment:

```
User Query

↓

Generate Query Embedding

↓

Search Winning Chroma Index

↓

Retrieve Similar Patients

↓

Pass Context + Query to Gemini

↓

Generate Grounded Clinical Explanation

↓

Return Response
```

---

# 11. Folder Structure

```
project/

├── configs/
├── experiments/
│   ├── indexes/
│   ├── runs/
│   ├── dev_aggregate.csv
│   └── experiment_tracker.csv
│
├── vector_store/
├── clinical_rag.py
├── run_experiments.py
├── COMMANDS.md
└── PROJECT_UNDERSTANDING.md
```

---

# 12. Current Project Status

## Completed

- Basic Clinical RAG prototype
- Chunking pipeline
- Embedding pipeline
- Chroma integration
- Similarity retrieval
- MMR retrieval
- Evaluation pipeline
- Gemini integration
- Interactive CLI
- Experiment runner
- Tracker
- Aggregate metrics
- Resume support

---

## Remaining

- Run all planned experiments.
- Compare metrics.
- Select winner.
- Evaluate winner on test set.
- Build Streamlit UI.
- Prepare final presentation/demo.

---

# 13. Common Workflow

For each experiment:

```
Build Index

↓

Run Similarity

↓

Run MMR Variants

↓

Evaluate

↓

Save Metrics

↓

Verify Outputs

↓

Delete Index

↓

Next Experiment
```

Repeat until all configurations are complete.

---

# 14. Commands

Typical workflow:

```
Initialize Experiments

↓

Run Experiment

↓

Resume if Interrupted

↓

Run Next Experiment

↓

Run Final Test

↓

Launch Final UI
```

Refer to `COMMANDS.md` for the exact commands.

---

# 15. Important Rules

- Never evaluate on the test dataset until the winning configuration has been selected.
- Never delete an index while another retrieval experiment still depends on it.
- MMR reuses an existing Chroma index.
- Changing the embedding model requires rebuilding the index.
- Changing chunk size or overlap requires rebuilding the index.
- Aggregate CSV is the final source for comparison tables.
- One index corresponds to one embedding model and one chunk configuration.

---

# 16. Current Development Strategy

The project is divided into two phases.

## Phase 1

Experimentation

Goal:

Find the best retrieval configuration.

Deliverable:

Evaluation metrics.

---

## Phase 2

Application

Goal:

Use the winning configuration to build the final Clinical RAG system.

Deliverable:

Interactive Streamlit application capable of retrieving clinically similar patients and generating grounded explanations using Gemini.

---

# 17. Quick Context for Another LLM

This project builds a Clinical Retrieval-Augmented Generation (RAG) system using the PMC-Patients PPR dataset. Multiple embedding models, chunking strategies, and retrieval methods are evaluated using qrels-based Information Retrieval metrics. Each embedding and chunk configuration creates one Chroma index, which is reused across all compatible retrieval experiments. Every experiment produces metrics that are appended to a central aggregate CSV. After all experiments are completed, the best-performing configuration is selected using development metrics and validated on the test set. The winning configuration is then used as the backend for an interactive Clinical RAG application powered by Gemini.
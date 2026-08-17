# Clinical RAG for PMC-Patients

A single-file retrieval-augmented generation (RAG) prototype for finding clinically similar patient case summaries in the PMC-Patients ReCDS benchmark. It indexes Patient-to-Patient Retrieval (PPR) records in Chroma, evaluates retrieval against the development relevance judgments, and provides an interactive, grounded comparison assistant powered by Gemini.

## What it does

1. Loads the selected 20,000-patient Chroma index built with `BAAI/bge-small-en-v1.5`, 1,200-character chunks, and 150-character overlap.
2. Retrieves the ten nearest chunks using similarity search.
3. Evaluates retrieval with Precision@10, Recall@10, and MRR against `qrels_dev.tsv`.
4. Lets you enter a patient summary and receive an explanation of the retrieved cases' clinical similarities and differences.

The generation prompt is constrained to the entered and retrieved case text; it is not a source of medical advice.

## Prerequisites

- Python 3.9 or newer
- A Google Gemini API key
- The PMC-Patients ReCDS dataset, placed in the directory layout below
- Internet access on the first run to download the embedding model from Hugging Face

## Setup

Create and activate a virtual environment, then install the dependencies:

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Copy the environment template and add your Gemini API key:

```bash
cp .env.example .env
```

Then edit `.env` and replace the placeholder. `.env` is intentionally ignored by Git, so never put an API key in source code, the README, or a committed configuration file.

## Required data and index

The benchmark data and Chroma indexes are local, large artifacts and are not committed to Git. Before running the interactive application, obtain the PMC-Patients ReCDS PPR dataset in accordance with its license and place it as follows:

```text
PMC-Patients-ReCDS/
├── PPR/
│   ├── corpus.jsonl
│   └── qrels_dev.tsv
└── queries/
    └── dev_queries.jsonl
```

The interactive application also needs the persisted winning index at `experiments/indexes/bge_small__c1200_o150/`. Restore a previously built copy of that directory, or build it with the experiment runner before using the CLI or Streamlit UI.

## Run

```bash
python clinical_rag.py
```

The application loads the already-built winning index from
`experiments/indexes/bge_small__c1200_o150/`; it does not re-embed the corpus.
The BGE model downloads to the local Hugging Face cache on its first use. Example
patient-summary inputs are in [`manual_test_queries.md`](manual_test_queries.md).

After retrieval evaluation completes, paste a patient case summary at the prompt. Type `exit` or `quit` to end the session.

## Web UI

Launch the Streamlit interface instead of the terminal prompt:

```bash
streamlit run streamlit_app.py
```

It shows the ten similarity-search results and their patient IDs, lets you inspect
the retrieved chunks, generates a grounded Gemini comparison on demand, and runs
the reproducible 50-query retrieval evaluation from the sidebar.

## Build and evaluate indexes

The experiment runner builds Chroma indexes and records retrieval metrics. It does not require a Gemini key.

```bash
# Create the experiment tracker
python run_experiments.py --initialize

# Build/evaluate the index used by the interactive application
python run_experiments.py --run-id bge_small__c1200_o150__similarity_k10 --split dev
```

Use `--next` to continue the configured matrix. See [`COMMANDS.md`](COMMANDS.md) for the full experiment workflow. `app.py` is currently a duplicate legacy entry point for `run_experiments.py`; use `run_experiments.py`.

## Configuration

Key options are defined near the top of [`clinical_rag.py`](clinical_rag.py):

| Setting | Default | Purpose |
| --- | ---: | --- |
| `CORPUS_SAMPLE_SIZE` | `20000` | Number of PPR patient records indexed. |
| `NUM_EVAL_QUERIES` | `50` | Development queries used for evaluation. |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1200` / `150` | Chunking used by the selected index. |
| `EMBEDDING_MODEL_NAME` | `BAAI/bge-small-en-v1.5` | Sentence embedding model. |
| `K` | `10` | Similarity-search results supplied to the interactive RAG prompt. |
| `EVAL_TOP_K` | `10` | Unique patients scored per evaluation query. |
| `GEMINI_MODEL` | `gemini-2.5-flash-lite` | Model used to generate case comparisons. |

To use a different model or chunking configuration, build and select a matching
index. Do not point this app at an index built with different embeddings.

## Data and evaluation notes

The PMC-Patients ReCDS dataset supports patient-to-patient clinical similarity retrieval. This project uses:

- `PMC-Patients-ReCDS/PPR/corpus.jsonl` — candidate patient summaries
- `PMC-Patients-ReCDS/queries/dev_queries.jsonl` — development query summaries
- `PMC-Patients-ReCDS/PPR/qrels_dev.tsv` — development relevance judgments

Because the default index is a deterministic sample of the full PPR corpus, evaluation only considers qrels-relevant patients present in that sample. The reported coverage percentage makes this limitation explicit.

For dataset details, licensing, and citation information, see [the dataset card](PMC-Patients-ReCDS/README.md).

## Project layout

```text
clinical-rag-pmc/
├── .env.example                         Template for the local Gemini key
├── README.md                            This guide
├── requirements.txt                     Python dependencies
├── clinical_rag.py                      CLI RAG application and retrieval evaluation
├── streamlit_app.py                     Browser UI for the same RAG pipeline
├── run_experiments.py                   Build/evaluate retrieval configurations
├── sample_corpus.py                     Create a smaller benchmark-data sample
├── app.py                               Legacy duplicate of run_experiments.py
├── test.py                              Minimal Gemini connectivity check
├── configs/
│   └── experiment_matrix.yaml           Experiment matrix and dataset paths
├── PMC-Patients-ReCDS/                  Required local benchmark data (ignored)
├── PMC-Patients-ReCDS-sample/           Optional local data sample (ignored)
├── experiments/
│   ├── indexes/                         Local persisted Chroma indexes (ignored)
│   ├── runs/                            Per-run metrics/results (ignored)
│   ├── experiment_tracker.csv           Experiment progress
│   └── dev_aggregate.csv                Aggregate development metrics
├── manual_test_queries.md               De-identified inputs for manual testing
├── COMMANDS.md                          Detailed experiment commands
└── PROJECT_UNDERSTANDING.md             Architecture and project background
```

Local environments, secrets, datasets, archives, Chroma databases, and generated indexes are excluded by [`.gitignore`](.gitignore). See [`COLAB_EXPERIMENT_FOLDER_STRUCTURE.md`](COLAB_EXPERIMENT_FOLDER_STRUCTURE.md) for a fuller experiment-artifact layout.

## Clinical-use notice

This is an experimental research prototype. Its retrieved cases and generated explanations must not be used as a substitute for professional clinical judgment, diagnosis, or treatment decisions.

# Experiment commands

Run commands from the project root. The pipeline uses the full PPR corpus and qrels.

## Initialise the tracker

```bash
source venv/bin/activate
python run_experiments.py --initialize
```

Edit `configs/experiment_matrix.yaml` before starting a new matrix; do not change it during an active run.

## Start the baseline

```bash
python run_experiments.py --run-id bge_small__c800_o100__similarity_k10 --split dev
```

For a Colab GPU:

```bash
export USE_CUDA=1
python run_experiments.py --run-id bge_small__c800_o100__similarity_k10 --split dev
```

## Continue

```bash
python run_experiments.py --run-id bge_small__c800_o100__mmr_l05_k10 --split dev
python run_experiments.py --next --split dev
```

Run every planned retrieval variant for an index before archiving it. Use test only after choosing finalists from dev:

```bash
python run_experiments.py --run-id YOUR_FINAL_RUN_ID --split test
```

## Preserve these files

- `experiments/dev_aggregate.csv` — final result-table source.
- `experiments/runs/<run_id>/` — config, qrels metrics, and per-query results.
- `experiments/indexes/<model>__<chunk>/` — reusable index; keep finalists.
- `EXPERIMENT_STATUS.json` and `CURRENT_EXPERIMENT.md` — active state and cleanup guidance.

Never remove an index while its tracker row is `running`. Copy and verify the completed run folder and aggregate CSV before removing an index.


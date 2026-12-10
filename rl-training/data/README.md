# Data Preparation

This directory generates and prepares:

1. **Stock held-out evaluation ledgers (B, D; optionally A, C)** from the published
   DIB General Ledger Data generator (Gronewald, Stephan, Rombach, & Fettke, 2026;
   CC BY 4.0, Zenodo DOI `10.5281/zenodo.22014653`).
2. **44 anonymized RL ledgers**: 40 training ledgers (`R10010`--`R10400`, seeds
   `10010, 10020, ..., 10400`) and 4 development ledgers (`V20010`--`V20040`, seeds
   `20010, 20020, ..., 20040`).
3. **Single-turn RL JSONL datasets** (`rl_jsonl/train.jsonl`, `eval_dev.jsonl`,
   `eval_B.jsonl`, `eval_D.jsonl`).

## Step 1: Download the public Zenodo generator

Download the two files from <https://doi.org/10.5281/zenodo.22014653> into
`data/raw/`:

- `data/raw/synthetic_data_4203.ipynb` (generator notebook)
- `data/raw/journal_entries_4203.csv` (published seed-42 ledger, only needed if
  you also prepare stock ledger A)

## Step 2: Generate and prepare all ledgers

```bash
# Generates 40 training + 4 dev anonymized ledgers + stock ledgers B and D:
bash data/build_all_ledgers.sh --jobs 4
```

Each seed takes ~3.5 minutes on a single CPU core (~40 minutes total at
`--jobs 4`). `prepare_random.py` deletes the raw ~31 MB CSVs after building the
Parquet files unless `--keep-csv` is passed.

## Step 3: Export single-turn RL JSONL dossiers

```bash
python data/export_rl_data.py --workers 4
```

Outputs under `data/rl_jsonl/`:

| File | Rows | Anomalies | Purpose |
|---|---:|---:|---|
| `train.jsonl` | 12,000 | 30.0% | RL training (300/ledger across 40 `R*` ledgers, shuffled) |
| `eval_dev.jsonl` | 2,000 | 30.0% | Dev checkpoint selection (4 `V*` ledgers, weighted to natural prevalence) |
| `eval_B.jsonl` | 2,002 | 40.1% | Held-out verification ledger B (weighted to natural prevalence) |
| `eval_D.jsonl` | 2,003 | 40.1% | Untouched blind test ledger D (weighted to natural prevalence) |

## Optional: Pre-training reward-variance check set

```bash
python data/build_base_check.py --out data/rl_jsonl/base_check_prompts.jsonl
```

Builds 128 dev cases (32 per dev ledger, 30% anomalies) for checking within-group
reward variance on the base model before starting RL training.

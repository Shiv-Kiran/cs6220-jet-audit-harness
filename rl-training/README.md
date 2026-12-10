# Single-Turn DAPO RL for Journal-Entry Testing

Training, data-generation, reward, and evaluation scripts for the single-turn reinforcement learning (RL) experiments on **Qwen3-30B-A3B** for the Journal-Entry Testing (JET) audit task:

- **Base model:** [`Qwen/Qwen3-30B-A3B`](https://huggingface.co/Qwen/Qwen3-30B-A3B) (Apache-2.0)
- **Data generator:** [DIB General Ledger Data](https://doi.org/10.5281/zenodo.22014653) (Gronewald et al., 2026; CC BY 4.0)
- **RL stack:** [Miles `v0.1.3`](https://github.com/radixark/miles/tree/v0.1.3) (`74f47d37c8`) + [Megatron-LM](https://github.com/NVIDIA/Megatron-LM) (`megatron-core 0.19.0`) + [NVIDIA emerging-optimizers `0.3.0`](https://github.com/NVIDIA/emerging-optimizers) (Muon) + [SGLang `0.5.23`](https://github.com/sgl-project/sglang)

---

## Directory Layout

```text
rl-training/
├── README.md
├── requirements-data.txt          # Python 3.9 + pandas<3 pins for deterministic data build
├── requirements-eval.txt          # SGLang / PyTorch / NumPy for sampling & pure-NumPy scoring
├── data/
│   ├── README.md                  # Zenodo download & data generation instructions
│   ├── generate_ledger.py         # Stock ledgers A-D from Zenodo notebook (seeds 42/1001/2002/3003)
│   ├── prepare_dataset.py         # Stock CSV -> leak-closed runtime/cases/heldout Parquet
│   ├── generate_random_ledger.py  # Anonymized RL ledgers (40 train R10010-R10400 + 4 dev V20010-V20040)
│   ├── prepare_random.py          # Anonymized CSV -> runtime/cases/heldout Parquet + manifest.json
│   ├── build_all_ledgers.sh       # End-to-end generator + Parquet preparation wrapper
│   ├── ledger_tools.py            # Leak-closed as-of-date Ledger queries + compact EV-0 dossier builder
│   ├── export_rl_data.py          # Exports train.jsonl, eval_dev.jsonl, eval_B.jsonl, eval_D.jsonl
│   └── build_base_check.py        # Builds 128-case dev check set for within-group variance verification
├── reward/
│   ├── __init__.py
│   ├── prompts.py                 # Single-turn system prompt (omitting account 1200) & user message
│   ├── reward.py                  # Verifiable Brier + claim traceability + schema reward
│   └── test_reward.py             # 13 unit tests
├── train/
│   ├── __init__.py
│   ├── miles_hooks.py             # Miles --custom-rm-path & --dynamic-sampling-filter-path hooks
│   ├── train_dapo.py              # Miles + Megatron-LM + SGLang DAPO training launcher
│   ├── convert_ckpt_to_hf.py      # Megatron torch_dist -> HF safetensors converter + tensor diff check
│   └── run_recipes.sh             # Ready-to-run commands for muon_fast, muon_slow, adamw, and smoke
└── eval/
    ├── __init__.py
    ├── metrics.py                 # Pure-NumPy weighted ROC-AUC
    ├── sample_sglang.py           # SGLang K-sample generator (T=1.0, top_p=1.0, max_new=512)
    ├── score_eval.py              # Natural-prevalence weighted ROC, AP, recall@56/193, per-marking recall
    ├── compare_heldout.py         # Paired 2,000-resample bootstrap comparison across checkpoints
    ├── score_base_check.py        # Pre-training within-group reward variance analyzer
    └── summarize_train_log.py     # Training-dynamics curves (reward vs baseline & kept-group yield)
```

---

## Specification

### 1. Leak-Closed Anonymized Data

In the stock DIB generator, anomalies M1--M6 belong to fixed users (Max, Fred, David) and M7 always uses account `1200`. Training directly on stock ledgers therefore learns names and account codes rather than auditing patterns. We generate 44 independent randomized ledgers (`R10010`--`R10400` for training, `V20010`--`V20040` for development):

- 0--3 extra users added to random scenario lists; all users renamed from a pool disjoint from `{Alice, Bob, Charlie, David, Fred, Max}` in both `user` and `text`.
- Random anomaly owner for each of M1--M6 and random source users for M2.
- Per-family injection counts scaled independently by $\text{Uniform}(0.4, 2.0)$.
- With probability $0.6$, a clean user gets 15--50% of normal entries shifted to 18:00--21:59 (off-hours decoy).
- M7 shadow bank account renumbered away from `1200` to a random code in `{1110, 1120, 1150, 1210, 1220, 1250, 1290}`.

Each case is flattened into a leak-closed as-of-date JSON dossier (`EV-0`) that omits user names on all linked `related_entries`, and each user message ends with ` /no_think` (Qwen3's soft non-thinking switch). Stock ledgers B and D stay strictly unseen during RL training and dev checkpoint selection.

### 2. Verifiable Reward (No LLM Judge)

Each completion must contain a single JSON object (optionally preceded by `<think>...</think>` or wrapped in a ` ```json ` fence) with `p_exception` $\in [0, 1]$, `verdict`, optional `risk_type` and `reasoning`, and 1--5 `claims` citing `EV-0`:

$$
R(\hat{y}, y) =
\begin{cases}
-1.0, & \text{if JSON parsing or schema validation fails}, \\
1 - (p_{\text{exc}} - y)^2 - 0.25 \cdot \mathbf{1}[\text{any claim untraceable in EV-0}], & \text{otherwise}.
\end{cases}
$$

- Numeric claims match any number in the cited evidence within `0.006` (ignoring thousands commas).
- Text claims match as case- and whitespace-insensitive substrings (preserving commas so verbatim dossier lines remain traceable).
- At the 30% training anomaly share, always answering $p = 0.30$ yields the constant baseline $1 - 0.30 \times 0.70 = 0.790$.

### 3. DAPO Objective & Optimizer Recipes

- **Rollout & batching:** 64 kept prompt groups $\times\ G = 8$ rollouts (`global_batch_size = 512`, 1 gradient update per batch), $T = 1.0$, `top_p = 1.0`, `max_new_tokens = 512`, file-order prompts (`--no-rollout-shuffle` over the deterministically shuffled `train.jsonl`).
- **Two 8-GPU layouts:**
  - `--layout colocate` (**default**): shares all 8 GPUs between the Megatron-LM actor (`TP=4`, sequence parallel, `EP=8`, `DP=2`) and four `TP=2` SGLang rollout engines (`train.py --colocate`), fitting all three recipes on 8$\times$80 GB GPUs.
  - `--layout async`: splits 8 GPUs into 4 Megatron-LM actor GPUs (`TP=4`, sequence parallel, `EP=4`) + 4 SGLang rollout GPUs (`2 x TP=2`) running asynchronous DAPO (`train_async.py --fully-async`, bounded staleness $\le 1$).
- **Policy objective:** Group-normalized advantages (`--advantage-estimator grpo`), token-level policy gradient loss (`--calculate-per-token-loss`), SGLang rollout log-probs (`--use-rollout-logprobs --skip-actor-forward-only`), decoupled clipping $(\varepsilon_{\text{low}} = 0.20,\ \varepsilon_{\text{high}} = 0.28)$, zero KL penalty ($\beta_{\text{KL}} = 0$), zero entropy bonus, gradient clip `1.0`.
- **Dynamic sampling:** `train/miles_hooks.py:range_filter` drops any prompt group whose 8 rewards span at most `0.05`.
- **Three optimizer recipes** (constant `--lr 1e-6`, weight decay `0.1`, Adam $\beta = (0.9, 0.98)$):
  - `adamw`: `--optimizer adam --lr 1e-6` with CPU optimizer offload (`--optimizer-cpu-offload --overlap-cpu-optimizer-d2h-h2d --use-precision-aware-optimizer`).
  - `muon_slow`: `--optimizer dist_muon --lr 1e-6 --muon-extra-scale-factor 10.0` (Muon on hidden 2D weight matrices with momentum `0.95`, Nesterov, 5 Newton--Schulz steps using `--muon-coefficient-type simple` `(3.4445, -4.7750, 2.0315)`, `shape_scaling` $\sqrt{\max(1, m/n)}$; auxiliary AdamW at `1e-6` on embeddings, output head, and 1D norms/biases; `--chunked-optimizer-state-offload` to host RAM while keeping BF16 weights and FP32 grads/masters sharded across actor GPUs).
  - `muon_fast` (**selected**): same as `muon_slow` with `--muon-extra-scale-factor 30.0`.

---

## Hardware & Software Setup

- **Data preparation & scoring:** Multi-core CPU machine with Python 3.9 and `requirements-data.txt` (`pandas < 3.0`).
- **RL training:** One 8-GPU node with $\ge 512$ GB host RAM (8$\times$80 GB GPUs run all three recipes under the default `--layout colocate`).
- **RL stack installation:** Follow the [Miles quick-start guide](https://miles.radixark.com/docs/getting-started/quick-start) with the tested package versions:
  - `miles` `v0.1.3` (`74f47d37c8`, <https://github.com/radixark/miles/tree/v0.1.3>)
  - `Megatron-LM` (`megatron-core 0.19.0`, <https://github.com/NVIDIA/Megatron-LM>)
  - `emerging-optimizers` `0.3.0` (<https://github.com/NVIDIA/emerging-optimizers>)
  - `sglang` `0.5.23` (<https://github.com/sgl-project/sglang>)
- **Base model download:**
  ```bash
  hf download Qwen/Qwen3-30B-A3B --local-dir /path/to/models/Qwen3-30B-A3B
  ```

---

## Running the Pipeline

Run all commands from inside `rl-training/`.

### Step 0: Verify the reward unit tests (no GPU)

```bash
python3 -m unittest discover -s reward -v
```

All 13 unit tests should pass.

### Step 1: Generate ledgers and export RL JSONL datasets (CPU)

1. Download `synthetic_data_4203.ipynb` (and optionally `journal_entries_4203.csv` for ledger A) from <https://doi.org/10.5281/zenodo.22014653> into `data/raw/`.
2. Generate and prepare the 40 training ledgers, 4 dev ledgers, and stock held-out ledgers B & D:
   ```bash
   pip install -r requirements-data.txt
   bash data/build_all_ledgers.sh --jobs 4
   ```
3. Export the single-turn RL datasets:
   ```bash
   python3 data/export_rl_data.py --workers 4
   ```
   This writes `data/rl_jsonl/{train,eval_dev,eval_B,eval_D}.jsonl`.

### Step 2 (Optional): Pre-training reward-variance sanity check (2 GPUs)

```bash
python3 data/build_base_check.py --out data/rl_jsonl/base_check_prompts.jsonl
python3 eval/sample_sglang.py \
  --model /path/to/models/Qwen3-30B-A3B \
  --out eval_out/base_check \
  --set base_t1=data/rl_jsonl/base_check_prompts.jsonl:8 \
  --tp 2
python3 eval/score_base_check.py \
  data/rl_jsonl/base_check_prompts.jsonl \
  eval_out/base_check/base_t1.jsonl
```

At `T=1.0` without thinking, the base model produces ~0% dropped groups and ~70% within-group reward variance, confirming strong learning signal for DAPO.

### Step 3: Run DAPO RL training (8 GPUs)

Set paths to your model directory and Miles / Megatron-LM checkouts, then launch any recipe (or a 2-step smoke test first):

```bash
export MODEL_DIR=/path/to/models
export MILES_DIR=/path/to/miles
export MEGATRON_DIR=/path/to/Megatron-LM

# Quick 2-update smoke test (recommended first):
bash train/run_recipes.sh smoke

# Full recipes (checkpoints saved every 25 updates):
bash train/run_recipes.sh muon_fast   # selected recipe (peaks at update 50, starves ~53)
bash train/run_recipes.sh muon_slow   # peaks at update 125 (starves ~141)
bash train/run_recipes.sh adamw       # peaks at update 50 (starves ~69)
```

Monitor training dynamics and DAPO equal-group starvation from `runs/<recipe>/samples.jsonl`:

```bash
python3 eval/summarize_train_log.py runs/muon_fast/samples.jsonl --window 64
```

Every recipe eventually hits DAPO equal-group starvation once predicted probabilities quantize onto a `0.1` grid (`0.1` vs `0.2` on a normal entry has Brier span `0.03 <= 0.05`, dropping `> 90%` of groups). Stop the run once kept-group yield collapses past the last saved pre-starvation checkpoint.

### Step 4: Convert checkpoints to Hugging Face safetensors (CPU)

Convert saved checkpoints by 1-indexed DAPO update number (or pass `--update latest`):

```bash
python3 train/convert_ckpt_to_hf.py \
  --run-dir runs/muon_fast \
  --update 25 50 \
  --base-hf "${MODEL_DIR}/Qwen3-30B-A3B" \
  --miles-dir "${MILES_DIR}" \
  --megatron-dir "${MEGATRON_DIR}"
```

This writes `runs/muon_fast/hf-v25` and `runs/muon_fast/hf-v50`, and verifies tensor keys, shapes, dtypes, and the fraction of modified elements relative to the base model.

### Step 5: Dev checkpoint selection on `eval_dev` (2 GPUs)

Score every saved checkpoint strictly on `eval_dev.jsonl` (`K = 4` samples per case at `T = 1.0`):

```bash
for CKPT in runs/muon_fast/hf-v25 runs/muon_fast/hf-v50; do
  TAG="$(basename "${CKPT}")"
  python3 eval/sample_sglang.py \
    --model "${CKPT}" \
    --out "eval_out/muon_fast_${TAG}" \
    --set eval_dev=data/rl_jsonl/eval_dev.jsonl:4 \
    --tp 2
  python3 eval/score_eval.py \
    data/rl_jsonl/eval_dev.jsonl \
    "eval_out/muon_fast_${TAG}/eval_dev.jsonl" \
    --out "eval_out/muon_fast_${TAG}/eval_dev_summary.json"
done
```

Select the checkpoint with highest `eval_dev` AP and `recall_at_56` (requiring `parse_ok > 0.99` and `untraceable < 0.01`).

### Step 6: One-shot blind held-out evaluation on ledgers B and D (2 GPUs)

Once checkpoint selection is frozen on `eval_dev`, sample and score each selected checkpoint (and the base model) once on `eval_B.jsonl` and `eval_D.jsonl`:

```bash
python3 eval/sample_sglang.py \
  --model "${MODEL_DIR}/Qwen3-30B-A3B" \
  --out eval_out/base \
  --set eval_B=data/rl_jsonl/eval_B.jsonl:4 \
  --set eval_D=data/rl_jsonl/eval_D.jsonl:4 \
  --tp 2

python3 eval/sample_sglang.py \
  --model runs/muon_fast/hf-v50 \
  --out eval_out/muon_fast_v50 \
  --set eval_B=data/rl_jsonl/eval_B.jsonl:4 \
  --set eval_D=data/rl_jsonl/eval_D.jsonl:4 \
  --tp 2

python3 eval/score_eval.py data/rl_jsonl/eval_B.jsonl eval_out/muon_fast_v50/eval_B.jsonl
python3 eval/score_eval.py data/rl_jsonl/eval_D.jsonl eval_out/muon_fast_v50/eval_D.jsonl
```

To compare multiple selected checkpoints with 2,000-resample 95% paired bootstrap confidence intervals against the base model:

```bash
python3 eval/compare_heldout.py data/rl_jsonl/eval_B.jsonl \
  --policy muon_fast_v50=eval_out/muon_fast_v50/eval_B.jsonl \
  --policy muon_slow_v125=eval_out/muon_slow_v125/eval_B.jsonl \
  --policy adamw_v50=eval_out/adamw_v50/eval_B.jsonl \
  --policy base=eval_out/base/eval_B.jsonl \
  --ref base
```

---

## Results Summary

Natural-prevalence weighted metrics ($K = 4$ samples per case at $T = 1.0$):

### Dev selection (`eval_dev`, 2,000 cases)

| Recipe | Update | Reward | ROC-AUC | AP | recall@56 | recall@193 | Parse OK | Untrace. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base `Qwen3-30B-A3B` | 0 | 0.583 | 0.637 | 0.060 | 0.142 | 0.350 | 97.0% | 34.9% |
| AdamW (`--lr 1e-6`) | 50 | 0.810 | 0.743 | 0.117 | 0.225 | 0.477 | 100.0% | 0.05% |
| Slow Muon (`scale 10x`) | 125 | 0.812 | 0.743 | 0.151 | 0.292 | 0.493 | 100.0% | 0.06% |
| **Fast Muon (`scale 30x`, selected)** | **50** | **0.822** | **0.750** | **0.175** | **0.323** | **0.495** | **100.0%** | **0.04%** |

### Held-out single-turn evaluation (`eval_B` 2,002 cases; `eval_D` 2,003 cases)

| Ledger | Model | ROC-AUC | AP | recall@56 | recall@193 |
|---|---|---:|---:|---:|---:|
| B | **Fast Muon `v50`** | **0.797** | **0.226** | **0.377** | 0.572 |
| B | Slow Muon `v125` | 0.787 | 0.194 | 0.325 | **0.592** |
| B | AdamW `v50` | 0.790 | 0.179 | 0.269 | 0.555 |
| B | Base `Qwen3-30B-A3B` | 0.669 | 0.064 | 0.157 | 0.380 |
| D | **Fast Muon `v50`** | **0.783** | **0.243** | **0.326** | 0.528 |
| D | Slow Muon `v125` | 0.774 | 0.170 | 0.289 | **0.547** |
| D | AdamW `v50` | 0.774 | 0.122 | 0.230 | 0.501 |
| D | Base `Qwen3-30B-A3B` | 0.636 | 0.062 | 0.136 | 0.356 |

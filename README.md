# CS 6220 Group 12 — Risk-Aware Self-Evolving LLM Agents for Journal-Entry Testing

**CS 6220 Big Data Systems and Analytics, Fall 2026**  
**Final Report:** [Group12.FinalReport.pdf](Group12.FinalReport.pdf) ([LaTeX source](final-report/Group12.FinalReport.tex))  
**Repository:** <https://github.com/Shiv-Kiran/cs6220-jet-audit-harness>

## 1. Overview

Automated journal-entry tests (JETs) flag roughly 24,000 entries per general ledger (~102k entries each), of which only ~3.3% are true anomalies. This project implements and evaluates (1) a leak-closed benchmark of four independent synthetic ledgers (`A`–`D`) with natural-prevalence scoring, (2) a tool-calling LLM **Investigator** and optional independent **Reviewer**, (3) a failure-driven **harness evolution loop** where an LLM Critic proposes small typed patches (`add_procedure`, `add_tool`, `set_middleware`) judged by both a performance gate and a risk-aware gate, and (4) single-turn DAPO + Muon RL post-training on procedurally anonymized ledgers (`rl-training/`).

On the untouched test ledger `D` (2,003 sampled cases representing 24,454 JET candidates), the risk gate prevented harmful timing patches from drifting away from the static harness, while the RL-fine-tuned `Qwen3-30B-A3B` Investigator with the independent Reviewer raised natural-prevalence precision from `3.3%` (JET rules alone) to `12.6%` (`31.4%` recall) and cut human review load from `1,000` to `82` entries per `1,000` candidates (versus `5.6%` precision and `300` reviews for the base `Qwen3-30B-A3B` + Reviewer).

## 2. Repository Layout

| Path | Role | Size (repo code) |
|---|---|---|
| [Group12.FinalReport.pdf](Group12.FinalReport.pdf) & [final-report/](final-report/Group12.FinalReport.tex) | Final report PDF, LaTeX source, and figures | — |
| [AUDITOR_DEMO.html](AUDITOR_DEMO.html) & [auditor-demo/](auditor-demo/build.py) | Offline auditor dashboard replay + HTML build script (`build.py`, `template.html`) | 2 files, 872 lines |
| [group-project/data/](group-project/data/README.md) | Ledgers `A`–`D` (`runtime/`, `cases/`, `heldout/`), raw Zenodo generator notebook, `manifest.json` | — |
| [group-project/scripts/](group-project/scripts/generate_ledger.py) | Deterministic ledger generation and leak-closed dataset preparation | 2 files, 449 lines |
| [group-project/agent/](group-project/agent/README.md) | Leak-closed ledger tools, Investigator (`probe_openai.py`, `probe.py`, `probe_gemini.py`), single-turn & SFT utilities | 10 files, 1,785 lines |
| [group-project/harness/](group-project/harness/loop.py) | Typed patch whitelist, built bundles, catalog tools, LLM Critic, performance/risk gates, evolution loop | 45 files, 2,610 lines |
| [group-project/analysis/](group-project/analysis/two_by_two.py) | Natural-prevalence ranking, paired bootstrap, 2x2 contrasts, per-type attribution, ML ceiling & LOUO baselines | 10 files, 1,141 lines |
| [group-project/runs/](group-project/runs/) | Saved JSONL execution traces across GPT-6.1-sol, Gemini 3.8 Flash, Qwen2.5, Qwen3 base, and Qwen3 RL | — |
| [group-project/reports/](group-project/reports/) | Saved JSON/text experiment outputs (`rq2.json`, `e6_*.json`, `e7_*.json`, `ab_*.json`, `st_*.json`) | — |
| [group-project/sft_cluster/](group-project/sft_cluster/job_ice_run.sh) | PACE ICE Slurm job wrappers for reproducible GPU inference and SFT experiments | 11 files, 803 lines |
| [rl-training/](rl-training/README.md) | Anonymized ledger generator, dossier exporter, verifiable Brier+traceability reward, DAPO+Muon training, checkpoint eval | 24 files, 2,866 lines |
| [group-project/REPLICATE_ON_OTHER_MODELS.md](group-project/REPLICATE_ON_OTHER_MODELS.md) | Protocol for evaluating additional models under the frozen tools and prompts | — |

## 3. Setup and Infrastructure

- **Offline checks & dashboard rebuild (local laptop, Python 3.12 recommended):**
  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  python -m pip install numpy "pandas<3" pyarrow
  ```
- **Data generation environment:** Python 3.9 with `pandas==1.4.3`, `numpy==1.23.1`, `scipy==1.8.1`, `pyarrow==21` (pins in [rl-training/requirements-data.txt](rl-training/requirements-data.txt)) so `generate_ledger.py` reproduces the Zenodo seed-42 CSV cell for cell.
- **Online inference (Georgia Tech PACE ICE):** Slurm partition `ice-gpu` (`1x NVIDIA H200` for Qwen3 / RL, `1x L40S` for Qwen2.5-32B-AWQ), Python `3.12.5`, CUDA `12.6.1`, `vLLM 0.34.0` with persistent cache under `~/scratch/audit-cache`.
- **RL post-training (8x NVIDIA A100 80 GB):** Miles `v0.1.3` + Megatron-LM (`megatron-core 0.19.0`) + `emerging-optimizers 0.3.0` + `SGLang 0.5.23`. See [rl-training/README.md](rl-training/README.md#hardware--software-setup).
- **Credentials (never committed):**
  - OpenAI Critic / baseline calls read `OPENAI_KEY` from a local `.env`.
  - Accessing the private RL Hugging Face model [`bds-2026-group12/qwen3-30b-a3b-audit-triage-rl`](https://huggingface.co/bds-2026-group12/qwen3-30b-a3b-audit-triage-rl) requires `hf auth login` with authorized team credentials.

## 4. Datasets and Leak-Closed Layout

All benchmark data derive from the **DIB General Ledger Data** generator ([Zenodo 22014653](https://doi.org/10.5281/zenodo.22014653), Gronewald et al., *Data in Brief* 69:113257, 2026; CC BY 4.0) covering FY 2023–2024 with 6 users (`Alice`–`Max`) and 850 injected anomalies across 8 markings (`M1`–`M8`):

| Ledger | Seed | Entries | Lines | JET Candidates | Candidate Anomalies | Frozen Sample | Role |
|---|---|---|---|---|---|---|---|
| `A` | `42` | 102,429 | 256,232 | 24,329 | 798 (3.28%) | 1,998 | Failure discovery (Critic may read `heldout/A`) |
| `B` | `1001` | 102,437 | 256,248 | 24,157 | 802 (3.32%) | 2,002 | Validation for both gates & baselines |
| `C` | `2002` | 102,413 | 256,200 | 24,184 | 800 (3.31%) | 2,000 | Disagreement confirmation (never decides) |
| `D` | `3003` | 102,413 | 256,200 | 24,454 | 803 (3.28%) | 2,003 | Frozen final test (`FINAL=1` required) |
| **Total** | — | **409,692** | **1,024,880** | **97,124** | **3,203** | **8,003** | ~9.4 MB runtime Parquet, ~3.2 MB labels, ~124 MB raw CSVs |

For RL post-training, [rl-training/data/generate_random_ledger.py](rl-training/data/generate_random_ledger.py) generates 40 anonymized training ledgers (`R10010`–`R10400`, 12,000 dossiers at 30% anomaly prevalence) and 4 dev ledgers (`V20010`–`V20040`, 2,000 dossiers weighted to natural prevalence) with disjoint user names, shuffled anomaly owners, clean off-hours decoys, and renumbered M7 shadow bank accounts.

**Data access boundaries:**
- `runtime/<L>/ledger.parquet`: the **only** table runtime agent tools may query (as-of `entered_date`, user omitted on linked entries).
- `cases/<L>/candidates.parquet` and `sample_main.parquet`: JET rule flags (`J1`–`J4`) and frozen shuffled `case_order` read by the runner.
- `heldout/<L>/labels.parquet` and `sample_design.parquet`: hidden labels, markings, `linked_user_mismatch` leak check, and stratum weights read only by offline scorers/gates (and Critic on `A` only).

To regenerate ledgers from the Zenodo notebook and verify hashes against [group-project/data/manifest.json](group-project/data/manifest.json):
```bash
cd group-project
for s in 42 1001 2002 3003; do python3.9 scripts/generate_ledger.py "$s" data/generated; done
python3.9 scripts/prepare_dataset.py
```
Full schema and validation details are in [group-project/data/README.md](group-project/data/README.md), [group-project/data/VALIDATION.md](group-project/data/VALIDATION.md), and [rl-training/data/README.md](rl-training/data/README.md).

## 5. Open-Source Components & Licenses

| Component | URL | Language / Format | License | Role & Size / Scope |
|---|---|---|---|---|
| **DIB General Ledger Generator** | <https://doi.org/10.5281/zenodo.22014653> | Python (Jupyter Notebook) | CC BY 4.0 | Upstream synthetic ledger generator (`synthetic_data_4203.ipynb`, **2,365 code lines** / 2,469 cell lines locally); extended with multi-seed splits (`A`–`D`) and 44 anonymized RL ledgers |
| **Qwen3-30B-A3B** | <https://huggingface.co/Qwen/Qwen3-30B-A3B> | Model weights (Safetensors) | Apache-2.0 | Base MoE Investigator (30B total / 3B active params, ~61 GB HF cache); also fine-tuned via DAPO+Muon |
| **Qwen2.5-32B-Instruct-AWQ** | <https://huggingface.co/Qwen/Qwen2.5-32B-Instruct-AWQ> | Model weights (AWQ 4-bit) | Apache-2.0 | Early-round Investigator baseline (32B AWQ, ~19 GB HF cache) |
| **vLLM** (`v0.34.0`) | <https://github.com/vllm-project/vllm> | Python / C++ / CUDA | Apache-2.0 | OpenAI-compatible serving engine with Hermes tool-call parser (upstream multi-backend inference framework) |
| **Miles** (`v0.1.3`) | <https://github.com/radixark/miles/tree/v0.1.3> | Python | Apache-2.0 | Asynchronous RL post-training orchestrator connecting Megatron-LM and SGLang |
| **NVIDIA Megatron-LM** (`megatron-core 0.19.0`) | <https://github.com/NVIDIA/Megatron-LM> | Python / CUDA | BSD-3-Clause | Distributed actor training backend (TP/EP/SP) for DAPO updates |
| **NVIDIA emerging-optimizers** (`0.3.0`) | <https://github.com/NVIDIA/emerging-optimizers> | Python (PyTorch) | Apache-2.0 | Distributed Muon optimizer (`dist_muon`) used on 2D hidden weights |
| **SGLang** (`0.5.23`) | <https://github.com/sgl-project/sglang> | Python / CUDA | Apache-2.0 | Rollout and checkpoint sampling engine during RL training and eval |
| **pandas** (`>=1.4,<3`), **NumPy**, **PyArrow**, **DuckDB**, **huggingface_hub** | [pandas](https://pandas.pydata.org) · [NumPy](https://numpy.org) · [PyArrow](https://arrow.apache.org) · [DuckDB](https://duckdb.org) · [HF Hub](https://github.com/huggingface/huggingface_hub) | Python / C / C++ / Cython | BSD-3-Clause / Apache-2.0 / MIT | Tabular Parquet queries (`runtime/L/ledger.parquet`), statistical metrics, SQL data validation, and model hub downloads |

*(Note: External upstream repositories listed above are installed as standard dependencies rather than vendored in this archive; only `synthetic_data_4203.ipynb` is vendored locally at `2,365` code lines.)*

## 6. Performance Measurement & Analysis Tools

Project hosting URL: <https://github.com/Shiv-Kiran/cs6220-jet-audit-harness>

| Tool | Description |
|---|---|
| [group-project/agent/probe.py](group-project/agent/probe.py) (`score`) | Scores single-run JSONL traces at natural 3.3% prevalence (recall, FP rate, precision, review burden per 1k, untraceable/unbacked claim rate, per-marking recall, `linked_user_mismatch` check) |
| [group-project/agent/score_single_turn.py](group-project/agent/score_single_turn.py) | Runs and scores single-turn dossier evaluations (E1) using 4-sample mean `p_exception` |
| [group-project/analysis/ranking.py](group-project/analysis/ranking.py) | Computes natural-prevalence ROC-AUC, weighted Average Precision, and tie-splitting `recall@56` / `recall@193` |
| [group-project/analysis/compare_ab.py](group-project/analysis/compare_ab.py) | Paired 2,000-resample bootstrap comparison (`seed=6220`) between any two runs on matched `entry_id`s |
| [group-project/analysis/compare_probes.py](group-project/analysis/compare_probes.py) | Multi-model / McNemar paired agreement and JET-rule lift comparisons across API and local runs |
| [group-project/analysis/two_by_two.py](group-project/analysis/two_by_two.py) | Paired bootstrap for the 2x2 `{Base, RL} x {H0, Hk}` design (`FINAL=1` enforced on `D`) |
| [group-project/analysis/attribution.py](group-project/analysis/attribution.py) | Per-anomaly-type attribution (`M1`–`M8`, normals), Reviewer overturn counts, and Table 16/17 Easy/Medium/Hard failure diagnostics (`FINAL=1` enforced on `D`) |
| [group-project/harness/gates.py](group-project/harness/gates.py) & [report_rq2.py](group-project/harness/report_rq2.py) | Evaluates candidate patches under the performance gate vs risk-aware gate (`recall_within_5`, `subtype_ok`, `trace_ok`, `stable_ok <= 2%`) and generates the RQ2 decision table |
| [rl-training/eval/score_eval.py](rl-training/eval/score_eval.py) & [compare_heldout.py](rl-training/eval/compare_heldout.py) | Natural-prevalence checkpoint evaluation on `eval_dev` and paired bootstrap vs GPT/Gemini baselines on `B` and `D` |
| [group-project/analysis/ml_ceiling.py](group-project/analysis/ml_ceiling.py), [louo_gbm.py](group-project/analysis/louo_gbm.py), [template_lookup.py](group-project/analysis/template_lookup.py) | Supervised LightGBM ceiling, leave-one-user-out generalization, and A-label template-lookup leak diagnostics |

## 7. Quick Checks (No GPU / No API Key) & Auditor Dashboard

1. **Interactive Auditor Dashboard:** Open [AUDITOR_DEMO.html](AUDITOR_DEMO.html) directly in Chrome, Safari, or Firefox and click **Play walkthrough** to inspect saved ledger `B` traces, evidence items, and ranked review queues. To rebuild it from `group-project/runs/` and `group-project/sft/eval_B_labels.jsonl`:
   ```bash
   python3 auditor-demo/build.py
   ```
2. **RL reward unit tests (pure Python stdlib, no dependencies):**
   ```bash
   cd rl-training
   python3 -m unittest discover -s reward -v
   ```
3. **Attribution self-test (pure Python stdlib):**
   ```bash
   cd group-project
   python3 analysis/attribution.py --selftest
   ```
4. **Harness, Critic, Ranking, and RQ2 offline checks** (inside `.venv` with `numpy`, `pandas<3`, `pyarrow`):
   ```bash
   cd group-project
   python3 harness/check.py
   python3 harness/critic_llm.py
   python3 analysis/ranking.py
   python3 harness/report_rq2.py --out reports/rq2.json
   ```

## 8. Running the Investigator, Evolution Loop, and Final Test

- **Local Investigator (`group-project/`):**
  ```bash
  python3 agent/probe_openai.py run --ledger B --base-url http://127.0.0.1:8000/v1 \
      --model Qwen/Qwen3-30B-A3B --harness v0 --no-think --workers 16 --out runs/test_B.jsonl
  ```
  Pass `--patches <id1> <id2>` to evaluate a patch list. Reruns automatically resume by skipping `entry_id`s already written to `--out` (and reject mismatched model/patch/no-think settings).
- **PACE ICE Slurm batch job (`group-project/`):**
  ```bash
  MODEL=Qwen/Qwen3-30B-A3B LEDGER=B PATCHES="" WORKERS=16 OUT=runs/out.jsonl \
      sbatch --export=ALL sft_cluster/job_ice_run.sh
  ```
  Ledger `D` requires `FINAL=1` (`FINAL=1 LEDGER=D ...`).
- **Evolution loop (`group-project/`):**
  ```bash
  LOOP_MODEL=Qwen/Qwen3-30B-A3B LOOP_CRITIC=llm python3 harness/loop.py
  ```
  `loop.py` reads cached proposals in `harness/proposals/` (or calls `gpt-6.1-sol` via `OPENAI_KEY` if missing), gates matching `B` runs, prints exact `sbatch` commands for any missing `A`/`B`/`C` runs, and tracks both the risk branch and performance branch. Commit newly proposed patch/proposal JSONs before submitting generated `sbatch` jobs.
- **Final test on Ledger `D` (`group-project/`):**
  ```bash
  FINAL=1 python3 analysis/two_by_two.py --ledger D \
      --base-h0 runs/Qwen_Qwen3-30B-A3B_D_v0_w16.jsonl \
      --base-hk runs/Qwen_Qwen3-30B-A3B_D_v0_w16.jsonl \
      --rl-h0 runs/bds-2026-group12_qwen3-30b-a3b-audit-triage-rl_D_v0_w16.jsonl \
      --rl-hk runs/bds-2026-group12_qwen3-30b-a3b-audit-triage-rl_D_v0_w16.jsonl \
      --out reports/e7_two_by_two_D.json

  FINAL=1 python3 analysis/attribution.py --preset D --out reports/attribution_D.json
  ```

## 9. Reproducing Tables and Figures in `Group12.FinalReport.pdf`

Run from `group-project/` (or `rl-training/` for RL training/eval tables):

| Report Table / Figure | Command | Primary Input Files |
|---|---|---|
| **Table 3–4, Fig. 10** (Datasets & schema) | `python3 scripts/prepare_dataset.py` (or inspect `data/manifest.json`) | `data/runtime/*/ledger.parquet`, `data/cases/*`, `data/heldout/*` |
| **Table 8, Fig. 4** (RL dev dynamics) | `cd rl-training && python3 eval/score_eval.py ...` & `eval/summarize_train_log.py` | RL `eval_dev.jsonl` + training logs (see [rl-training/README.md](rl-training/README.md)) |
| **Table 9, Fig. 5** (Single-turn held-out `B`/`D`) | `cd rl-training && python3 eval/compare_heldout.py ...` | Held-out RL SGLang samples vs `runs/B_v2_medium.jsonl` & `runs/gemini/B_v2_medium.jsonl` |
| **Table 11** (Static Investigators on `B`) | `python3 agent/probe.py score --ledger B --out <run>` | `runs/B_v2_medium.jsonl`, `runs/gemini/B_v2_medium.jsonl`, `runs/Qwen_Qwen2.5-32B-Instruct-AWQ_v0_full.jsonl`, `runs/Qwen_Qwen3-30B-A3B_B_v0_full_w16.jsonl`, `runs/bds-2026-group12_qwen3-30b-a3b-audit-triage-rl_B_v0_full_w16.jsonl` |
| **Table 12** (RL vs base paired bootstrap E1/E2) | `python3 analysis/compare_ab.py --a <base> --b <rl>` | E1: `runs/st/Qwen3-30B-A3B{_,-RL}_A.jsonl` (`reports/ab_A.json`); E2: `*_A_v0_w16.jsonl`, `*_B_v0_full_w16.jsonl` (`reports/ab_A400_multiturn.json`, `reports/ab_B_multiturn.json`) |
| **Table 13, Fig. 11** (Gate decisions & C recurrence) | `python3 harness/report_rq2.py --out reports/rq2.json` | All `A`/`B`/`C` loop traces in `runs/` & `harness/proposals/` |
| **Table 14** (Reviewer on `B`) | `python3 analysis/compare_ab.py --a <v0> --b <0b7cec9c67>` | `runs/*_B_v0_full_w16.jsonl` vs `runs/*_B_0b7cec9c67_w16.jsonl` (`reports/e6_base_B.json`, `reports/e6_rl_B.json`) |
| **Table 15, Fig. 6** (Final test on `D`) | `FINAL=1 python3 analysis/two_by_two.py ...` & `compare_ab.py` & `probe.py score` | `runs/*_D_v0_w16.jsonl`, `runs/*_D_0b7cec9c67_w16.jsonl` (`reports/e7_*.json`) |
| **Tables 16–17, Fig. 7** (Per-type attribution & D failure split) | `FINAL=1 python3 analysis/attribution.py --preset D` | All 4 `D` runs (`_v0_w16.jsonl`, `_0b7cec9c67_w16.jsonl`) |
| **Fig. 9** (Auditor dashboard replay) | `python3 auditor-demo/build.py` then open `AUDITOR_DEMO.html` | `runs/B_v2_medium.jsonl` + ledger `B` traces & `sft/eval_B_labels.jsonl` |
| **Fig. 12** (Offline self-check) | `python3 harness/check.py` | `harness/fixtures/leak_user.json`, `harness/built/*.json` |

## 10. Adding a New Model

See [group-project/REPLICATE_ON_OTHER_MODELS.md](group-project/REPLICATE_ON_OTHER_MODELS.md) for the exact fixed protocol (`probe.py` tools, `v2` prompt, `FINDING_SCHEMA`, `MAX_TURNS=8`, `EV-n` string traceability), adapter setup (`probe_chat.py` / `probe_gemini.py` / `probe_openai.py`), and single-turn fallback.

## 11. Known Limitations and Pitfalls

- **Synthetic benchmark:** Ledgers `A`–`D` come from the synthetic DIB garden-tool generator where `M1`–`M6` are reassigned to fixed users (`Max`, `Fred`, `David`), making cross-entry user checks and template lookups strong unless properly isolated.
- **Label leaks closed:** Linked-entry `user` fields are stripped from all runtime tools and banned by [group-project/harness/whitelist.py](group-project/harness/whitelist.py).
- **Strict `pandas < 3` requirement:** `pandas >= 3.0` changes tie ordering and `NaN` serialization in tool outputs (`57/481` replayed outputs diverge). Always use `pandas>=1.4,<3` (or `1.4.3` for ledger regeneration).
- **vLLM `generation_config.json` defaults:** Always serve Qwen3 checkpoints with `--generation-config vllm` and `--no-think` (or `/no_think` in single-turn) so Qwen3's default sampling/thinking config does not override the evaluation protocol.

## 12. Presentations, Team, License, and Citations

- **Presentations:**
  - **Demo:** [Audit Agent Demo v1.pptx](https://gtvault-my.sharepoint.com/:p:/g/personal/hshahzad31_gatech_edu/IQCBqBOVC4twRbNM0jpHfpeXAfz-nvlqP5DjLsmwFMPuOU8?wdExp=TEAMS-TREATMENT&web=1&clickparams=eyJBcHBOYW1lIjoiVGVhbXMtV2ViIiwiQXBwVmVyc2lvbiI6IjE0MTUvMjYxMDE1MTUyMTYifQ%3D%3D&isSPOFile=1&xsdata=MDV8MDJ8fDhhMDdhM2RiYTAzMzQ5NGQ0ZjZkMDhkZjUwZTExOWExfDQ4MjE5OGJiYWU3YjRiMjU4YjdhNmQ3ZjMyZmFhMDgzfDB8MHw2MzkzMTg1OTk4Mzc3NjU0ODV8VW5rbm93bnxWR1ZoYlhOVFpXTjFjbWwwZVZObGNuWnBZMlY4ZXlKRFFTSTZJbFJsWVcxelgwRlVVRk5sY25acFkyVmZVMUJQVEU5R0lpd2lWaUk2SWpBdU1DNHdNREF3SWl3aVVDSTZJbGRwYmpNeUlpd2lRVTRpT2lKUGRHaGxjaUlzSWxkVUlqb3hNWDA9fDF8TDJOb1lYUnpMekU1T2pCaVl6VXpaV00zTjJObE5EUTNOVGhpWTJNeE1EWXpPR0ZsTW1Sak5EUmxRSFJvY21WaFpDNTJNaTl0WlhOellXZGxjeTh4TnprMk1qWXpNVGd6TWpJMXxiNjQwMmZmMGE3YzU0MDM4NGY2ZDA4ZGY1MGUxMTlhMXwzYTE3ZDUxN2RlODY0MGNmYTFiOTkxZDI2NDg3MTY2Yw%3D%3D&sdata=YjVMckdzNFAyQ1I2b1BIaitJaVpXMTgxbTU1YlRHZDV3dkhFSGtqdXBYYz0%3D&ovuser=482198bb-ae7b-4b25-8b7a-6d7f32faa083%2Csbagathi3%40gatech.edu)
  - **Workshop:** [Workshop Presentation](https://gtvault-my.sharepoint.com/:p:/g/personal/hshahzad31_gatech_edu/IQDnthKim6O1R78WOP-b0Dc5AUsbtDpgwM7ZIZiOz4Gxm8Y?wdExp=TEAMS-TREATMENT&web=1&isSPOFile=1&ovuser=482198bb-ae7b-4b25-8b7a-6d7f32faa083%2Csbagathi3%40gatech.edu&clickparams=eyJBcHBOYW1lIjoiVGVhbXMtV2ViIiwiQXBwVmVyc2lvbiI6IjE0MTUvMjYxMDE1MTUyMTYifQ%3D%3D&isSPOFile=1&xsdata=MDV8MDJ8fDhhMDdhM2RiYTAzMzQ5NGQ0ZjZkMDhkZjUwZTExOWExfDQ4MjE5OGJiYWU3YjRiMjU4YjdhNmQ3ZjMyZmFhMDgzfDB8MHw2MzkzMTg1OTk4Mzc3NjU0ODV8VW5rbm93bnxWR1ZoYlhOVFpXTjFjbWwwZVZObGNuWnBZMlY4ZXlKRFFTSTZJbFJsWVcxelgwRlVVRk5sY25acFkyVmZVMUJQVEU5R0lpd2lWaUk2SWpBdU1DNHdNREF3SWl3aVVDSTZJbGRwYmpNeUlpd2lRVTRpT2lKUGRHaGxjaUlzSWxkVUlqb3hNWDA9fDF8TDJOb1lYUnpMekU1T2pCaVl6VXpaV00zTjJObE5EUTNOVGhpWTJNeE1EWXpPR0ZsTW1Sak5EUmxRSFJvY21WaFpDNTJNaTl0WlhOellXZGxjeTh4TnprMk1qWXpNVGd6TWpJMXxiNjQwMmZmMGE3YzU0MDM4NGY2ZDA4ZGY1MGUxMTlhMXwzYTE3ZDUxN2RlODY0MGNmYTFiOTkxZDI2NDg3MTY2Yw%3D%3D&sdata=ZmF6U3FZYW1pZldVeFBQU1VzUURzNllFMzRnV294RnZVL1VsZGtoSkxFST0%3D&ovuser=482198bb-ae7b-4b25-8b7a-6d7f32faa083%2Csbagathi3%40gatech.edu)
- **Team (CS 6220 Group 12):** Hunain, Yuxuan, Shiv Kiran, Freya Wang.
- **License:** Benchmark data from the DIB General Ledger dataset is licensed under **CC BY 4.0**. Project code is provided for CS 6220 academic use; upstream dependencies follow their respective open-source licenses (Table in §5).
- **Citations:**
  - Gronewald, J., Stephan, S., Rombach, A. M., & Fettke, P. (2026). *Generating synthetic journal entries for audit analytics: Method and dataset*. Data in Brief, 69:113257. <https://doi.org/10.5281/zenodo.22014653>
  - Chen, Z. et al. (2026). *Co-Harness: Co-evolving harnesses and model weights for LLM agents*. arXiv:2607.22688.
  - Kadir, M. A. et al. (2025). *AuditCopilot: Leveraging LLMs for fraud detection in double-entry bookkeeping*. arXiv:2512.02726.
  - Yu, Q. et al. (2025). *DAPO: An open-source LLM reinforcement learning system at scale*. arXiv:2503.14476.
  - Jordan, K. et al. (2024). *Muon: An optimizer for hidden layers in neural networks*. <https://kellerjordan.github.io/posts/muon/>

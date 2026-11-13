# LLM audit agent: benchmark probe, SFT export, RL notes

Built 2026-10-08 on top of `data/` (see `data/README.md` for ledgers A–D and the leak notes).

## 1. Is this a usable benchmark? Yes, provided the agent's tools close the user leak

| Check | Result |
|---|---|
| Ground truth | Generator-injected labels; 850 per ledger; deterministic, versioned |
| Independent splits | 4 seeds (A dev/evolution, B validation, C confirmation, D untouched test) |
| Contamination | B–D are freshly generated and all entry ids are re-keyed, so nothing is memorisable from Zenodo |
| Headroom | JET rules alone give 3.3% precision. A supervised GBM on single-entry features (`analysis/ml_ceiling.py`, train A → test B) reaches PR-AUC 0.88 and precision 0.69 at 90% recall. M2 (35% recall), M3 (13%) and M8 (0%) stay hard |
| Leak | With the linked-entry user mismatch added, the same GBM reaches PR-AUC 0.97 and precision 0.98 at 90% recall. **Tools must not show other entries' users** (`probe.py` enforces this) |
| Caveats | Synthetic; all ledgers come from one generator, so B–D test in-distribution generalisation only. Anomalies are mostly "unusual user in context"; M7/M8 are mostly outside JET candidates |

## 2. Zero-shot SOTA probe: gpt-6.1-sol (`probe.py`)

**Setup**
- A single Investigator agent on the Responses API, with strict JSON output and Flex tier ($1/M input, $5/M output).
- Five read-only tools, all as of the case entry's entered timestamp, each returning an evidence id:
  - `user_profile`
  - `account_profile`
  - `user_account_frequency`
  - `amount_percentile`
  - `related_entries` (returns linked entries without users)
- Traceability: every claim in the finding must quote a value that appears in the cited evidence.

**Scoring** (`score`)
- Recall is exact within the candidate pool.
- Precision is reweighted to natural candidate prevalence. The evaluated cases are a prefix of `case_order`, and each stratum is weighted back to the full candidate pool.

**Prompt development, on dev ledger A** (40 cases: 17 anomalies, 23 normals)

| Config | Recall | False-positive rate | Precision (natural) | Review per 1k candidates | $/case | p50 latency |
|---|---|---|---|---|---|---|
| v1 (task only), medium | 0.18 | 0.17 | 0.033 | 174 | 0.005 | 9 s |
| **v2 (+ generic audit procedure), medium** | **0.65** | 0.17 | **0.11** | 189 | 0.008 | 14 s |
| v2, high effort | 0.65 | 0.22 | 0.09 | 231 | 0.010 | 22 s |

v2 adds a generic audit procedure and nothing specific to any marking: compare the user's rate against peers, treat a few precedents as possibly exceptions themselves, check related entries for consistency. Under v1, the model cleared David's 36–46-day delays because "he has precedent". That precedent was the other injected M4 entries.

**Validation, ledger B** (frozen v2-medium, `runs/B_v2_medium.jsonl`)

2,002 cases (802 anomalies, 1,200 normals), $14.85 at Flex. Each case averaged 2.2 turns and 40 reasoning tokens; latency p50 16 s, p95 30 s.

| Metric | Value |
|---|---|
| Within-candidate recall | **0.485** |
| False-positive rate | 0.182 |
| Precision at natural prevalence | **0.084** (JET alone 0.033) |
| Review cases per 1,000 candidates | 193 |
| Untraceable claims | 0 of 22,907 |

| Marking | M1 | M2 | M3 | M4 | M5 | M6 | M7 | M8 |
|---|---|---|---|---|---|---|---|---|
| Recall | 0.57 | 0.15 | 0.22 | 1.00 | 1.00 | 0.16 | 0.81 | 1.00 (n=5) |

The benchmark is not saturated. Timing and unusual-account subtypes are solved. The "unusual user in context" subtypes M2, M3 and M6 are mostly missed; M6 alone accounts for 250 of the 802 anomalies.

Normal entries that are linked to an injected entry are flagged more often: 7 of 15 (0.47), against 0.18 overall. This is not the user leak.

- **Who they are:** 6 of the 7 are partners of M5 (non-working-hours) anomalies, and all 6 were flagged for timing.
- **Why:** the generator gives a payment the same time of day as its invoice. A normal payment linked to an injected late-evening entry therefore carries the same off-hours timestamp, which makes it a hard negative.

**Reasoning effort, first 300 B cases** (`runs/B300_v2_xhigh.jsonl` vs the same cases from the medium run)

| Effort | Reasoning tokens/case | Recall | Precision (natural) | False-positive rate | $/case | p50 latency |
|---|---|---|---|---|---|---|
| medium | 38 | 0.471 | 0.096 | 0.153 | 0.008 | 13 s |
| xhigh | 1,067 | 0.490 | 0.096 | 0.158 | 0.014 | 30 s |

28× more reasoning gives no gain; the only change is 2 more M7 entries. The missed subtypes (M3 0.15, M6 0.09) need better evidence or procedure, not more thinking. That is the target for harness evolution.

Total API spend: about $19.90 of the $50 budget (pilot $0.03, A dev $0.92, B $14.85, xhigh $4.10).

Reproduce:

```bash
python3.9 agent/probe.py run --ledger B --n 2100 --prompt v2 --effort medium --tier flex --budget 25 --workers 16 --out runs/B_v2_medium.jsonl
python3.9 agent/probe.py score --ledger B --out runs/B_v2_medium.jsonl
```

The key is read from `../project/.env` (`OPENAI_KEY`). Spend is estimated from response `usage` at conservative rates, and new cases stop at `--budget`.

### Same harness on gemini-3.8-flash (`probe_gemini.py`, 2026-10-09)

**Setup.** `probe_gemini.py` reuses `probe.py`'s ledger, tools, v1/v2 prompts, finding schema and 8-turn cap. It runs on `generateContent` (Flex tier, `thinkingLevel` medium, which is 3.8 Flash's default) and writes the same record format, so `probe.py score` and `analysis/compare_probes.py` work unchanged. Two harness differences:
- Gemini calls tools mostly one per turn: 4.3 turns per case vs GPT's 2.2.
- Tool results are sent as JSON objects, and the API re-sorts their keys. Gemini then quotes reordered dicts, so the strict substring check reports 3.5% untraceable claims. With a check that every number and word in the claim appears in the cited evidence, only 1 of 6,877 claims is untraceable.

**Prompt development on dev ledger A** (the same 40 cases as GPT)

| Config | Recall | False-positive rate | Precision (natural) | Review per 1k candidates | $/case | p50 latency | Thinking tokens/case |
|---|---|---|---|---|---|---|---|
| v1, medium | 0.12 | 0.04 | 0.084 | 46 | 0.006 | 37 s | 1,221 |
| v2, medium | 0.12 | 0.17 | 0.022 | 172 | 0.008 | 69 s | 1,688 |
| v2, high | 0.24 | 0.13 | 0.058 | 134 | 0.014 | 100 s | 4,990 |

On A, the audit procedure that lifted GPT's recall from 0.18 to 0.65 does nothing for Gemini's recall, and it raises the false-positive rate. B uses the frozen GPT config (v2-medium), so the model is the only variable.

**Validation on ledger B** (`runs/gemini/B_v2_medium.jsonl`)

**Completed 2026-10-11:** the remaining 370 cases were resumed after the daily cap reset, with no errors, for about $2.41. Over all 2,002 cases Gemini scores within-candidate recall 0.153, FPR 0.052 and natural-prevalence precision 0.091, at 56 reviews per 1k candidates. Total cost was $12.67 ($0.006/case). Recall by marking: M1 0.57, M2 0.10, M3 0.11, M4 0.05, M5 0.10, M6 0.05, M7 0.07, M8 1.00. The paired 1,632-case table below predates the resume.

Originally the run stopped at **1,632 of the 2,002 cases** (634 anomalies, 998 normals) when the key hit Gemini's paid-tier cap: `generate_requests_per_model_per_day` = 10,000. The missing cases are the tail of the shuffled `case_order` plus 41 Flex read timeouts. The comparison below is paired: GPT on the same 1,632 cases.

| Same 1,632 B cases | gpt-6.1-sol | gemini-3.8-flash |
|---|---|---|
| Within-candidate recall | **0.487** [.45, .53] | 0.148 [.12, .18] |
| False-positive rate | 0.184 | **0.052** |
| Precision at natural prevalence | 0.083 [.072, .095] | 0.089 [.067, .120] |
| Review cases per 1,000 candidates | 194 | **55** |
| GPT's top-146 flags by confidence (Gemini's flag count) | recall 0.21, precision **0.31** | — |

| Marking | M1 | M2 | M3 | M4 | M5 | M6 | M7 | M8 |
|---|---|---|---|---|---|---|---|---|
| n | 84 | 38 | 101 | 103 | 76 | 207 | 20 | 5 |
| gpt-6.1-sol | 0.60 | 0.13 | 0.21 | 1.00 | 1.00 | 0.16 | 0.80 | 1.00 |
| gemini-3.8-flash | 0.60 | 0.11 | 0.09 | 0.06 | 0.12 | 0.05 | 0.05 | 1.00 |

- **Gemini's flags are a subset of GPT's.** 145 of its 146 flags were also flagged by GPT (93 of 94 anomalies, and all 52 normals). A union ensemble therefore just equals GPT.
- **Gemini isn't a better-calibrated GPT.** At the same review volume, GPT's most confident flags have 3.5× Gemini's precision. Gemini's own confidence can't rank its flags: 128 of the 146 say 0.95.
- **It keeps the explicit-linkage hits and drops the rate-based ones.** It matches GPT on M1 and M8, where mismatched linked entries make the case. It almost never flags timing (M4/M5) or the near-unused bank account (M7).
- **Failure mode: counts read as precedent.** For example, "David has 130 entries with delays exceeding 29 days" (130 of 16,942 = 0.77%), and "account 1200 is used by all 6 users" (37 lines in the whole ledger, vs thousands on 1100). The v2 prompt says to compare rates; GPT does and Gemini doesn't.
- **Cost.** About $0.0063/case at Flex (Gemini 3.8 Flash's 2026 promotional rates, half of $0.75 input / $3.75 output per 1M tokens). That is 1,200 thinking tokens per case, and Flex latency is p50 85 s and p95 346 s (GPT: 16 s / 30 s). Implicit caching never hit.
- **Spend.** About $11.50 estimated: pilot $0.03, A $1.12, B $10.26, plus partial cases lost to restarts. The prepaid balance in AI Studio is authoritative.
- **Operational notes.** Flex sheds load with 503s and sometimes hangs requests until the 900 s timeout. The daily cap resets at 00:00 UTC.

Resume or extend (the same command picks up the missing cases):

```bash
python3.9 agent/probe_gemini.py --ledger B --n 2100 --prompt v2 --effort medium --budget 4 --workers 32 --out runs/gemini/B_v2_medium.jsonl
python3.9 analysis/compare_probes.py --ledger B gpt=runs/B_v2_medium.jsonl gemini=runs/gemini/B_v2_medium.jsonl
```

The key is `GEMINI_API_KEY` in `~/do_my_homework/.env`.

## 3. SFT export for megatrain-next (`export_sft.py`)

megatrain-next's dataset layer drops tool-role messages and trains only on the last assistant turn. The tool loop is therefore flattened:

- **prompt:** a precomputed dossier with the same leak-closed tool outputs the API agent could call
- **target:** `{"verdict", "risk_type"}`, mapped from the held-out marking

| File | Samples | Anomaly share | Tokens (Qwen3 template) p50 / max |
|---|---|---|---|
| `sft/train_A_full.jsonl` | 24,329 (all A candidates) | 3.3% | 870 / 1,017 |
| `sft/train_A_balanced.jsonl` | 3,192 (all anomalies + 3× normals) | 25% | 869 / 1,017 |
| `sft/eval_B.jsonl` | 2,002 (B `sample_main`, same cases as the probe) | 40% | 868 / 1,009 |

**Using it**
- **Fits production settings:** every sample fits `max_seq_len: 1024` (checked with the Qwen3 chat template rendered, including the empty `<think>` block).
- **Registration:** `sft/dataset_info.json` registers the files as `audit_jet_*` (alpaca columns `instruction` / `output` / `system`). Copy the folder next to megatrain's `data/` and set `dataset.name`.
- **Evaluation:** the trainer has no eval loop. Generate on `eval_B` (e.g. with vLLM) and run `python3.9 agent/score_predictions.py preds.jsonl` (lines are `{"entry_id", "output"}`). It reports the same weighted metrics as the probe.
- **Throughput test:** train_A_full is about 25M padded tokens, about 169 steps per epoch at batch 144. At the ladder's 4.8–5.7 s/step on 30B-A3B, that's roughly 15 minutes per epoch.

## 4. Can it be RL'd? Yes, cleanly

- **Verifiable reward:** label correctness, and no LLM judge.
  - Use a cost-sensitive reward for the 3% prevalence, e.g. +1 TP, −w FP, −c FN.
  - Optionally add a small bonus for traceable claims, a penalty for untraceable ones, and a format reward.
- **Cheap, deterministic environment:** the five tools are pandas slices (about 5 ms per call) with no network, so multi-turn rollouts cost only policy inference.
  - Single-turn RL on the SFT dossiers works with stock GRPO (VERL's GSM8K-style reward function swapped for the label check).
  - Multi-turn tool RL needs VERL's multi-turn / tool rollout path, which megatrain's vendored VERL does not wire into NexTron.
- **Splits:** train on A (24k candidates), select on B, report on D. Seeds give unlimited fresh ledgers if more data is needed.
- **Risks:**
  1. Shortcut learning: generator regularities ("Max/Fred/David in an unusual context") transfer to every seed, so B–D overstate real-world generalisation. Consider a held-out generator variant, e.g. different anomaly users, for a genuine OOD test.
  2. Any tool that re-exposes linked users turns RL into leak exploitation. Track `linked_user_mismatch` in `heldout/*/labels.parquet` during training.
  3. Reward hacking toward always flagging, if FP cost is too low.

## 5. Optimizer comparison (bwd/fwd Muon vs Adam) on this task

**Why this task works for "is Muon faster in the long run?"**
- The metric is downstream, verifiable, and independent of the training loss: PR-AUC or recall at a fixed false-positive rate on independent ledger B.
- So you can plot quality against wall-clock and read off time-to-target. With the ladder step times on 30B-A3B (bwd-adam 4.81 s, bwd-muon 5.68 s), Muon wins on wall-clock only if it reaches the target in at least 15% fewer steps (a step costs 1.18× as much).

**Design**
- **Arms:** B8 bwd-adam vs N7 bwd-muon (plus A8/M4 fwd variants) on `audit_jet_train_A_full` for 3 epochs (about 500 steps).
- **Tuning:** a small LR grid per optimizer (Adam 1e-5 / 2e-5 / 5e-5; Muon `muon_lr` 2e-4 / 4e-4 / 1e-3), then 2–3 seeds at the best LR, so the result isn't a tuning artifact.
- **Eval every ~25 steps:** P(`audit_exception`) from the verdict-token logits on `eval_B` (2,002 samples, about 14 forward batches), giving PR-AUC. This is smooth even before the model starts predicting exceptions.

**Caveats**
- Only about 15 of roughly 870 tokens per sample are supervised. The per-step training loss is noisy, so compare on the eval metric.
- The trainer needs an in-process eval hook, or checkpoint saving every N steps (`CPUMasterModel.save_checkpoint` exists but `train.py` never calls it).
- This is a fine-tuning-convergence result on a classification-style task. It complements, but doesn't replace, the MetaMath loss curves.

### Round 1 (Yotta job 5106, `res-low`, 12 h; replaces job 5091)

Job 5091 trained the first arm for 169 steps at 4.9 s/step, with loss 0.0057 at step 169. It then died on its first save, because top-level `/data` is not writable on compute nodes.

Its in-job base eval had already died separately. The `megatrain_triton` experts kernel launches on the current device, which is wrong under HF `device_map="auto"`, so `eval_verdict.py` now uses plain transformers: SDPA and eager experts. It passed a CPU smoke test with a tiny random Qwen3-MoE.

Job 5106 differs from 5091 in four ways:
- Checkpoints go to `/data/_staging`.
- The base eval runs first, as a canary for the eval path.
- Evals retry once at batch 8.
- At your choice, it moved to `res-low` instead of waiting behind the paper jobs on `res-high`.

| Item | Setting |
|---|---|
| Code | `megatrain-audit-sft` worktree, local branch `feature/audit-sft` (2dbf7f6), deployed to `/mnt/shared/yuxuan/audit-sft-20261008/code-2dbf7f6`. It is c1a4f2e (rounding and warm-up fixes) + d8f7715 (`muon_lr`) + `--save-dir` / `--save-steps` / `--save-total-limit`. The change was reviewed statically only, with no GPU test job, at your request. |
| Model, data | Qwen3-30B-A3B real weights. `audit_jet_train_A_full` (shuffled), batch 144, 507 steps = 3 epochs, `max_seq_len` 1024 |
| Adam arms | Overlapped bwd-adam (paper 30-B8: FP32 split masters, interval 1, unclipped). LR 2e-5, 1e-5, 5e-5 |
| Muon arms | Legacy bwd-muon CPU update with `muon_cpu_pipeline: off` (paper 30-N3, interval 4, unclipped). `muon_lr` 4e-4, 2e-4, 1e-3; embed/head Adam 2e-5 |
| Avoided | The bwd-muon CPU-momentum pipeline (cold-cache deadlock, fix unvalidated), fwd-adam, and the legacy fwd-muon GPU update |
| Checkpoints | Node-local `/data/_staging` only, never `/mnt/shared` (85 GB free, one checkpoint ≈ 57 GB). Saved at steps 169 / 338 / 507; keeps `min(3, (free − 100 GB) / 60 GB)`. Each is evaluated, then deleted; a trap removes the job's directory on exit |
| Eval | `eval_verdict.py`: P(`audit_exception`) from the first verdict token, one forward pass per `eval_B` case. Reports ROC-AUC, natural-prevalence AP, and recall / FPR / precision at 0.5. The base model is evaluated once first |
| Outputs | `/mnt/shared/yuxuan/audit-sft-20261008/results/j5106/`: `<arm>.log` (per-step loss and STEPWALL), `<arm>-step-N.eval.json`, `base.eval.json`, `disk.txt` |

**Round 1 results.** Job 5106 completed all six arms on yotta-70 (2026-10-10 17:27 to 2026-10-11 02:32 CST, after two res-low preemptions). Step time is the median of steps 2–507. The eval is on `eval_B` (2,002 cases). AP is at natural prevalence, and the base model scores ROC 0.719 / AP 0.087.

| Arm | s/step | ROC-AUC at step 169 / 338 / 507 | AP at step 169 / 338 / 507 |
|---|---|---|---|
| adam lr 1e-5 | 5.05 | 0.965 / 0.974 / 0.984 | 0.724 / 0.810 / 0.843 |
| adam lr 2e-5 | 5.08 | 0.974 / 0.976 / 0.992 | 0.774 / 0.814 / 0.866 |
| adam lr 5e-5 | 5.02 | 0.952 / 0.982 / 0.989 | 0.603 / 0.821 / 0.846 |
| muon `muon_lr` 2e-4 | 7.50 | 0.984 / 0.994 / 0.995 | 0.806 / 0.848 / **0.878** |
| muon `muon_lr` 4e-4 | 7.48 | 0.983 / 0.995 / 0.994 | **0.846** / **0.876** / 0.870 |
| muon `muon_lr` 1e-3 | 7.49 | 0.974 / 0.986 / 0.994 | 0.805 / 0.824 / 0.849 |

- Per step, Muon is ahead at every checkpoint. Its step-169 AP (0.846) beats Adam's best at step 338 (0.814).
- In round 1, legacy Muon cost 1.48× Adam per step. So on wall-clock, Muon at step 169 (21 min) is about equal to Adam at step 338 (28.6 min), and Muon is ahead on AP.

**On the benchmark's own metrics (ledger B, the same 2,002 cases as the probes).** These are recomputed from the per-case scores in the eval files. The flag is P(anomaly) ≥ 0.5, and natural prevalence is 3.3%.

| Model | Recall | False-positive rate | Precision (natural) | Reviews per 1k | Precision at recall 0.485 | Recall at 193 reviews per 1k | Precision at recall 0.90 |
|---|---|---|---|---|---|---|---|
| JET rules alone | 1.00 | 1.00 | 0.033 | 1000 | — | — | — |
| gpt-6.1-sol v2-medium (zero-shot, tools) | 0.485 | 0.182 | 0.084 | 193 | 0.084 | 0.485 | — |
| gemini-3.8-flash (1,632-case subset) | 0.148 | 0.052 | 0.089 | 55 | — | — | — |
| Qwen3-30B-A3B base (dossier, zero-shot) | 0.769 | 0.456 | 0.055 | 466 | 0.081 | 0.471 | 0.044 |
| GBM on entry features (supervised ceiling, §1) | — | — | — | — | — | — | 0.69 |
| **A-label lookup by (user, accounts, JET rules)**, no model (`analysis/template_lookup.py`) | 0.514 | 0.002 | 0.914 | — | — | — | — |
| SFT, round 1, best AP (muon 2e-4, step 507) | 0.653 | 0.004 | 0.843 | 26 | 0.952 | 1.000 | 0.650 |
| SFT, round 1, adam 2e-5, step 507 | 0.673 | 0.003 | 0.874 | 26 | 0.909 | 0.993 | 0.588 |
| SFT, round 2, muon 4e-4, step 507 | 0.621 | 0.005 | 0.810 | 25 | 0.952 | 0.995 | 0.699 |

Recall by marking at 0.5. Across arms and checkpoints, SFT is 1.00 on M1, M4 and M5, about 0 on M3 (0.00–0.05), 0.00–0.38 on M2, and 0.17–0.94 on M6. M7 jumps between 0.04 and 1.00 depending on the arm. M8 has n = 5. GPT is 0.57 / 0.15 / 0.22 / 1.00 / 1.00 / 0.16 / 0.81 / 1.00 on M1–M8.

- **This is close to test-on-train.** The generator reuses (user, accounts, JET rules) templates across seeds, and 99% of B cases have a template that also occurs in A. Exact prompts and timestamps never repeat.
  - Scoring B by the A anomaly rate of the case's template, with no model, gives ROC 0.985 / AP 0.811.
  - The fine-tuned model adds only +0.04–0.07 AP, plus M6 recall at some checkpoints.
  - So the ~10× precision over the zero-shot API agents mostly comes from seeing the A labels. It does not show auditing skill. Ledger D comes from the same generator and will not fix this.
  - A real generalization test needs templates the model never trained on: held-out users or markings, or a generator variant.
  - The Muon vs Adam comparison is unaffected: both arms see the same data.
- Against the supervised GBM ceiling it is only on par: AP 0.85–0.88 vs GBM PR-AUC 0.88, and precision at 90% recall 0.55–0.70 vs 0.69.
- Like the GBM, it leaves M3 and most of M2 unsolved. GPT still catches more of M3 (0.22).
- Caveats:
  - B chose the learning rate and checkpoint, so these numbers are optimistic. Ledger D is the clean test.
  - A model fine-tuned on the same generator can learn that generator's regularities. That is a shortcut which does not transfer to real ledgers (§4 risk 1).

### Round 2 (Yotta job 5318, yotta-66, `res-low`, megatrain-next main)

This round reruns the same task on megatrain-next main, which has every throughput change merged (PRs #9–#11).

| Item | Change from round 1 |
|---|---|
| Code | main 316b4dd + c115d8a (local branch `fix/save-joins-muon-lane`, worktree `megatrain-audit-sft`), deployed to `code-c115d8a` |
| c115d8a | `_flush_next_forward` also joins the bwd-muon lane. Muon's step returns before its last CPU updates land, and `save_checkpoint` only flushed next-forward modes, so the step-169 / 338 checkpoints could read half-updated masters. The final save was already safe, because `optimizer.flush()` joins the lane. |
| Muon arms | Paper 30-svc-N7: C++ Muon service (`muon_cpu_pipeline: service`), checkpoint interval 1, `layer_buffers` 5, `alias_layers`. Same `muon_lr` grid |
| Adam arms | Unchanged (30-B8 was already the final bwd-adam) |
| Job | `configs-main/` from `gen_configs.py`. `job_audit.sh` takes a third argument (the configs dir), reuses 5106's base eval via `BASE_EVAL`, and writes `<arm>.done` so a requeued job skips finished arms. Pinned to yotta-66 (1 TB). Uses `res-low`, so the single `res-high` slot stays free for the pending p122 job |
| Arm order | muon 4e-4, adam 2e-5, muon 2e-4, adam 1e-5, muon 1e-3, adam 5e-5 |

Kept for inference: muon 4e-4 step 507, hard-linked before the job deleted it. It is at yotta-66 `/data/_staging/yuxuan-keep/audit5318-muon-mlr4e-4-step507` (BF16 HF + tokenizer, 57 GB, node-local only). Prompt = `system` + `instruction`, rendered with `add_generation_prompt=True, enable_thinking=False`; this was checked to be an exact prefix of the training render. Output: `{"verdict", "risk_type"}`. vLLM is not installed in the nextron env.

First steps of muon 4e-4: the step-1 loss equals round 1's (3.6471), and later steps track round 1 within rounding. Steps 10–16 run at 5.57–5.65 s/step, versus 7.48 in round 1.

| Round 2 arm | s/step | ROC-AUC at step 169 / 338 / 507 | AP at step 169 / 338 / 507 | Round 1 AP, same arm |
|---|---|---|---|---|
| muon `muon_lr` 4e-4 | 5.61 | 0.980 / 0.992 / 0.992 | 0.822 / 0.832 / 0.870 | 0.846 / 0.876 / 0.870 |
| adam lr 2e-5 | 5.05 | 0.964 / 0.981 / 0.991 | 0.677 / 0.793 / 0.848 | 0.774 / 0.814 / 0.866 |

Adam's config is identical in both rounds; only the code (main vs 2dbf7f6) and the node differ. Yet its AP moved by 0.02–0.10 at every checkpoint. So differences of this size between single runs, including Muon's lower step-169/338 AP, are within run-to-run variation.

### Leave-one-user-out SFT (jobs 5320 yotta-70, 5321 yotta-71, 2026-10-11 CST)

**Why.** The B results above are close to test-on-train: the generator repeats (user, accounts, JET rules) templates across seeds. M1–M6 are each tied to one user: M1/M5 Max, M2/M3/M6 Fred, M4 David.

**Split** (`agent/split_louo.py` writes `sft_louo/<U>/`, deployed as `data-louo-<U>/`). For each U in Fred / Max / David:
- Train on A with every case of U removed. U's name appears in no training prompt (checked).
- Test on U's cases in the B sample.
- So the test user, its profile and its anomaly types are all unseen in training.

| Fold | Train cases | Steps (3 epochs) | Test cases (anomalies) | Unseen markings |
|---|---|---|---|---|
| Fred | 21,890 | 459 | 545 (433) | M2, M3, M6 |
| Max | 21,399 | 447 | 338 (224) | M1, M5 |
| David | 20,397 | 426 | 315 (123) | M4 |

**Protocol, fixed before any result:**
- Hyperparameters are chosen a priori, not on B: Adam lr 2e-5 (production default) and Muon `muon_lr` 4e-4 (clip study). Code, configs and job are as in round 2 (`configs-louo/`).
- The reported number is the final checkpoint. Steps 1/3 and 2/3 are curves only.
- Every baseline is scored on the same cases with `analysis/louo_eval.py`.

**Baselines on the same held-out cases (pooled over folds: 1,198 cases, 780 anomalies):**

| System | ROC-AUC | AP (natural) | Recall | FPR | Precision |
|---|---|---|---|---|---|
| Lookup of A labels by (accounts, JET rules), user excluded | 0.271 | 0.107 | 0.051 | 0.005 | 0.507 |
| Qwen3-30B-A3B base, zero-shot | 0.726 | 0.217 | 0.777 | 0.438 | 0.145 |
| gpt-6.1-sol v2-medium | 0.754 | 0.284 | 0.474 | 0.179 | 0.202 |
| gemini-3.8-flash (all 1,198 cases, after the resume) | 0.711 | 0.178 | 0.153 | 0.055 | 0.210 |
| In-distribution SFT, round 1 (saw the user; reference) | 0.983–0.984 | 0.864–0.866 | 0.62–0.67 | 0.010 | 0.86–0.87 |

The lookup falls below chance once the user is removed: the same (accounts, rules) templates are normal for the other users. So this split closes the template shortcut.

**First goal: beat gemini-3.8-flash** (user, 2026-10-11). Criterion fixed before any held-out SFT result:
- Cases: the held-out cases Gemini has a finding for, pooled over folds.
- Primary metric: recall at Gemini's own review rate.
- Secondary metric: natural-prevalence AP.
- A win means the paired-bootstrap 95% CI of (system − Gemini) is above 0 (`analysis/louo_eval.py`, 2,000 resamples).
- Gemini finished 1,632 of the 2,002 B cases on 2026-10-09; the remaining cases were resumed 2026-10-11 after the daily cap reset.

Baselines before the resume (969 paired cases, Gemini at 69 reviews per 1k):

| Δ vs Gemini | Recall at Gemini's budget | AP |
|---|---|---|
| Qwen3-30B-A3B base, zero-shot | +0.036 [−0.029, +0.103] | +0.045 [−0.001, +0.097] |
| gpt-6.1-sol | +0.161 [+0.106, +0.207] | +0.111 [+0.054, +0.199] |

The zero-shot base model is level with Gemini, not yet a win.

After Gemini's resume (all 1,198 held-out cases paired, Gemini at 64 reviews per 1k):

| Δ vs Gemini | Recall at Gemini's budget | AP |
|---|---|---|
| Qwen3-30B-A3B base, zero-shot | +0.026 [−0.028, +0.094] | +0.043 [−0.009, +0.100] |
| gpt-6.1-sol | +0.148 [+0.099, +0.192] | +0.113 [+0.060, +0.194] |

**Results (final checkpoint).**

Fred fold: the first attempt (jobs 5320 / 5321) died at step 153. 21,890 = 152 × 144 + 2, and a last batch smaller than the 8 GPUs leaves a worker empty, which kills `train.py` (megatrain-next bug, unfixed). `split_louo.py` now trims such a remainder: Fred trains on 21,888 cases for 456 steps, rerun as job 5323 on yotta-68.

| Max held out (338 cases, 224 anomalies) | ROC-AUC | AP | Recall@0.5 | Mean P(anomaly) on its anomalies |
|---|---|---|---|---|
| LOUO SFT adam 2e-5, step 447 | 0.442 | 0.121 | 0.004 | 0.007 |
| LOUO SFT muon 4e-4, step 447 | 0.617 | 0.486 | 0.000 | 0.006 |
| Qwen3-30B-A3B base, zero-shot | 0.842 | 0.558 | 0.839 | — |
| gemini-3.8-flash | 0.902 | 0.402 | 0.357 | — |
| gpt-6.1-sol | 0.941 | 0.523 | 0.768 | — |

Fine-tuning on the other users makes the model call every case of an unseen user a false alarm (P ≈ 0.002–0.007 at all three checkpoints). It also loses the base model's zero-shot ranking (ROC 0.84 → 0.44–0.62).

Labels in this data are a function of user identity, plus a 3% prior. So SFT learns "which known user is suspicious", not how to read the evidence.

All three folds (pooled 1,198 held-out cases, final checkpoints, pre-registered criterion):

| System | ROC-AUC | AP | Δ recall at Gemini's budget | Δ AP vs Gemini |
|---|---|---|---|---|
| LOUO SFT adam | 0.433 | 0.078 | −0.098 [−0.131, −0.067] | −0.101 [−0.142, −0.070] |
| LOUO SFT muon | 0.427 | 0.098 | −0.027 [−0.106, +0.049] | −0.081 [−0.123, −0.048] |
| Qwen3-30B-A3B base, zero-shot | 0.726 | 0.217 | +0.026 [−0.028, +0.094] | +0.043 [−0.009, +0.100] |
| gemini-3.8-flash | 0.711 | 0.178 | — | — |
| gpt-6.1-sol | 0.754 | 0.284 | +0.148 [+0.099, +0.192] | +0.113 [+0.060, +0.194] |

Per fold, SFT ROC is 0.36–0.40 for Fred, 0.44–0.62 for Max and 0.026 for David. On David it ranks the M4 long-delay anomalies below his normals: in training, long delays mostly mark normal entries. **SFT on labels loses to Gemini on unseen users.**

**Not an SFT problem: nothing supervised transfers** (`analysis/louo_gbm.py`). Leave-one-user-out GBM on all candidates: identity is replaced by the user's account shares and weekend / off-hours / long-delay rates.

| Held-out user | ROC | AP (prevalence) | Recall@0.5 on its markings |
|---|---|---|---|
| Fred | 0.450 | 0.201 (0.177) | M2 0, M3 0, M6 0 |
| Max | 0.694 | 0.168 (0.081) | M1 0, M5 0 |
| David | 0.452 | 0.134 (0.032) | M4 0 |

Each marking belongs to one user. Holding a user out therefore holds out all of their anomaly types, and the other types' labels say nothing about them. Only M7, the account-1200 type shared by all users, transfers. What does transfer is a general audit prior: zero-shot GPT gets M4 and M5 at 1.00.

**Clean zero-shot comparison on all of B.** Models that never see labels can use all 2,002 B cases; B's labels never reached their prompts, which were developed on A.

| Full B (2,002 cases) | ROC | AP | Recall at Gemini's budget (56 per 1k) | Δ recall vs Gemini | Δ AP vs Gemini |
|---|---|---|---|---|---|
| Qwen3-30B-A3B base, verdict-token score | 0.719 | 0.087 | 0.200 | +0.037 [−0.016, +0.090] | +0.008 [−0.015, +0.034] |
| gemini-3.8-flash v2-medium | 0.728 | 0.082 | 0.153 | — | — |
| gpt-6.1-sol v2-medium | 0.766 | 0.167 | 0.298 | +0.144 [+0.106, +0.182] | +0.088 [+0.050, +0.150] |

Zero-shot Qwen is level with Gemini, not yet a win. The routes that can transfer are an audit prior (prompt or reasoning) or imitation of a stronger auditor, not labels.

### Beating Gemini without labels (2026-10-11; protocol fixed before results, user approved ~$16 OpenAI)

**Route 1: audit procedure in the prompt** (zero-shot, single forward, verdict-token score).
- Variants are in `sft_cluster/prompts/`:
  - `v0`: the dossier prompt.
  - `v2p`: v0 plus `probe.py`'s v2 investigation procedure, pointed at dossier fields.
  - `v2s`: v2p plus the probes' senior-auditor framing.
- The variant is chosen by AP on the ledger A development set (`agent/build_dev_A.py`: A's sample_main, 1,998 cases, weights back to A's candidate pool). The chosen variant runs once on all of B.
- Code: `eval_verdict.py --eval/--system-file` and `job_zeroshot.sh`.

**Route 2: distil gpt-6.1-sol.**
- Teacher cases: 2,000 ledger A JET candidates drawn uniformly by seed 20261011, without looking at labels (`runs/teacher_A_cases.txt`). They hold 60 true anomalies, which are never used.
- Teacher: `probe.py` v2-medium Flex. `--cases` was added for an explicit case list. Output in `runs/teacher_A_v2_medium.jsonl`.
- Student: Qwen3-30B-A3B trained on the dossiers with GPT's `{verdict, risk_type}` as the target (`agent/build_distill.py`). The system prompt is route 1's chosen variant.
- Training: bwd-adam lr 2e-5 (30-B8), 3 epochs. The final checkpoint is scored once on all of B.
- The student never sees a generator label, and the teacher never saw B. So all 2,002 B cases are a clean test, as they are for the zero-shot models.

**Win criterion,** as before: paired bootstrap against gemini-3.8-flash on all of B. Primary metric is recall at Gemini's review rate (56 per 1k); secondary is AP. A win needs the 95% CI above 0.

**Route 1 results.** Ledger A development set (job 5332, zero-shot base model):

| Prompt | ROC-AUC | AP | FPR@0.5 |
|---|---|---|---|
| v0 | 0.702 | 0.069 | 0.473 |
| v2p | 0.737 | 0.109 | 0.233 |
| **v2s (chosen)** | 0.756 | 0.111 | 0.166 |

v2s, run once on all of B (job 5333, `analysis/vs_gemini.py`):

| All B (2,002) | ROC-AUC | AP | Recall at Gemini's rate (56/1k) | Δ recall vs Gemini | Δ AP vs Gemini |
|---|---|---|---|---|---|
| Qwen3-30B-A3B base, v0 | 0.719 | 0.087 | 0.200 | +0.037 [−0.016, +0.090] | +0.008 [−0.015, +0.034] |
| **Qwen3-30B-A3B base, v2s** | 0.762 | 0.108 | 0.186 | +0.033 [−0.016, +0.092] | **+0.028 [+0.003, +0.058]** |
| gemini-3.8-flash | 0.728 | 0.082 | 0.153 | — | — |
| gpt-6.1-sol | 0.766 | 0.167 | 0.298 | +0.142 [+0.103, +0.180] | +0.088 [+0.050, +0.148] |

Zero-shot Qwen with the procedure beats Gemini on AP, the secondary metric. Its ROC is about GPT's. It is still level on the primary metric, so it is not yet a win.

## 6. Sequence length 2048 in megatrain-next

There is no code blocker: `max_seq_len` only reaches the dataset, and the runtime reads `B, T` from the batch.

| Cost of going to 2048 | Detail |
|---|---|
| Per-GPU memory | Activation checkpoints and the cross-entropy pass grow with B×T. The loss is chunked by 128 tokens, but `loss.backward()` runs after the loop (`infinity/model/mp_worker.py:784-817`), so every chunk's logits stay alive: about 9 GB → 18 GB at 27B with 18×2048. 9×2048 per GPU (batch 72) keeps today's tokens per microbatch. |
| Padding | No packing (`infinity/data/datasets.py:368-375`, `padding="max_length"`). The GEMMs, experts and LM head run over padding, and logged tokens/s count padded tokens. |
| Truncation | Right-side: an over-long sample loses its answer and EOS, and a prompt that fills the window masks every label. |

The lm_head/CE runs over all B×T positions, although SFT supervises only the answer tokens. Gathering the label positions before `lm_head` would remove most CE FLOPs and the logits memory that is the main thing growing with 2048.

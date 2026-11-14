# CS 6220 Group 12 — risk-aware harness for journal-entry triage

Failure-driven harness evolution for an LLM that triages journal-entry tests (JETs). The model weights stay fixed. A critic proposes small typed patches to the prompt, tools, or procedure, and two gates score the same patch: one on performance, one that also refuses patches that hurt recall, a subtype, traceability, or cases the baseline already got right.

Ledger D is the untouched final test. Label fine-tuning was tried and is a negative result: a later model trains on the harness’s own verdicts, and tools never reveal another entry’s user.

## Layout

| Path | What it is |
|---|---|
| `group-project/data/` | Ledgers A–D, JET rules, and the scoring weights. Start with `data/README.md`. |
| `group-project/agent/` | Static Investigator (`probe.py`, `probe_gemini.py`) and the OpenAI-compatible runner (`probe_openai.py`). Experiment log is `agent/README.md`. |
| `group-project/harness/` | Patch whitelist, bundles, tools, and the two gates. |
| `group-project/runs/` | Frozen GPT and Gemini traces. |
| `group-project/report/` | Baseline notes for gpt-6.1-sol and gemini-3.8-flash. |
| `group-project/analysis/` | Comparisons, the supervised ceiling, template lookup, and leave-one-user-out. |
| `group-project/sft_cluster/` | Cluster configs for the fine-tune that failed to generalize. |
| `CS_6220_Group12_Proposal.pdf` | Proposal. |
| `Self_Evolving_Audit_Agents.pptx` | Talk, with `Self_Evolving_Audit_Agents_speaker_notes.txt`. |
| `JET_Audit_Benchmark_Pilot_v2 2.pdf` | 40-case pilot. |

## Ledgers

Four i.i.d. synthetic garden-tool ledgers (Gronewald et al., *Data in Brief* 69:113257, Zenodo [10.5281/zenodo.22014653](https://doi.org/10.5281/zenodo.22014653)).

| Ledger | Seed | Role |
|---|---|---|
| A | 42 | Failure discovery. The critic may see these labels. |
| B | 1001 | Validation for both gates. GPT and Gemini numbers below are on B. |
| C | 2002 | Confirms a gate disagreement. It never changes a decision. |
| D | 3003 | One frozen final test. Do not use it while tuning. |

Agents read only `data/runtime/<L>/ledger.parquet`. Labels live in `data/heldout/` and are for the scorer.

## Static baselines on ledger B

Frozen v2-medium Investigator, about 2,002 cases (every anomalous JET candidate plus 1,200 normals). Precision is reweighted to the natural 3.3% anomaly rate.

| Model | Recall | False-positive rate | Precision | Review per 1,000 candidates |
|---|---|---|---|---|
| gpt-6.1-sol | 0.485 | 0.182 | 0.084 | 193 |
| gemini-3.8-flash | 0.153 | 0.052 | 0.091 | 56 |

GPT made no untraceable claims. Extra reasoning on GPT did not raise recall. The procedure that helped GPT did not help Gemini. Details, per-marking recall, and the fine-tune writeup are in `group-project/agent/README.md`. To rerun the same protocol on another model, follow `group-project/REPLICATE_ON_OTHER_MODELS.md`.

## Harness

Bundles in `group-project/harness/apply.py`:

- `v0` is the static five tools.
- `v_peer` adds a peer-rate tool, two procedure lines, and one forced peer-rate check.
- `v_share` adds a conditional-share tool on top of `v_peer`.
- `v_conflict` adds the weekend-multiple procedure, which is the patch the risk gate is meant to reject.

`probe_openai.py` accepts the old names too: `v2` loads `v0`, and `v3` loads `v_peer`.

Check the whitelist and the toy gate split (no model, no pandas):

```bash
cd group-project
python3 harness/check.py
```

The performance gate in `harness/gates.py` still uses unweighted F1. Score a real ledger with natural-prevalence precision and review burden before treating an accept as final. No bundle has been scored on a full ledger yet.

## Not in this repo

`.gitignore` keeps out `.env`, caches, LaTeX build files, `data/generated/` (rebuild with `scripts/generate_ledger.py`), and the SFT `train*.jsonl` files (rebuild with `agent/export_sft.py` and `agent/split_louo.py`). API keys stay in a local `.env` and are never committed.

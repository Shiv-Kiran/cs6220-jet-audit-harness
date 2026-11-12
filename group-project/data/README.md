# Group 12 dataset: ledgers A–D

Prepared 2026-10-08 for proposal §3.1 (Week 7 milestone: validate the generator, freeze splits and JET definitions).
Figures for every ledger are in [`VALIDATION.md`](VALIDATION.md); seeds, hashes, and frozen definitions are in [`manifest.json`](manifest.json).

## Source

**DIB General Ledger Data**: Gronewald, Stephan, Rombach, Fettke (2026), *Data in Brief* 69:113257, Zenodo [10.5281/zenodo.22014653](https://doi.org/10.5281/zenodo.22014653), CC BY 4.0.
This is a synthetic ledger for a garden-tool trading company covering fiscal years 2023–2024. It has about 102,400 journal entries and 256,200 posting lines. 850 entries are labelled anomalies in eight markings (M1–M8).
`raw/` holds both Zenodo files, and their MD5s match the record: `journal_entries_4203.csv` and the generator notebook `synthetic_data_4203.ipynb`.

## Splits: independent generator seeds

The generator is seedable, so the proposal's primary plan applies and the time-based fallback is not needed.

| Ledger | Seed | Role (proposal §3.3, §3.5) |
|---|---|---|
| A | 42 (the published Zenodo file) | failure discovery and evolution. The Critic may see `heldout/A` only |
| B | 1001 | patch validation for both gates; V0 stable-correct set |
| C | 2002 | confirms gate disagreements only and never changes a decision |
| D | 3003 | untouched final test, evaluated once |

Seeds are spaced apart because the notebook also uses `SEED+1` and `SEED+2` internally. Adjacent seeds would share random streams.
**Generator check:** rerunning the notebook with seed 42 reproduces the Zenodo file exactly in every raw column and in `label`/`marking`. The only difference is 214 lines of the `top_n` scope flag, caused by an unstable sort over tied amounts. See `VALIDATION.md`.

## Layout and who may read what

```
raw/        Zenodo download (unchanged)
generated/  notebook output for seeds 42/1001/2002/3003 (sources for B–D; 42 is the reproduction check)
runtime/L/ledger.parquet          ← the ONLY data agent tools (DuckDB) may query
cases/L/candidates.parquet        ← runner: all JET-flagged entries + rules hit
cases/L/sample_main.parquet       ← runner: frozen experiment case list, in run order
heldout/L/labels.parquet          ← scorer / gates only (and the Critic, for L = A only)
heldout/L/sample_design.parquet   ← scorer only: strata and weights
```

**`runtime/L/ledger.parquet`** has one row per posting line and contains the generator's raw columns only:
`entry_id, line_no, document_date, posting_date, entered_date, gl_account, gl_account_name, amount (DECIMAL 12,2), cd_flag, user, tax_rate, ref_entry_id, text`.

- **Removed:** `label`, `marking`, and the generator's precomputed flags `promptly`, `weekend`, `nwh`, `top_n`, `high_cash` (proposal §3.1).
- **Re-keyed:** generator ids such as `g_263` encode the scenario group. For example, every M2 anomaly has prefix `g_` or `ag_`, and every non-working-hour posting comes from the `f_`–`i_` groups. Entries are therefore renumbered `JE-<L>-NNNNNN` in entry-time order, like a document-number range. `ref_entry_id` uses the new ids.
- **Mapping back to generator ids:** `heldout/L/labels.parquet` (`source_posting_id`).
- **As-of-date tools:** filter on `entered_date <= <case entered_date>`.

```sql
-- DuckDB, from the group-project folder
SELECT * FROM 'data/runtime/B/ledger.parquet' WHERE entry_id = 'JE-B-012345';
SELECT c.entry_id, c.jet_rules FROM 'data/cases/B/sample_main.parquet' s
JOIN 'data/cases/B/candidates.parquet' c USING (entry_id) ORDER BY s.case_order;
```

## Frozen JET rules (candidate generation)

These are recomputed from raw columns at entry level and follow the generator's own definitions (notebook §4, §8, cell 98). A case is any entry hitting at least one rule. Each ledger has about 24,200 candidates, about 800 of them anomalous (3.3%).

| Rule | Definition |
|---|---|
| J1_high_amount | top 1,000 entries per fiscal year (posting-date year) by largest line amount, **ties at the cut included** |
| J2_high_cash | a line on cash account 1000 with amount > 1,500 |
| J3_delayed_10_29d | `entered_date − document_date` is 10–29 days |
| J3_very_delayed_gt29d | more than 29 days |
| J4_non_working_hours | entry hour < 8 or > 17 (the generator's definition; 17:xx counts as working hours) |
| J4_weekend | entered on Saturday or Sunday |

J2–J4 match the generator's columns exactly on all four ledgers. J1 is a superset of the generator's `top_n`: including ties adds 96–209 entries per ledger and makes the rule independent of library versions.
All M1–M6 anomalies fall inside the candidates. Only 21–27 of 60 M7 (shadow bank account) and 5–9 of 20 M8 (cross-linked clearing) entries do, so within-candidate recall and end-to-end recall differ for those two subtypes.

## Experiment sample (`sample_main`)

A full candidate set (about 24k cases per ledger) is too large for repeated LLM runs.
Each ledger's frozen sample therefore contains **every anomalous candidate (798–803) plus a simple random sample of 1,200 normal candidates**, about 2,000 cases in total. It was drawn with seed 6220 and `case_order` is shuffled.
Labels choose the sample, but agents only receive entry ids, so nothing per case is revealed.

How to score it, as the proposal requires ("precision adjusted to natural candidate prevalence"):

- **Weights:** each normal case carries `weight` ≈ 19.5 (that is, N_normal / 1,200) in `sample_design.parquet`. Anomalies have weight 1.
- **Within-candidate recall** = TP / candidate anomalies. This is exact, because every anomalous candidate is in the sample.
- **End-to-end recall** = TP / 850.
- **Natural-prevalence precision** = TP / (TP + Σ weight over flagged normals).
- **Review burden per 1,000 candidates** = 1000 × (TP + Σ weight over flagged normals) / N_candidates.
- **Smaller pilot samples:** take a prefix of `case_order`. Then recompute weights per stratum: weight = (stratum size among all candidates) / (stratum count in the prefix).
- **Subtype sizes (R2):** within the candidates, M7 has only 21–27 cases and M8 has 5–9 per ledger. Decide whether these count as "sufficiently represented".

## Known label leaks: decide before Week 8 tools

These leaks come from the published generator and are **not altered**, so results stay comparable with other work on this benchmark.

1. **Linked-entry user mismatch.**
   - **Cause:** a payment keeps its invoice's user, but the M1–M6 injection rewrites the user on one side of the link only.
   - **Size:** among candidates, "the linked entry has a different user" flags about 1,040 entries with **about 68% precision and about 89% recall**, against a 3.3% JET baseline.
   - **Who exposes it:** any tool that shows a linked entry's `user` (related-entry lookup, or entry lookup on a `ref_entry_id`).
   - **The authors' position:** the dataset authors recommend excluding these relational columns for ML.
   - **Options:** (a) the related-entry tool omits `user` and entry lookup refuses linked ids, or (b) keep it and give the C0c XGBoost baseline the same relational feature, so the comparison is fair.
   - **Analysing either way:** `labels.parquet` has a `linked_user_mismatch` column for checking whether agent verdicts rely on it.
2. **Account 1200** occurs only in the 60 M7 entries. This is a legitimate unusual-account signal by design, but it is trivial for any account-frequency tool.
3. **Anomaly users.** M1–M6 are defined by reassigning the entry to an unusual user: Max, Fred, or David, each of whom also posts normal entries. User–account frequency tools will be strong by design.

## Reproduce

Run with system `python3.9`: pandas 1.4.3, NumPy 1.23.1, SciPy 1.8.1, pyarrow 21.

```bash
python3.9 scripts/generate_ledger.py 42   data/generated   # ~3.5 min each; repeat for 1001 2002 3003
python3.9 scripts/prepare_dataset.py                       # ~15 s; validates, writes runtime/cases/heldout, manifest, report
```

`generate_ledger.py` executes the Zenodo notebook unchanged except for `SEED`. It adds `from __future__ import annotations` so the notebook's Python 3.10 type hints load on 3.9.
`prepare_dataset.py` is deterministic: a rerun reproduces every SHA-256 in `manifest.json`.

"""Build ledgers A-D for the Group 12 proposal (Section 3.1) from the Gronewald generator.

Inputs
  data/raw/journal_entries_4203.csv   published ledger (Zenodo 10.5281/zenodo.22014653), seed 42
  data/generated/journal_entries_final_2026_scope_<seed>.csv   scripts/generate_ledger.py output

Outputs (per ledger L in A-D)
  data/runtime/L/ledger.parquet        the only table agent tools may query (no labels, no flags,
                                       opaque entry ids)
  data/cases/L/candidates.parquet      every JET-flagged entry and the rules it hits
  data/cases/L/sample_main.parquet     frozen experiment case list, in run order
  data/heldout/L/labels.parquet        ground truth for every entry (scorer / Critic only)
  data/heldout/L/sample_design.parquet sampling strata and weights (scorer only)
  data/manifest.json, data/VALIDATION.md

Usage: python3.9 scripts/prepare_dataset.py
"""
import hashlib
import json
import platform
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

LEDGERS = {
    "A": {"seed": 42, "role": "failure discovery and harness evolution (Critic sees labels)",
          "source": "raw/journal_entries_4203.csv"},
    "B": {"seed": 1001, "role": "patch validation (both gates)",
          "source": "generated/journal_entries_final_2026_scope_1001.csv"},
    "C": {"seed": 2002, "role": "confirmation of gate disagreements only; never changes a decision",
          "source": "generated/journal_entries_final_2026_scope_2002.csv"},
    "D": {"seed": 3003, "role": "untouched final test, evaluated once",
          "source": "generated/journal_entries_final_2026_scope_3003.csv"},
}
REGENERATED_PUBLISHED = "generated/journal_entries_final_2026_scope_42.csv"
NOTEBOOK = "raw/synthetic_data_4203.ipynb"

# Experiment case sample: every anomalous JET candidate plus a simple random sample of
# normal JET candidates. Precision is reweighted to natural prevalence with `weight`.
N_NORMAL_SAMPLE = 1200
SAMPLE_SEED = 6220

MARKINGS = {
    0: "normal",
    1: "high amount, cash instead of bank/receivables, unusual user (Max)",
    2: "high cash disbursement, unusual user (Fred)",
    3: "delayed entry 10-29 days, unusual user (Fred)",
    4: "very delayed entry >29 days, unusual user (David)",
    5: "non-working hours, unusual user (Max)",
    6: "weekend entry, unusual user (Fred)",
    7: "shadow bank account (1200 instead of 1100)",
    8: "cross-linked clearing (ref_id points to wrong category)",
}
# Injection budget of the generator (two fiscal years), identical for every seed.
EXPECTED_MARKING_COUNTS = {1: 120, 2: 60, 3: 120, 4: 120, 5: 100, 6: 250, 7: 60, 8: 20}

# Frozen JET definitions, recomputed from raw ledger columns (the generator's
# notebook sections 4 and 8 / cell 98 JET_RULES). One flag per rule population.
JET_RULES = {
    "J1_high_amount": "top 1,000 entries per fiscal year by largest line amount; ties at the cut included",
    "J2_high_cash": "a line on cash account 1000 with amount > 1,500",
    "J3_delayed_10_29d": "entered_date - document_date between 10 and 29 days",
    "J3_very_delayed_gt29d": "entered_date - document_date above 29 days",
    "J4_non_working_hours": "entered before 08:00 or at/after 18:00 (hour < 8 or hour > 17)",
    "J4_weekend": "entered on Saturday or Sunday",
}
TOP_N = 1000

RAW_COLUMNS = ["posting_id", "document_date", "posting_date", "entered_date", "gl_account",
               "gl_account_name", "amount", "cd_flag", "user", "tax_rate", "ref_id", "text"]
GENERATOR_FLAGS = ["promptly", "weekend", "nwh", "top_n", "high_cash"]

RUNTIME_SCHEMA = pa.schema([
    ("entry_id", pa.string()), ("line_no", pa.int16()),
    ("document_date", pa.date32()), ("posting_date", pa.date32()),
    ("entered_date", pa.timestamp("ms")),  # Parquet has no second unit
    ("gl_account", pa.string()), ("gl_account_name", pa.string()),
    ("amount", pa.decimal128(12, 2)), ("cd_flag", pa.string()), ("user", pa.string()),
    ("tax_rate", pa.float64()), ("ref_entry_id", pa.string()), ("text", pa.string()),
])


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_ledger(path):
    return pd.read_csv(
        path, sep=";", keep_default_na=False,
        dtype={"posting_id": str, "gl_account": str, "ref_id": str, "amount": str, "text": str},
        parse_dates=["document_date", "posting_date", "entered_date"],
    )


def entry_level(lines):
    """One row per journal entry with the attributes the JET rules and labels need."""
    lines = lines.assign(
        amount_f=lines["amount"].astype(float),
        cash_gt_1500=(lines["gl_account"] == "1000") & (lines["amount"].astype(float) > 1500),
    )
    return lines.groupby("posting_id", sort=True).agg(
        document_date=("document_date", "first"), posting_date=("posting_date", "first"),
        entered_date=("entered_date", "first"), user=("user", "first"), ref_id=("ref_id", "first"),
        max_amount=("amount_f", "max"), cash_gt_1500=("cash_gt_1500", "any"),
        label=("label", "max"), marking=("marking", "max"),
        **{flag: (flag, "max") for flag in GENERATOR_FLAGS},
    )


def jet_flags(entries):
    days = (entries["entered_date"] - entries["document_date"]).dt.days
    hour = entries["entered_date"].dt.hour
    fiscal_year = entries["posting_date"].dt.year
    cut = entries.groupby(fiscal_year)["max_amount"].transform(
        lambda a: a.sort_values(ascending=False).iloc[TOP_N - 1])
    return pd.DataFrame({
        "J1_high_amount": entries["max_amount"] >= cut,
        "J2_high_cash": entries["cash_gt_1500"],
        "J3_delayed_10_29d": days.between(10, 29),
        "J3_very_delayed_gt29d": days > 29,
        "J4_non_working_hours": (hour < 8) | (hour > 17),
        "J4_weekend": entries["entered_date"].dt.weekday >= 5,
    }, index=entries.index)


def linked_user_mismatch(entries):
    """Entries whose user differs from an entry linked to them through ref_id.

    The generator keeps the invoice user on its payment and the anomaly injection
    rewrites the user of one side only, so this relation partly restates the label.
    """
    links = entries.loc[entries["ref_id"] != "0", ["ref_id", "user"]]
    parent_user = entries["user"].reindex(links["ref_id"]).to_numpy()
    mismatched = links[links["user"].to_numpy() != parent_user]
    return entries.index.isin(set(mismatched.index) | set(mismatched["ref_id"]))


def validate(lines, entries, flags):
    """Structural checks on an externally generated ledger; returns figures for the report."""
    assert list(lines.columns) == RAW_COLUMNS + ["promptly", "weekend", "nwh", "label", "marking",
                                                 "top_n", "high_cash"], list(lines.columns)
    per_entry_constant = ["document_date", "posting_date", "entered_date", "user", "ref_id",
                          "label", "marking"] + GENERATOR_FLAGS
    varying = lines.groupby("posting_id")[per_entry_constant].nunique().gt(1).any()
    assert not varying.any(), f"columns vary within an entry: {list(varying[varying].index)}"

    cents = (lines["amount"].astype(float) * 100).round().astype(np.int64)
    signed = cents.where(lines["cd_flag"] == "D", -cents)
    assert set(lines["cd_flag"]) == {"D", "C"}
    unbalanced = int((signed.groupby(lines["posting_id"]).sum() != 0).sum())
    line_counts = lines.groupby("posting_id").size()
    duplicate_accounts = int(lines.duplicated(["posting_id", "gl_account"]).sum())
    dangling_refs = int((~entries.loc[entries["ref_id"] != "0", "ref_id"].isin(entries.index)).sum())
    assert unbalanced == 0 and line_counts.min() >= 2 and duplicate_accounts == 0 and dangling_refs == 0

    assert ((entries["label"] == 1) == (entries["marking"] > 0)).all()
    marking_counts = entries.loc[entries["marking"] > 0, "marking"].value_counts().sort_index()
    assert marking_counts.to_dict() == EXPECTED_MARKING_COUNTS, marking_counts.to_dict()
    assert set(entries["posting_date"].dt.year) == {2023, 2024}

    # Recomputed rules must reproduce the generator's scope columns. top_n differs only
    # where tied amounts straddle the 1,000th entry: the generator's unstable sort picks
    # an arbitrary subset of the tie, the frozen rule keeps the whole tie.
    agreement = {
        "J2_high_cash": flags["J2_high_cash"].equals(entries["high_cash"] == 1),
        "J3_delayed_10_29d": flags["J3_delayed_10_29d"].equals(entries["promptly"] == 2),
        "J3_very_delayed_gt29d": flags["J3_very_delayed_gt29d"].equals(entries["promptly"] == 3),
        "J4_non_working_hours": flags["J4_non_working_hours"].equals(entries["nwh"] == 1),
        "J4_weekend": flags["J4_weekend"].equals(entries["weekend"] > 0),
    }
    assert all(agreement.values()), agreement
    generator_top = entries["top_n"] == 1
    assert not (generator_top & ~flags["J1_high_amount"]).any()
    assert (entries.loc[entries["marking"] == 1].index.isin(flags.index[flags["J1_high_amount"]])).all()

    return {
        "entries": len(entries), "lines": len(lines),
        "lines_per_entry": f"{line_counts.min()}-{line_counts.max()}",
        "entered_range": f"{entries['entered_date'].min():%Y-%m-%d} to {entries['entered_date'].max():%Y-%m-%d}",
        "anomalies": int(entries["label"].sum()),
        "j1_tie_extra_entries": int((flags["J1_high_amount"] & ~generator_top).sum()),
    }


def opaque_ids(entries, ledger, rng):
    """Number entries in entry-time order, like a document number range.

    Generator posting ids carry scenario prefixes (f_-i_ hold every non-working-hour
    posting, g_ every high-cash anomaly), so they must not reach agents.
    A payment can share its invoice's timestamp to the second, so at equal timestamps
    entries without a reference come first; remaining ties are broken randomly rather
    than by generator id.
    """
    order = entries.assign(
        is_clearing=entries["ref_id"] != "0", tiebreak=rng.random(len(entries)),
    ).sort_values(["entered_date", "is_clearing", "tiebreak"]).index
    return pd.Series([f"JE-{ledger}-{i:06d}" for i in range(1, len(order) + 1)], index=order)


def write_parquet(df, path, schema=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df, schema=schema, preserve_index=False)
    pq.write_table(table, path, compression="zstd")
    return {"path": str(path.relative_to(DATA)), "rows": table.num_rows, "sha256": sha256(path)}


def build(ledger, cfg, index):
    lines = read_ledger(DATA / cfg["source"])
    entries = entry_level(lines)
    flags = jet_flags(entries)
    stats = validate(lines, entries, flags)
    rng = np.random.default_rng(SAMPLE_SEED + index)

    entry_id = opaque_ids(entries, ledger, rng)
    candidate = flags.any(axis=1)
    anomaly = entries["label"] == 1
    mismatch = pd.Series(linked_user_mismatch(entries), index=entries.index)

    runtime = lines[RAW_COLUMNS].copy()
    runtime.insert(0, "entry_id", runtime["posting_id"].map(entry_id))
    runtime["line_no"] = runtime.groupby("posting_id").cumcount().add(1).astype("int16")
    runtime["ref_entry_id"] = runtime["ref_id"].map(entry_id)  # "0" (no reference) -> null
    runtime["amount"] = [Decimal(a).quantize(Decimal("0.01")) for a in runtime["amount"]]
    for column in ["document_date", "posting_date"]:
        runtime[column] = runtime[column].dt.date
    runtime = runtime.sort_values(["entry_id", "line_no"])[RUNTIME_SCHEMA.names]

    rule_names = list(JET_RULES)
    hits = flags.loc[candidate, rule_names]
    candidates = pd.DataFrame({
        "entry_id": entry_id[hits.index],
        "jet_rules": [[r for r, hit in zip(rule_names, row) if hit] for row in hits.itertuples(index=False)],
    }).sort_values("entry_id")

    normal_pool = entries.index[candidate & ~anomaly]
    sampled_normals = rng.choice(normal_pool, size=N_NORMAL_SAMPLE, replace=False)
    sample_ids = entries.index[candidate & anomaly].union(pd.Index(sampled_normals))
    sample = pd.DataFrame({"posting_id": sample_ids})
    sample["entry_id"] = sample["posting_id"].map(entry_id)
    sample["case_order"] = rng.permutation(len(sample)) + 1
    sample["stratum"] = np.where(anomaly.loc[sample["posting_id"]].to_numpy(), "anomaly", "normal")
    sample["inclusion_prob"] = np.where(sample["stratum"] == "anomaly", 1.0, N_NORMAL_SAMPLE / len(normal_pool))
    sample["weight"] = 1.0 / sample["inclusion_prob"]
    sample = sample.sort_values("case_order")

    labels = pd.DataFrame({
        "entry_id": entry_id[entries.index], "source_posting_id": entries.index,
        "fiscal_year": entries["posting_date"].dt.year.to_numpy(),
        "label": entries["label"].to_numpy(), "marking": entries["marking"].to_numpy(),
        "marking_name": entries["marking"].map(MARKINGS).to_numpy(),
        "is_jet_candidate": candidate.to_numpy(), "in_sample_main": entries.index.isin(sample_ids),
        "linked_user_mismatch": mismatch.to_numpy(),
        **{f"generator_{flag}": entries[flag].to_numpy() for flag in GENERATOR_FLAGS},
    }).sort_values("entry_id")

    outputs = {
        "runtime_ledger": write_parquet(runtime, DATA / "runtime" / ledger / "ledger.parquet", RUNTIME_SCHEMA),
        "candidates": write_parquet(candidates, DATA / "cases" / ledger / "candidates.parquet"),
        "sample_main": write_parquet(sample[["entry_id", "case_order"]], DATA / "cases" / ledger / "sample_main.parquet"),
        "labels": write_parquet(labels, DATA / "heldout" / ledger / "labels.parquet"),
        "sample_design": write_parquet(sample[["entry_id", "stratum", "inclusion_prob", "weight"]],
                                       DATA / "heldout" / ledger / "sample_design.parquet"),
    }

    # Label isolation: nothing derived from labels or generator ids is agent-visible.
    forbidden = {"posting_id", "ref_id", "label", "marking", *GENERATOR_FLAGS}
    assert not forbidden & set(pq.read_schema(DATA / outputs["runtime_ledger"]["path"]).names)
    assert runtime["entry_id"].str.fullmatch(rf"JE-{ledger}-\d{{6}}").all()
    assert runtime["ref_entry_id"].dropna().isin(runtime["entry_id"]).all()
    assert runtime["ref_entry_id"].notna().sum() == (lines["ref_id"] != "0").sum()

    by_marking = pd.DataFrame({
        "total": entries.loc[anomaly, "marking"].value_counts(),
        "in_candidates": entries.loc[anomaly & candidate, "marking"].value_counts(),
    }).reindex(range(1, 9)).fillna(0).astype(int)
    rules = pd.DataFrame({
        "population": flags.sum(), "anomalies": flags[anomaly].sum(),
    })
    rules["precision"] = rules["anomalies"] / rules["population"]
    in_cand = entries[candidate]
    linked = entries[entries["ref_id"] != "0"]
    stats.update({
        "candidates": int(candidate.sum()),
        "candidate_anomalies": int((candidate & anomaly).sum()),
        "candidate_prevalence": float((candidate & anomaly).sum() / candidate.sum()),
        "sample_main": {"cases": len(sample), "anomalies": int((sample["stratum"] == "anomaly").sum()),
                        "normals": N_NORMAL_SAMPLE, "normal_pool": len(normal_pool),
                        "normal_weight": float(len(normal_pool) / N_NORMAL_SAMPLE)},
        "leak_linked_user_mismatch": {
            "candidates_flagged": int(mismatch[candidate].sum()),
            "precision_in_candidates": float((in_cand["label"][mismatch[candidate]] == 1).mean()),
            "recall_in_candidates": float(mismatch[candidate & anomaly].mean()),
        },
        "forward_refs_by_marking": {
            int(m): int(n) for m, n in linked.loc[
                entry_id[linked["ref_id"]].to_numpy() > entry_id[linked.index].to_numpy(),
                "marking"].value_counts().sort_index().items()},
        "leak_account_1200": {
            "entries": int(lines.loc[lines["gl_account"] == "1200", "posting_id"].nunique()),
            "of_which_marking_7": int(entries.loc[lines.loc[lines["gl_account"] == "1200", "posting_id"].unique(), "marking"].eq(7).sum()),
        },
    })
    return stats, by_marking, rules, outputs


def compare_regenerated():
    """Diff the seed-42 rerun of the generator against the published ledger, cell by cell."""
    published = pd.read_csv(DATA / LEDGERS["A"]["source"], sep=";", dtype=str, keep_default_na=False)
    rerun = pd.read_csv(DATA / REGENERATED_PUBLISHED, sep=";", dtype=str, keep_default_na=False)
    assert published.shape == rerun.shape and list(published.columns) == list(rerun.columns)
    differing = (published != rerun).sum()
    return {column: int(n) for column, n in differing.items() if n}


def report(results, regenerated_diff, manifest):
    out = ["# Dataset validation report", "",
           "Generated by `scripts/prepare_dataset.py`; do not edit by hand.", "",
           "## Generator reproduction (Week 7: validate Gronewald generator)", "",
           f"Re-running the published notebook with seed 42 on Python {platform.python_version()} / "
           f"pandas {pd.__version__} / NumPy {np.__version__} reproduces all 256,232 published rows. "
           "Cells that differ from the Zenodo file:", ""]
    out += [f"- `{c}`: {n} lines" for c, n in regenerated_diff.items()] or ["- none"]
    out += ["", "Every raw column, `label`, `marking`, `promptly`, `weekend`, `nwh` and `high_cash` "
            "are identical. `top_n` comes from an unstable sort over tied amounts at the 1,000th "
            "entry (notebook cell 82), so tie membership depends on library versions. The frozen J1 "
            "rule below includes the whole tie, which makes it version-independent.", ""]

    out += ["## Ledgers", "", "| Ledger | Seed | Role | Entries | Lines | Anomalies | JET candidates | "
            "Candidate anomalies | Prevalence | Main sample |", "|---|---|---|---|---|---|---|---|---|---|"]
    for ledger, (stats, _, _, _) in results.items():
        s = stats["sample_main"]
        out.append(f"| {ledger} | {LEDGERS[ledger]['seed']} | {LEDGERS[ledger]['role']} | {stats['entries']:,} | "
                   f"{stats['lines']:,} | {stats['anomalies']} | {stats['candidates']:,} | "
                   f"{stats['candidate_anomalies']} | {stats['candidate_prevalence']:.2%} | "
                   f"{s['cases']:,} ({s['anomalies']} anomalies + {s['normals']:,} normals, normal weight {s['normal_weight']:.2f}) |")
    out += ["", "All ledgers pass: balanced entries (debits = credits to the cent), at least two lines "
            "per entry, no repeated account within an entry, every `ref_id` resolves, `label` = "
            "(`marking` > 0), the generator's fixed injection budget per marking, fiscal years "
            "2023-2024, and recomputed J2-J4 flags identical to the generator's scope columns.", ""]

    out += ["## Anomalies by marking (total / inside JET candidates)", "",
            "| Marking | Description | " + " | ".join(results) + " |", "|---|---|" + "---|" * len(results)]
    for m in range(1, 9):
        cells = [f"{r[1].loc[m, 'total']} / {r[1].loc[m, 'in_candidates']}" for r in results.values()]
        out.append(f"| M{m} | {MARKINGS[m]} | " + " | ".join(cells) + " |")

    out += ["", "## JET rule populations (population / anomalies / precision)", "",
            "| Rule | Definition | " + " | ".join(results) + " |", "|---|---|" + "---|" * len(results)]
    for rule, definition in JET_RULES.items():
        cells = [f"{int(r[2].loc[rule, 'population']):,} / {int(r[2].loc[rule, 'anomalies'])} / "
                 f"{r[2].loc[rule, 'precision']:.1%}" for r in results.values()]
        out.append(f"| {rule} | {definition} | " + " | ".join(cells) + " |")
    out += ["", "J1 extra entries from including ties at the cut: " +
            ", ".join(f"{k} {v[0]['j1_tie_extra_entries']}" for k, v in results.items()) + ".", ""]

    out += ["## Known label leaks in the benchmark (not altered)", "",
            "| Ledger | Linked-user mismatch: candidates flagged | precision | recall | "
            "Entries using account 1200 | of which M7 |", "|---|---|---|---|---|---|"]
    for ledger, (stats, _, _, _) in results.items():
        u, a = stats["leak_linked_user_mismatch"], stats["leak_account_1200"]
        out.append(f"| {ledger} | {u['candidates_flagged']:,} | {u['precision_in_candidates']:.1%} | "
                   f"{u['recall_in_candidates']:.1%} | {a['entries']} | {a['of_which_marking_7']} |")
    out += ["", "See `data/README.md` for what these mean for tool design.", "",
            "## Label isolation", "", "Asserted for every ledger: `runtime/*/ledger.parquet` has none of "
            "`posting_id`, `ref_id`, `label`, `marking`, `promptly`, `weekend`, `nwh`, `top_n`, "
            "`high_cash`; entry ids match `JE-<ledger>-NNNNNN`; every `ref_entry_id` resolves; "
            "reference count is preserved.", "",
            "## Files", "", "| File | Rows | SHA-256 |", "|---|---|---|"]
    for ledger_entry in manifest["ledgers"].values():
        for output in ledger_entry["outputs"].values():
            out.append(f"| `{output['path']}` | {output['rows']:,} | `{output['sha256'][:16]}…` |")
    (DATA / "VALIDATION.md").write_text("\n".join(out) + "\n")


def main():
    results = {ledger: build(ledger, cfg, i) for i, (ledger, cfg) in enumerate(LEDGERS.items())}
    regenerated_diff = compare_regenerated()
    manifest = {
        "dataset": "DIB General Ledger Data (Gronewald, Stephan, Rombach, Fettke 2026), CC BY 4.0",
        "doi": "10.5281/zenodo.22014653",
        "generator_notebook": {"path": NOTEBOOK, "sha256": sha256(DATA / NOTEBOOK)},
        "environment": {"python": platform.python_version(), "pandas": pd.__version__,
                        "numpy": np.__version__, "pyarrow": pa.__version__},
        "jet_rules": JET_RULES,
        "markings": MARKINGS,
        "sample_main": {"design": "all anomalous JET candidates + simple random sample of normal JET candidates",
                        "n_normal": N_NORMAL_SAMPLE, "seed": SAMPLE_SEED},
        "split_strategy": "independent generator seeds (proposal 3.1 primary plan); time-based fallback not needed",
        "ledgers": {
            ledger: {**cfg, "source_sha256": sha256(DATA / cfg["source"]),
                     "stats": stats, "outputs": outputs}
            for ledger, cfg in LEDGERS.items()
            for stats, _, _, outputs in [results[ledger]]
        },
        "seed42_regeneration_diff_lines": regenerated_diff,
    }
    (DATA / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    report(results, regenerated_diff, manifest)
    for ledger, (stats, _, _, _) in results.items():
        print(ledger, stats["entries"], stats["candidates"], stats["candidate_anomalies"], stats["sample_main"]["cases"])


if __name__ == "__main__":
    main()

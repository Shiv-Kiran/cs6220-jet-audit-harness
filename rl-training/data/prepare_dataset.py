"""Build stock ledgers A-D from the Gronewald DIB General Ledger generator output.

Inputs (under --data-dir, default data/):
  raw/journal_entries_4203.csv                          published seed-42 ledger (for ledger A)
  generated/journal_entries_final_2026_scope_<seed>.csv generate_ledger.py output (seeds 1001, 2002, 3003)

Outputs (per ledger L):
  runtime/L/ledger.parquet        read-only ledger lines (no labels, no flags, opaque entry ids)
  cases/L/candidates.parquet      every JET-flagged entry and the rules it hits
  cases/L/sample_main.parquet     stratified evaluation case list, in fixed order
  heldout/L/labels.parquet        ground truth for every entry (scorer only)
  heldout/L/sample_design.parquet sampling strata and natural-prevalence weights (scorer only)
  manifest.json

Usage:
    python data/prepare_dataset.py [--ledgers B D] [--data-dir data]
"""
import argparse
import hashlib
import json
import platform
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

DEFAULT_DATA = Path(__file__).resolve().parent

LEDGERS = {
    "A": {
        "index": 0,
        "seed": 42,
        "role": "stock ledger A (published seed-42 file)",
        "source": "raw/journal_entries_4203.csv",
    },
    "B": {
        "index": 1,
        "seed": 1001,
        "role": "held-out evaluation ledger B",
        "source": "generated/journal_entries_final_2026_scope_1001.csv",
    },
    "C": {
        "index": 2,
        "seed": 2002,
        "role": "stock ledger C",
        "source": "generated/journal_entries_final_2026_scope_2002.csv",
    },
    "D": {
        "index": 3,
        "seed": 3003,
        "role": "held-out test ledger D",
        "source": "generated/journal_entries_final_2026_scope_3003.csv",
    },
}
NOTEBOOK = "raw/synthetic_data_4203.ipynb"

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
EXPECTED_MARKING_COUNTS = {1: 120, 2: 60, 3: 120, 4: 120, 5: 100, 6: 250, 7: 60, 8: 20}

JET_RULES = {
    "J1_high_amount": "top 1,000 entries per fiscal year by largest line amount; ties at the cut included",
    "J2_high_cash": "a line on cash account 1000 with amount > 1,500",
    "J3_delayed_10_29d": "entered_date - document_date between 10 and 29 days",
    "J3_very_delayed_gt29d": "entered_date - document_date above 29 days",
    "J4_non_working_hours": "entered before 08:00 or at/after 18:00 (hour < 8 or hour > 17)",
    "J4_weekend": "entered on Saturday or Sunday",
}
TOP_N = 1000

RAW_COLUMNS = [
    "posting_id", "document_date", "posting_date", "entered_date", "gl_account",
    "gl_account_name", "amount", "cd_flag", "user", "tax_rate", "ref_id", "text",
]
GENERATOR_FLAGS = ["promptly", "weekend", "nwh", "top_n", "high_cash"]

RUNTIME_SCHEMA = pa.schema([
    ("entry_id", pa.string()),
    ("line_no", pa.int16()),
    ("document_date", pa.date32()),
    ("posting_date", pa.date32()),
    ("entered_date", pa.timestamp("ms")),
    ("gl_account", pa.string()),
    ("gl_account_name", pa.string()),
    ("amount", pa.decimal128(12, 2)),
    ("cd_flag", pa.string()),
    ("user", pa.string()),
    ("tax_rate", pa.float64()),
    ("ref_entry_id", pa.string()),
    ("text", pa.string()),
])


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_ledger(path):
    return pd.read_csv(
        path,
        sep=";",
        keep_default_na=False,
        dtype={"posting_id": str, "gl_account": str, "ref_id": str, "amount": str, "text": str},
        parse_dates=["document_date", "posting_date", "entered_date"],
    )


def entry_level(lines):
    lines = lines.assign(
        amount_f=lines["amount"].astype(float),
        cash_gt_1500=(lines["gl_account"] == "1000") & (lines["amount"].astype(float) > 1500),
    )
    return lines.groupby("posting_id", sort=True).agg(
        document_date=("document_date", "first"),
        posting_date=("posting_date", "first"),
        entered_date=("entered_date", "first"),
        user=("user", "first"),
        ref_id=("ref_id", "first"),
        max_amount=("amount_f", "max"),
        cash_gt_1500=("cash_gt_1500", "any"),
        label=("label", "max"),
        marking=("marking", "max"),
        **{flag: (flag, "max") for flag in GENERATOR_FLAGS},
    )


def jet_flags(entries):
    days = (entries["entered_date"] - entries["document_date"]).dt.days
    hour = entries["entered_date"].dt.hour
    fiscal_year = entries["posting_date"].dt.year
    cut = entries.groupby(fiscal_year)["max_amount"].transform(
        lambda a: a.sort_values(ascending=False).iloc[TOP_N - 1]
    )
    return pd.DataFrame({
        "J1_high_amount": entries["max_amount"] >= cut,
        "J2_high_cash": entries["cash_gt_1500"],
        "J3_delayed_10_29d": days.between(10, 29),
        "J3_very_delayed_gt29d": days > 29,
        "J4_non_working_hours": (hour < 8) | (hour > 17),
        "J4_weekend": entries["entered_date"].dt.weekday >= 5,
    }, index=entries.index)


def linked_user_mismatch(entries):
    links = entries.loc[entries["ref_id"] != "0", ["ref_id", "user"]]
    parent_user = entries["user"].reindex(links["ref_id"]).to_numpy()
    mismatched = links[links["user"].to_numpy() != parent_user]
    return entries.index.isin(set(mismatched.index) | set(mismatched["ref_id"]))


def validate(lines, entries, flags):
    assert list(lines.columns) == RAW_COLUMNS + [
        "promptly", "weekend", "nwh", "label", "marking", "top_n", "high_cash"
    ], list(lines.columns)
    per_entry_constant = [
        "document_date", "posting_date", "entered_date", "user", "ref_id", "label", "marking"
    ] + GENERATOR_FLAGS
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
        "entries": len(entries),
        "lines": len(lines),
        "lines_per_entry": f"{line_counts.min()}-{line_counts.max()}",
        "entered_range": f"{entries['entered_date'].min():%Y-%m-%d} to {entries['entered_date'].max():%Y-%m-%d}",
        "anomalies": int(entries["label"].sum()),
        "j1_tie_extra_entries": int((flags["J1_high_amount"] & ~generator_top).sum()),
    }


def opaque_ids(entries, ledger, rng):
    order = entries.assign(
        is_clearing=entries["ref_id"] != "0",
        tiebreak=rng.random(len(entries)),
    ).sort_values(["entered_date", "is_clearing", "tiebreak"]).index
    return pd.Series([f"JE-{ledger}-{i:06d}" for i in range(1, len(order) + 1)], index=order)


def write_parquet(df, path, schema=None, rel_root=DEFAULT_DATA):
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df, schema=schema, preserve_index=False)
    pq.write_table(table, path, compression="zstd")
    return {"path": str(path.relative_to(rel_root)), "rows": table.num_rows, "sha256": sha256(path)}


def build(ledger, cfg, data_dir):
    lines = read_ledger(data_dir / cfg["source"])
    entries = entry_level(lines)
    flags = jet_flags(entries)
    stats = validate(lines, entries, flags)
    rng = np.random.default_rng(SAMPLE_SEED + cfg["index"])

    entry_id = opaque_ids(entries, ledger, rng)
    candidate = flags.any(axis=1)
    anomaly = entries["label"] == 1
    mismatch = pd.Series(linked_user_mismatch(entries), index=entries.index)

    runtime = lines[RAW_COLUMNS].copy()
    runtime.insert(0, "entry_id", runtime["posting_id"].map(entry_id))
    runtime["line_no"] = runtime.groupby("posting_id").cumcount().add(1).astype("int16")
    runtime["ref_entry_id"] = runtime["ref_id"].map(entry_id)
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
        "entry_id": entry_id[entries.index],
        "source_posting_id": entries.index,
        "fiscal_year": entries["posting_date"].dt.year.to_numpy(),
        "label": entries["label"].to_numpy(),
        "marking": entries["marking"].to_numpy(),
        "marking_name": entries["marking"].map(MARKINGS).to_numpy(),
        "is_jet_candidate": candidate.to_numpy(),
        "in_sample_main": entries.index.isin(sample_ids),
        "linked_user_mismatch": mismatch.to_numpy(),
        **{f"generator_{flag}": entries[flag].to_numpy() for flag in GENERATOR_FLAGS},
    }).sort_values("entry_id")

    outputs = {
        "runtime_ledger": write_parquet(runtime, data_dir / "runtime" / ledger / "ledger.parquet", RUNTIME_SCHEMA, data_dir),
        "candidates": write_parquet(candidates, data_dir / "cases" / ledger / "candidates.parquet", rel_root=data_dir),
        "sample_main": write_parquet(sample[["entry_id", "case_order"]], data_dir / "cases" / ledger / "sample_main.parquet", rel_root=data_dir),
        "labels": write_parquet(labels, data_dir / "heldout" / ledger / "labels.parquet", rel_root=data_dir),
        "sample_design": write_parquet(
            sample[["entry_id", "stratum", "inclusion_prob", "weight"]],
            data_dir / "heldout" / ledger / "sample_design.parquet",
            rel_root=data_dir,
        ),
    }

    forbidden = {"posting_id", "ref_id", "label", "marking", *GENERATOR_FLAGS}
    assert not forbidden & set(pq.read_schema(data_dir / outputs["runtime_ledger"]["path"]).names)
    assert runtime["entry_id"].str.fullmatch(rf"JE-{ledger}-\d{{6}}").all()
    assert runtime["ref_entry_id"].dropna().isin(runtime["entry_id"]).all()
    assert runtime["ref_entry_id"].notna().sum() == (lines["ref_id"] != "0").sum()

    stats.update({
        "candidates": int(candidate.sum()),
        "candidate_anomalies": int((candidate & anomaly).sum()),
        "candidate_prevalence": float((candidate & anomaly).sum() / candidate.sum()),
        "sample_main": {
            "cases": len(sample),
            "anomalies": int((sample["stratum"] == "anomaly").sum()),
            "normals": N_NORMAL_SAMPLE,
            "normal_pool": len(normal_pool),
            "normal_weight": float(len(normal_pool) / N_NORMAL_SAMPLE),
        },
    })
    return stats, outputs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA))
    ap.add_argument("--ledgers", nargs="+", choices=list(LEDGERS), default=None,
                    help="Subset of ledgers to prepare (default: all ledgers whose source CSV exists)")
    args = ap.parse_args()

    data_dir = Path(args.data_dir).resolve()
    chosen = args.ledgers or [k for k, v in LEDGERS.items() if (data_dir / v["source"]).exists()]
    if not chosen:
        raise SystemExit(f"No source CSVs found under {data_dir}. Run generate_ledger.py first.")

    manifest_path = data_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {
        "dataset": "DIB General Ledger Data (Gronewald, Stephan, Rombach, Fettke 2026), CC BY 4.0",
        "doi": "10.5281/zenodo.22014653",
        "jet_rules": JET_RULES,
        "markings": MARKINGS,
        "sample_main": {"n_normal": N_NORMAL_SAMPLE, "seed": SAMPLE_SEED},
        "ledgers": {},
    }
    manifest["environment"] = {
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "pyarrow": pa.__version__,
    }
    nb = data_dir / NOTEBOOK
    if nb.exists():
        manifest["generator_notebook"] = {"path": NOTEBOOK, "sha256": sha256(nb)}

    for ledger in chosen:
        cfg = LEDGERS[ledger]
        stats, outputs = build(ledger, cfg, data_dir)
        manifest["ledgers"][ledger] = {
            **{k: v for k, v in cfg.items() if k != "index"},
            "source_sha256": sha256(data_dir / cfg["source"]),
            "stats": stats,
            "outputs": outputs,
        }
        print(f"{ledger}: entries={stats['entries']:,} candidates={stats['candidates']:,} "
              f"anomalies={stats['candidate_anomalies']} sample={stats['sample_main']['cases']}")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()

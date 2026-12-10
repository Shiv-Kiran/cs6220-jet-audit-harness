"""Turn randomized generator runs (generate_random_ledger.py) into the same Parquet layout as ledgers A-D.

Inputs   <rl-dir>/generated/journal_entries_random_<seed>.csv and config_<seed>.json
Outputs  <rl-dir>/runtime/<ID>/ledger.parquet        read-only ledger (no labels, no flags, opaque entry ids)
         <rl-dir>/cases/<ID>/candidates.parquet      every JET candidate and its rules
         <rl-dir>/heldout/<ID>/labels.parquet        ground truth per entry
         <rl-dir>/heldout/<ID>/sample_design.parquet all anomalous candidates + 1,200 normals, with weights
         <rl-dir>/heldout/<ID>/config.json           generator configuration (role map: reveals labels)
         <rl-dir>/manifest.json                      split, stats and hashes per ledger

ID is R<seed> for training seeds (< 20000) and V<seed> for dev seeds (>= 20000).

Usage:
    python data/prepare_random.py [--rl-dir data/rl] [--keep-csv]
"""
import argparse
import json
import sys
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_dataset import (  # noqa: E402
    DEFAULT_DATA,
    GENERATOR_FLAGS,
    JET_RULES,
    N_NORMAL_SAMPLE,
    RAW_COLUMNS,
    RUNTIME_SCHEMA,
    entry_level,
    jet_flags,
    linked_user_mismatch,
    opaque_ids,
    read_ledger,
    sha256,
    write_parquet,
)

FAMILIES = {
    0: "normal",
    1: "high amount booked to cash, unusual user",
    2: "high cash disbursement, unusual user",
    3: "delayed entry 10-29 days, unusual user",
    4: "very delayed entry >29 days, unusual user",
    5: "non-working hours, unusual user",
    6: "weekend entry, unusual user",
    7: "shadow bank account",
    8: "cross-linked clearing",
}


def validate(lines, entries, flags):
    assert list(lines.columns) == RAW_COLUMNS + [
        "promptly", "weekend", "nwh", "label", "marking", "top_n", "high_cash"
    ], list(lines.columns)
    constant = ["document_date", "posting_date", "entered_date", "user", "ref_id", "label", "marking"] + GENERATOR_FLAGS
    assert not lines.groupby("posting_id")[constant].nunique().gt(1).any().any()
    cents = (lines["amount"].astype(float) * 100).round().astype(np.int64)
    signed = cents.where(lines["cd_flag"] == "D", -cents)
    assert (signed.groupby(lines["posting_id"]).sum() == 0).all(), "unbalanced entry"
    assert lines.groupby("posting_id").size().min() >= 2
    assert not lines.duplicated(["posting_id", "gl_account"]).any()
    assert entries.loc[entries["ref_id"] != "0", "ref_id"].isin(entries.index).all()
    assert ((entries["label"] == 1) == (entries["marking"] > 0)).all()
    assert set(entries["posting_date"].dt.year) == {2023, 2024}
    assert flags["J2_high_cash"].equals(entries["high_cash"] == 1)
    assert flags["J3_delayed_10_29d"].equals(entries["promptly"] == 2)
    assert flags["J3_very_delayed_gt29d"].equals(entries["promptly"] == 3)
    assert flags["J4_non_working_hours"].equals(entries["nwh"] == 1)
    assert flags["J4_weekend"].equals(entries["weekend"] > 0)


def build(csv, cfg, rl_dir):
    seed = cfg["seed"]
    ledger_id = f"R{seed}" if seed < 20000 else f"V{seed}"
    lines = read_ledger(csv)
    entries = entry_level(lines)
    flags = jet_flags(entries)
    validate(lines, entries, flags)
    rng = np.random.default_rng(seed)

    entry_id = opaque_ids(entries, cfg["entry_id_letter"], rng)
    candidate, anomaly = flags.any(axis=1), entries["label"] == 1
    mismatch = linked_user_mismatch(entries)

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
    sample_ids = entries.index[candidate & anomaly].union(
        pd.Index(rng.choice(normal_pool, size=N_NORMAL_SAMPLE, replace=False))
    )
    sample = pd.DataFrame({"entry_id": entry_id[sample_ids].to_numpy()})
    sample["stratum"] = np.where(anomaly.loc[sample_ids].to_numpy(), "anomaly", "normal")
    sample["inclusion_prob"] = np.where(sample["stratum"] == "anomaly", 1.0, N_NORMAL_SAMPLE / len(normal_pool))
    sample["weight"] = 1.0 / sample["inclusion_prob"]

    labels = pd.DataFrame({
        "entry_id": entry_id[entries.index],
        "source_posting_id": entries.index,
        "fiscal_year": entries["posting_date"].dt.year.to_numpy(),
        "label": entries["label"].to_numpy(),
        "marking": entries["marking"].to_numpy(),
        "marking_name": entries["marking"].map(FAMILIES).to_numpy(),
        "is_jet_candidate": candidate.to_numpy(),
        "in_sample_main": entries.index.isin(sample_ids),
        "linked_user_mismatch": mismatch,
        **{f"generator_{flag}": entries[flag].to_numpy() for flag in GENERATOR_FLAGS},
    }).sort_values("entry_id")

    outputs = {
        "runtime_ledger": write_parquet(runtime, rl_dir / "runtime" / ledger_id / "ledger.parquet", RUNTIME_SCHEMA, rl_dir),
        "candidates": write_parquet(candidates, rl_dir / "cases" / ledger_id / "candidates.parquet", rel_root=rl_dir),
        "labels": write_parquet(labels, rl_dir / "heldout" / ledger_id / "labels.parquet", rel_root=rl_dir),
        "sample_design": write_parquet(sample.sort_values("entry_id"), rl_dir / "heldout" / ledger_id / "sample_design.parquet", rel_root=rl_dir),
    }
    (rl_dir / "heldout" / ledger_id / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    assert runtime["entry_id"].str.fullmatch(rf"JE-{cfg['entry_id_letter']}-\d{{6}}").all()
    assert runtime["ref_entry_id"].dropna().isin(runtime["entry_id"]).all()
    assert not set(runtime["user"]) & {"Alice", "Bob", "Charlie", "David", "Fred", "Max"}

    by_marking = entries.loc[anomaly & candidate, "marking"].value_counts().sort_index()
    users = entries.assign(cand=candidate, anom=anomaly & candidate).groupby("user").agg(
        entries=("cand", "size"),
        candidates=("cand", "sum"),
        candidate_anomalies=("anom", "sum"),
    )
    stats = {
        "split": "train" if ledger_id.startswith("R") else "dev",
        "entries": len(entries),
        "lines": len(lines),
        "anomalies": int(anomaly.sum()),
        "candidates": int(candidate.sum()),
        "candidate_anomalies": int((candidate & anomaly).sum()),
        "candidate_prevalence": float((candidate & anomaly).sum() / candidate.sum()),
        "candidate_anomalies_by_marking": {f"M{int(k)}": int(v) for k, v in by_marking.items()},
        "users": {u: {k: int(v) for k, v in r.items()} for u, r in users.iterrows()},
        "leak_linked_user_mismatch_precision": float(
            entries.loc[candidate & pd.Series(mismatch, index=entries.index), "label"].mean()
        ),
    }
    return ledger_id, {"seed": seed, "source_sha256": sha256(csv), "stats": stats, "outputs": outputs}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rl-dir", default=str(DEFAULT_DATA / "rl"))
    ap.add_argument("--keep-csv", action="store_true")
    args = ap.parse_args()

    rl_dir = Path(args.rl_dir).resolve()
    manifest_path = rl_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"ledgers": {}}
    for config in sorted((rl_dir / "generated").glob("config_*.json")):
        cfg = json.loads(config.read_text())
        csv = config.with_name(f"journal_entries_random_{cfg['seed']}.csv")
        if not csv.exists():
            continue
        ledger_id, entry = build(csv, cfg, rl_dir)
        manifest["ledgers"][ledger_id] = entry
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        s = entry["stats"]
        print(
            f"{ledger_id}: entries {s['entries']:,} candidates {s['candidates']:,} "
            f"anomalies in candidates {s['candidate_anomalies']} ({s['candidate_prevalence']:.2%}) "
            f"{s['candidate_anomalies_by_marking']}"
        )
        if not args.keep_csv:
            csv.unlink()


if __name__ == "__main__":
    main()

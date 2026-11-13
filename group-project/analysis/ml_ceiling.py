"""Benchmark-suitability probe: how far do tabular models get on JET candidates?

Trains on ledger A candidates, tests on ledger B candidates, using only runtime-visible
columns. Feature set "entry" excludes relations between entries; "entry+links" adds the
linked-entry user mismatch that the generator leaks (data/README.md).
Usage: python3.9 analysis/ml_ceiling.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve

DATA = Path(__file__).resolve().parents[1] / "data"
ACCOUNTS = ["1000", "1100", "1200", "1400", "1576", "1600", "1776", "3400", "8400"]


def features(ledger):
    lines = pd.read_parquet(DATA / "runtime" / ledger / "ledger.parquet")
    lines["amount"] = lines["amount"].astype(float)
    e = lines.groupby("entry_id").agg(
        user=("user", "first"), entered=("entered_date", "first"), doc=("document_date", "first"),
        ref=("ref_entry_id", "first"), max_amount=("amount", "max"), n_lines=("amount", "size"),
        tax=("tax_rate", "first"), text=("text", "first"))
    acc = pd.crosstab(lines["entry_id"], lines["gl_account"]).reindex(columns=ACCOUNTS, fill_value=0).gt(0)
    X = pd.DataFrame(index=e.index)
    X["log_amount"] = np.log1p(e["max_amount"])
    X["n_lines"] = e["n_lines"]
    X["tax"] = e["tax"]
    X["hour"] = e["entered"].dt.hour
    X["weekday"] = e["entered"].dt.weekday
    X["delay"] = (e["entered"] - pd.to_datetime(e["doc"])).dt.days
    X["has_ref"] = e["ref"].notna()
    X["is_followup"] = e["text"].str.match(r"(Reversal|Credit note|Accrual|Deferral|Release|Invoice|Payment) ")
    for a in ACCOUNTS:
        X[f"acc_{a}"] = acc[a]
    users = sorted(e["user"].unique())
    for u in ["Alice", "Bob", "Charlie", "David", "Fred", "Max"]:
        X[f"user_{u}"] = e["user"] == u
    # how common is this user on these accounts in the whole ledger (an auditor's frequency view)
    ua = lines.groupby(["user", "gl_account"]).size()
    lines["ua_freq"] = ua.reindex(pd.MultiIndex.from_frame(lines[["user", "gl_account"]])).to_numpy()
    X["min_user_account_freq"] = np.log1p(lines.groupby("entry_id")["ua_freq"].min())
    # leak: linked entry (either direction) has a different user
    linked = e.loc[e["ref"].notna(), ["ref", "user"]]
    mm = linked[linked["user"].to_numpy() != e["user"].reindex(linked["ref"]).to_numpy()]
    X_links = X.copy()
    X_links["linked_user_mismatch"] = e.index.isin(set(mm.index) | set(mm["ref"]))
    cand = pd.read_parquet(DATA / "cases" / ledger / "candidates.parquet").set_index("entry_id")
    for r in ["J1_high_amount", "J2_high_cash", "J3_delayed_10_29d", "J3_very_delayed_gt29d", "J4_non_working_hours", "J4_weekend"]:
        hit = cand["jet_rules"].apply(lambda rules: r in rules)
        X[r] = hit.reindex(X.index, fill_value=False)
        X_links[r] = X[r]
    labels = pd.read_parquet(DATA / "heldout" / ledger / "labels.parquet").set_index("entry_id")
    keep = cand.index
    return X.loc[keep].astype(float), X_links.loc[keep].astype(float), labels.loc[keep]


def report(name, model, Xtr, ytr, Xte, yte, marking):
    model.fit(Xtr, ytr)
    p = model.predict_proba(Xte)[:, 1]
    prec, rec, thr = precision_recall_curve(yte, p)
    at90 = prec[:-1][rec[:-1] >= 0.90].max() if (rec[:-1] >= 0.90).any() else float("nan")
    flagged = p >= 0.5
    per = pd.Series(flagged[yte.to_numpy() == 1]).groupby(marking[yte == 1].to_numpy()).mean()
    print(f"{name:12s} PR-AUC={average_precision_score(yte, p):.3f}  precision@recall>=0.90={at90:.3f}  "
          f"@0.5: precision={yte[flagged].mean():.3f} recall={flagged[yte == 1].mean():.3f}")
    print("   recall by marking @0.5:", {f"M{k}": round(v, 2) for k, v in per.items()})


Xa, XLa, La = features("A")
Xb, XLb, Lb = features("B")
print(f"train A: {len(Xa)} candidates ({int(La.label.sum())} anomalies); test B: {len(Xb)} ({int(Lb.label.sum())})")
print(f"JET-only baseline precision on B = {Lb.label.mean():.3f} at recall 1.0 (within candidates)")
for name, (Xtr, Xte) in {"entry": (Xa, Xb), "entry+links": (XLa, XLb)}.items():
    report(name, HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0),
           Xtr, La.label, Xte, Lb.label, Lb.marking)

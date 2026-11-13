"""Side-by-side metrics for probe runs on the same ledger (report tables: headline with CIs, recall by
marking, per-JET-rule lift, risk types of misses/false positives, paired agreement).

  python3.9 analysis/compare_probes.py --ledger B gpt=runs/B_v2_medium.jsonl gemini=runs/gemini/B_v2_medium.jsonl
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RULES = ["J1_high_amount", "J2_high_cash", "J3_delayed_10_29d", "J3_very_delayed_gt29d", "J4_non_working_hours", "J4_weekend"]


def wilson(k, n, z=1.96):
    p = k / n
    c, h = (p + z * z / (2 * n)) / (1 + z * z / n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def load(path, labels):
    rs = [json.loads(l) for l in (ROOT / path).read_text().splitlines()]
    return pd.DataFrame({"entry_id": [r["entry_id"] for r in rs],
                         "flag": [r["finding"]["verdict"] == "audit_exception" for r in rs],
                         "risk": [r["finding"]["risk_type"] for r in rs],
                         "conf": [r["finding"]["confidence"] for r in rs]}).join(labels, on="entry_id").set_index("entry_id")


def main(a):
    labels = pd.read_parquet(ROOT / "data/heldout" / a.ledger / "labels.parquet").set_index("entry_id")
    cand = labels[labels["is_jet_candidate"]]
    rules = pd.read_parquet(ROOT / "data/cases" / a.ledger / "candidates.parquet").set_index("entry_id")["jet_rules"]
    runs = {k: load(v, labels[["label", "marking"]]) for k, v in (s.split("=", 1) for s in a.runs)}
    common = sorted(set.intersection(*(set(df.index) for df in runs.values())))
    runs = {k: df.loc[common] for k, df in runs.items()}
    any_df = next(iter(runs.values()))
    n_anom, n_norm = (any_df["label"] == 1).sum(), (any_df["label"] == 0).sum()
    w_anom, w_norm = (cand["label"] == 1).sum() / n_anom, (cand["label"] == 0).sum() / n_norm
    print(f"common cases={len(common)} (anomalies {n_anom}, normals {n_norm}); normal weight {w_norm:.2f}")
    rng = np.random.default_rng(0)

    def prec(tp, fp):
        return tp * w_anom / (tp * w_anom + fp * w_norm) if tp + fp else float("nan")

    print("\n== headline")
    for k, df in runs.items():
        an, no = df[df["label"] == 1]["flag"].values, df[df["label"] == 0]["flag"].values
        tp, fp = an.sum(), no.sum()
        boot = [prec(rng.choice(an, len(an)).sum(), rng.choice(no, len(no)).sum()) for _ in range(2000)]
        print(f"{k:8s} recall={tp / n_anom:.3f} [{wilson(tp, n_anom)[0]:.2f},{wilson(tp, n_anom)[1]:.2f}]  "
              f"recall850={tp / 850:.3f}  FPR={fp / n_norm:.3f} [{wilson(fp, n_norm)[0]:.2f},{wilson(fp, n_norm)[1]:.2f}]  "
              f"prec={prec(tp, fp):.3f} [{np.nanpercentile(boot, 2.5):.3f},{np.nanpercentile(boot, 97.5):.3f}]  "
              f"review/1k={1000 * (tp * w_anom + fp * w_norm) / len(cand):.0f}  TP={tp} FP={fp}")

    print("\n== recall by marking")
    print(pd.DataFrame({k: df[df["label"] == 1].groupby("marking")["flag"].mean() for k, df in runs.items()}
                       ).assign(n=any_df[any_df["label"] == 1].groupby("marking").size()).round(2).to_string())

    print("\n== within-rule discrimination (population and base precision over all candidates)")
    hit = {r: set(rules[rules.apply(lambda x: r in x)].index) for r in RULES}
    for r in RULES:
        pop = cand.loc[cand.index.isin(hit[r])]
        base = pop["label"].mean()
        row = f"{r:24s} pop={len(pop):6d} base={base:.3f}"
        for k, df in runs.items():
            d = df[df.index.isin(hit[r])]
            an, no = d[d["label"] == 1]["flag"], d[d["label"] == 0]["flag"]
            # weight each stratum back to this rule's own candidate population
            wa, wn = (pop["label"] == 1).sum() / len(an), (pop["label"] == 0).sum() / len(no)
            p = an.sum() * wa / (an.sum() * wa + no.sum() * wn)
            row += f" | {k}: R={an.mean():.2f} FPR={no.mean():.2f} P={p:.3f} lift={p / base:.1f}x"
        print(row)

    print("\n== risk_type of misses (M2/M3/M6), confidence, false-positive risk types")
    for k, df in runs.items():
        an = df[df["label"] == 1]
        for m in (2, 3, 6):
            d = an[an["marking"] == m]
            print(f"{k:8s} M{m}: missed {(~d['flag']).sum()}/{len(d)}; misses labelled none: {((~d['flag']) & (d['risk'] == 'none')).sum()}")
        print(f"{k:8s} mean confidence misses={an[~an['flag']]['conf'].mean():.2f} hits={an[an['flag']]['conf'].mean():.2f}")
        print(f"{k:8s} FP risk types: {df[(df['label'] == 0) & df['flag']]['risk'].value_counts().to_dict()}")
        print(f"{k:8s} TP risk types by marking: " + "; ".join(
            f"M{m} {g['risk'].value_counts().to_dict()}" for m, g in an[an["flag"]].groupby("marking")))

    if len(runs) == 2:
        (ka, da), (kb, db) = runs.items()
        print(f"\n== paired agreement {ka} vs {kb}")
        for lab, name in ((1, "anomalies"), (0, "normals")):
            x, y = da[da["label"] == lab]["flag"], db[db["label"] == lab]["flag"]
            b, c = (x & ~y).sum(), (~x & y).sum()
            chi = (abs(b - c) - 1) ** 2 / (b + c) if b + c else 0.0
            print(f"{name}: agree={(x == y).mean():.3f}  only {ka}={b}  only {kb}={c}  both={(x & y).sum()}  McNemar chi2={chi:.1f}")
        tp_or = (da["flag"] | db["flag"])[da["label"] == 1].sum()
        fp_or = (da["flag"] | db["flag"])[da["label"] == 0].sum()
        print(f"union (flag if either): recall={tp_or / n_anom:.3f} FPR={fp_or / n_norm:.3f} prec={prec(tp_or, fp_or):.3f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ledger", default="B")
    p.add_argument("runs", nargs="+", help="name=path.jsonl")
    main(p.parse_args())

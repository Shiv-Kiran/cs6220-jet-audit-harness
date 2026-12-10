"""Compare multiple policy checkpoints on a held-out ledger (B or D).

Computes natural-prevalence weighted ROC-AUC, AP, recall@56, and recall@193 for every policy,
plus paired 2,000-resample 95% bootstrap confidence intervals for each policy against each
--ref policy on the exact same case set.

Usage:
    python eval/compare_heldout.py data/rl_jsonl/eval_B.jsonl \
        --policy muon_fast_v50=eval_out/muon_fast_v50/eval_B.jsonl \
        --policy muon_slow_v125=eval_out/muon_slow_v125/eval_B.jsonl \
        --policy adamw_v50=eval_out/adamw_v50/eval_B.jsonl \
        --policy base=eval_out/base/eval_B.jsonl \
        --ref base \
        [--out eval_out/heldout_B_comparison.json]
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval import score_eval as se  # noqa: E402
from eval.metrics import weighted_roc_auc  # noqa: E402
from reward import reward  # noqa: E402


def policy_scores(rows, path):
    per = defaultdict(list)
    with open(path) as f:
        for s in map(json.loads, f):
            lab = rows[s["case_id"]]["label"]
            sc = reward.score(s["text"], lab["evidence"], lab["y"])
            if sc.format_ok:
                per[s["case_id"]].append(sc.p)
    return per


def metrics(y, w, s):
    out = {"roc": weighted_roc_auc(y, s, sample_weight=w), "ap": se.ap(y, w, s)}
    for name, rate in se.RATES.items():
        out[name] = se.at_rate(y, w, s, rate)[1]
    return out


def metrics_light(y, w, s):
    return {"ap": se.ap(y, w, s), **{k: se.at_rate(y, w, s, r)[1] for k, r in se.RATES.items()}}


def bootstrap(y, w, mine, theirs, n=2000):
    rng = np.random.default_rng(0)
    keys = ["recall_at_56", "recall_at_193", "ap"]
    deltas = {k: [] for k in keys}
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].sum() == 0:
            continue
        a, b = metrics_light(y[idx], w[idx], mine[idx]), metrics_light(y[idx], w[idx], theirs[idx])
        for k in keys:
            deltas[k].append(a[k] - b[k])
    return {k: (float(np.mean(v)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in deltas.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prompts")
    ap.add_argument("--policy", action="append", required=True, help="NAME=SAMPLES.jsonl")
    ap.add_argument("--ref", action="append", default=[], help="Reference policy NAME for paired bootstrap deltas")
    ap.add_argument("--out", help="Optional path to save comparison JSON")
    args = ap.parse_args()

    with open(args.prompts) as f:
        rows = {r["case_id"]: r for r in map(json.loads, f)}
    ids = list(rows)
    y = np.array([rows[c]["label"]["y"] for c in ids])
    w = np.array([rows[c]["weight"] for c in ids], float)
    base_rate = float((w * y).sum() / w.sum())

    pol = {}
    for spec in args.policy:
        name, path = spec.split("=", 1)
        per = policy_scores(rows, path)
        pol[name] = np.array([np.mean(per[c]) if per[c] else base_rate for c in ids])

    report = {"cases": len(ids), "anomalies": int(y.sum()), "policies": {}, "vs": {}}
    for n, s in pol.items():
        report["policies"][n] = metrics(y, w, s)
    for ref_name in args.ref:
        if ref_name not in pol:
            raise SystemExit(f"Unknown --ref policy: {ref_name} (available: {list(pol)})")
        ref_scores = pol[ref_name]
        for n, s in pol.items():
            if n == ref_name or y.sum() == 0:
                continue
            report["vs"][f"{n} - {ref_name}"] = {
                "cases": len(ids),
                "delta_mean_ci": bootstrap(y, w, s, ref_scores),
            }

    fmt = lambda d: " ".join(f"{k}={v:.3f}" for k, v in d.items() if k != "cases")
    print(f"{args.prompts}: {len(ids)} cases, {int(y.sum())} anomalies")
    for n, m_ in report["policies"].items():
        print(f"  policy {n:22s} {fmt(m_)}")
    for k, v in report["vs"].items():
        ci = "  ".join(f"{m}: {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]" for m, d in v["delta_mean_ci"].items())
        print(f"  {k} ({v['cases']} cases)  {ci}")

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

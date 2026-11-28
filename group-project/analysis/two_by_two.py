"""The 2x2 of {base, RL} x {H0, Hk}: each cell's metrics and the contrasts between cells.

All four runs must cover the same cases of one ledger. Each bootstrap resample draws one set of
case indices and scores all four runs on it, so every contrast is paired across all four cells.
H0 is v0; Hk is each model's harness after the critic loop (it can be v0 if nothing passed).
Ledger D is the E7 test set and is read only with FINAL=1.

  python3 analysis/two_by_two.py --ledger B \\
      --base-h0 runs/Qwen_Qwen3-30B-A3B_B_v0_full_w16.jsonl --base-hk runs/<base Hk on B>.jsonl \\
      --rl-h0 runs/bds-2026-group12_qwen3-30b-a3b-audit-triage-rl_B_v0_full_w16.jsonl --rl-hk runs/<RL Hk on B>.jsonl \\
      --out reports/two_by_two_B.json
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from compare_ab import METRICS, scores
from ranking import labels_for, pool_counts, summarize

CELLS = ("base_h0", "base_hk", "rl_h0", "rl_hk")


def contrasts(m):
    """m: cell name -> {metric: value}. Returns contrast name -> {metric: value}.

    rl@H0, rl@Hk   what RL training adds under a fixed harness
    hk@base, hk@rl what the evolved harness adds for a fixed model
    interaction    (rl_hk - rl_h0) - (base_hk - base_h0): negative = the harness helps RL less than base
    rl-vs-hk       rl_h0 - base_hk: training the model vs evolving the harness, each starting from base v0
    """
    pairs = {"rl@H0": ("rl_h0", "base_h0"), "rl@Hk": ("rl_hk", "base_hk"),
             "hk@base": ("base_hk", "base_h0"), "hk@rl": ("rl_hk", "rl_h0"),
             "rl-vs-hk": ("rl_h0", "base_hk")}
    out = {name: {k: m[a][k] - m[b][k] for k in METRICS} for name, (a, b) in pairs.items()}
    out["interaction"] = {k: out["hk@rl"][k] - out["hk@base"][k] for k in METRICS}
    return out


def bootstrap(runs, y, marking, pool, resamples=2000, seed=6220):
    point_cells = {c: summarize(y, s, marking, pool) for c, s in runs.items()}
    point = contrasts(point_cells)
    rng = np.random.default_rng(seed)
    draws = {name: {m: [] for m in METRICS} for name in point}
    n = len(y)
    for _ in range(resamples):
        idx = rng.integers(0, n, n)
        if y[idx].min() == y[idx].max():
            continue
        cells = {c: summarize(y[idx], s[idx], marking[idx], pool) for c, s in runs.items()}
        for name, values in contrasts(cells).items():
            for m in METRICS:
                draws[name][m].append(values[m])
    out = {name: {m: {"point": point[name][m], "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]}
                  for m, v in per.items()} for name, per in draws.items()}
    return {"cells": point_cells, "contrasts": out, "resamples": len(draws[next(iter(draws))][METRICS[0]]),
            "seed": seed}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ledger", required=True, choices=["B", "C", "D"])
    for cell in CELLS:
        parser.add_argument("--" + cell.replace("_", "-"), required=True, dest=cell)
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=6220)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    if args.ledger == "D" and os.environ.get("FINAL") != "1":
        raise SystemExit("ledger D is the E7 test set; set FINAL=1 only once every harness is frozen")
    raw = {cell: scores(ROOT / getattr(args, cell)) for cell in CELLS}
    ids = sorted(raw["base_h0"])
    for cell, s in raw.items():
        if set(s) != set(ids):
            raise SystemExit(f"{cell} covers different cases from base_h0; the 2x2 needs the same cases in every cell")
    if {i.split("-")[1] for i in ids} != {args.ledger}:
        raise SystemExit(f"runs are not all on ledger {args.ledger}")
    y, marking = labels_for(args.ledger, ids)
    runs = {cell: np.array([raw[cell][i] for i in ids]) for cell in CELLS}
    result = bootstrap(runs, y, marking, pool_counts(args.ledger), args.resamples, args.seed)
    result.update(ledger=args.ledger, runs={cell: getattr(args, cell) for cell in CELLS})
    print(f"{'cell':8s} " + " ".join(f"{m:>10s}" for m in METRICS))
    for cell, values in result["cells"].items():
        print(f"{cell:8s} " + " ".join(f"{values[m]:10.3f}" for m in METRICS))
    for name, per in result["contrasts"].items():
        print(f"{name}: " + "  ".join(f"{m} {d['point']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]"
                                      for m, d in per.items()))
    if args.out:
        path = ROOT / args.out
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()

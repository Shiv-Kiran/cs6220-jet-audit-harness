"""Ledger A development set for choosing zero-shot prompts: A's sample_main (all 798 candidate anomalies plus 1,200
normals), dossiers from the A export, stratum weights back to A's candidate pool (as eval_B_labels.jsonl for B).
Writes sft_dev/eval_A.jsonl and sft_dev/eval_A_labels.jsonl (eval_verdict.py --eval eval_A).
  python3.9 agent/build_dev_A.py
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "sft_dev"
OUT.mkdir(exist_ok=True)
sample = pd.read_parquet(ROOT / "data/cases/A/sample_main.parquet").sort_values("case_order")
labels = pd.read_parquet(ROOT / "data/heldout/A/labels.parquet").set_index("entry_id")
cand = labels[labels.is_jet_candidate]
rows = {json.loads(l)["entry_id"]: l.rstrip("\n") for l in open(ROOT / "sft/train_A_full.jsonl")}
y = labels.loc[sample.entry_id, "label"]
weight = {1: (cand.label == 1).sum() / (y == 1).sum(), 0: (cand.label == 0).sum() / (y == 0).sum()}
with open(OUT / "eval_A.jsonl", "w") as f, open(OUT / "eval_A_labels.jsonl", "w") as g:
    for e in sample.entry_id:
        r = labels.loc[e]
        f.write(rows[e] + "\n")
        g.write(json.dumps({"entry_id": e, "label": int(r.label), "marking": int(r.marking),
                            "stratum": "anomaly" if r.label else "normal", "weight": float(weight[int(r.label)])}) + "\n")
print(f"{len(sample)} cases, {int(y.sum())} anomalies, weights {weight}")

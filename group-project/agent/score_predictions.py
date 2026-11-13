"""Score model generations on sft/eval_B.jsonl with the probe's metrics.

Input: JSONL with {"entry_id": ..., "output": "<generated text>"} per eval case (any order;
missing or unparseable outputs count as false_alarm and are reported).
  python3.9 agent/score_predictions.py predictions.jsonl
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

labels = pd.read_json(ROOT / "sft/eval_B_labels.jsonl", lines=True).set_index("entry_id")
cand = pd.read_parquet(ROOT / "data/heldout/B/labels.parquet").query("is_jet_candidate")
preds = pd.read_json(sys.argv[1], lines=True).set_index("entry_id")["output"].reindex(labels.index)
verdict = preds.fillna("").map(lambda t: (re.search(r'"verdict"\s*:\s*"(\w+)"', t) or [None, None])[1])
labels["flag"] = verdict.eq("audit_exception")

anom, norm = labels["label"] == 1, labels["label"] == 0
w_anom, w_norm = (cand["label"] == 1).sum() / anom.sum(), (cand["label"] == 0).sum() / norm.sum()
tp, fp = (labels["flag"] & anom).sum(), (labels["flag"] & norm).sum()
print(f"cases={len(labels)} unparseable={int(verdict.isna().sum())}")
print(f"within-candidate recall={tp / anom.sum():.3f}  natural-prevalence precision="
      f"{tp * w_anom / max(tp * w_anom + fp * w_norm, 1e-9):.3f}  false-positive rate={fp / norm.sum():.3f}  "
      f"review per 1,000 candidates={1000 * (tp * w_anom + fp * w_norm) / len(cand):.0f}")
print("recall by marking:", labels[anom].groupby("marking")["flag"].mean().round(2).to_dict())

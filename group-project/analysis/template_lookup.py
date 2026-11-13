"""Template-lookup baseline: how much of eval_B a model can get by remembering ledger A's labels.

Scores each B case by the anomaly rate of the A training cases with the same template key (user, line
accounts, JET rules, or a coarser/finer key), falling back to A's prior. No model, no evidence beyond the case
header. Same metrics as sft_cluster/eval_verdict.py (ROC-AUC, natural-prevalence AP, 0.5-threshold recall /
FPR / precision, recall by marking).
  python3.9 analysis/template_lookup.py
"""
import collections
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

SFT = Path(__file__).resolve().parents[1] / "sft"


def load(name):
    for line in open(SFT / name):
        r = json.loads(line)
        yield r, json.loads(r["instruction"].split("Evidence:\n", 1)[1].rsplit("\nGive your finding.", 1)[0])


A, B = list(load("train_A_full.jsonl")), list(load("eval_B.jsonl"))
lab = {r["entry_id"]: r for r in map(json.loads, open(SFT / "eval_B_labels.jsonl"))}
y = np.array([lab[r["entry_id"]]["label"] for r, _ in B])
w = np.array([lab[r["entry_id"]]["weight"] for r, _ in B])
marking = np.array([lab[r["entry_id"]]["marking"] for r, _ in B])


def ap(s):
    o = np.lexsort((np.random.RandomState(0).rand(len(s)), -s))  # random order within ties
    yy, ww = y[o], w[o]
    tp, fp = np.cumsum(ww * yy), np.cumsum(ww * (1 - yy))
    return float((tp / (tp + fp) * ww * yy).sum() / (ww * yy).sum())


def roc(s):
    rk, p = rankdata(s), y == 1
    return (rk[p].sum() - p.sum() * (p.sum() + 1) / 2) / (p.sum() * (~p).sum())


def accounts(ev):
    return json.dumps(sorted({line[0] for line in ev["case"]["lines"]}))


KEYS = {
    "user+lines+rules": lambda ev: (ev["case"]["user"], json.dumps(ev["case"]["lines"]), json.dumps(sorted(ev["jet_rules"]))),
    "user+lines": lambda ev: (ev["case"]["user"], json.dumps(ev["case"]["lines"])),
    "user+accounts+rules": lambda ev: (ev["case"]["user"], accounts(ev), json.dumps(sorted(ev["jet_rules"]))),
    "user+accounts": lambda ev: (ev["case"]["user"], accounts(ev)),
}
exact = {r["instruction"] for r, _ in A}
print(f"A {len(A)} cases, B {len(B)}; B prompts also in A: {sum(r['instruction'] in exact for r, _ in B)}")
prior = np.mean([json.loads(r["output"])["verdict"] == "audit_exception" for r, _ in A])
for name, key in KEYS.items():
    table = collections.defaultdict(list)
    for r, ev in A:
        table[key(ev)].append(json.loads(r["output"])["verdict"] == "audit_exception")
    s = np.array([np.mean(table[key(ev)]) if key(ev) in table else prior for _, ev in B])
    coverage = np.mean([key(ev) in table for _, ev in B])
    flag = s >= 0.5
    tp, fp = (w * (flag & (y == 1))).sum(), (w * (flag & (y == 0))).sum()
    by_marking = " ".join(f"M{m} {flag[(y == 1) & (marking == m)].mean():.2f}" for m in sorted(set(marking[y == 1])))
    print(f"{name:20s} coverage {coverage:.2f}  ROC {roc(s):.3f}  AP {ap(s):.3f}  @0.5 recall {flag[y == 1].mean():.3f} "
          f"FPR {flag[y == 0].mean():.4f} precision {tp / (tp + fp):.3f} | {by_marking}")

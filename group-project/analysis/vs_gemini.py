"""Systems vs gemini-3.8-flash on all 2,002 ledger B cases (the clean test for models that never trained on labels).

Primary: recall at Gemini's own review rate (its weighted flag rate); secondary: AP at natural prevalence. Paired
bootstrap over cases (2,000 resamples) gives the mean and 95% CI of (system - Gemini); a win needs the CI above 0.
API models score P(exception) = confidence for an exception verdict, 1 - confidence otherwise.
  python3.9 analysis/vs_gemini.py NAME=EVAL_JSON [NAME=EVAL_JSON ...]
EVAL_JSON is an eval_verdict.py output on eval_B.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
lab = {r["entry_id"]: r for r in map(json.loads, open(ROOT / "sft/eval_B_labels.jsonl"))}
ids = list(lab)
y = np.array([lab[i]["label"] for i in ids])
w = np.array([lab[i]["weight"] for i in ids])


def probe(path):
    out = {}
    for line in open(path):
        r = json.loads(line)
        f = r["finding"]
        c = float(f.get("confidence", 1.0))
        out[r["entry_id"]] = c if f["verdict"] == "audit_exception" else 1 - c
    return out


def order(s):
    return np.lexsort((np.random.RandomState(0).rand(len(s)), -s))  # random order within ties


def ap(y, w, s):
    o = order(s)
    tp, fp = np.cumsum((w * y)[o]), np.cumsum((w * (1 - y))[o])
    return float((tp / (tp + fp) * (w * y)[o]).sum() / (w * y).sum())


def at_rate(y, w, s, rate):
    o = order(s)
    n = np.searchsorted(np.cumsum(w[o]), rate * w.sum()) + 1
    return y[o[:n]].sum() / y.sum(), (w * y)[o[:n]].sum() / w[o[:n]].sum()


gem_run = [json.loads(l) for l in open(ROOT / "runs/gemini/B_v2_medium.jsonl")]
gem_flag = {r["entry_id"]: r["finding"]["verdict"] == "audit_exception" for r in gem_run}
gf = np.array([gem_flag[i] for i in ids])
systems = {"gemini-3.8-flash": probe(ROOT / "runs/gemini/B_v2_medium.jsonl"),
           "gpt-6.1-sol": probe(ROOT / "runs/B_v2_medium.jsonl")}
for arg in sys.argv[1:]:
    name, path = arg.split("=", 1)
    systems[name] = json.load(open(path))["scores"]
scores = {n: np.array([sc[i] for i in ids]) for n, sc in systems.items()}
rate = (w * gf).sum() / w.sum()
print(f"all B: {len(ids)} cases, {y.sum()} anomalies; Gemini flags {1000 * rate:.0f} per 1k candidates")
for n, s in scores.items():
    p = y == 1
    roc = (rankdata(s)[p].sum() - p.sum() * (p.sum() + 1) / 2) / (p.sum() * (~p).sum())
    r, pr = at_rate(y, w, s, rate)
    print(f"  {n:34s} ROC {roc:.3f}  AP {ap(y, w, s):.3f}  at Gemini's rate: recall {r:.3f} precision {pr:.3f}")
rng = np.random.RandomState(1)
draws = [rng.randint(0, len(ids), len(ids)) for _ in range(2000)]
g = scores["gemini-3.8-flash"]
for n, s in scores.items():
    if n == "gemini-3.8-flash":
        continue
    d_rec, d_ap = [], []
    for k in draws:
        yy, ww = y[k], w[k]
        rt = (ww * gf[k]).sum() / ww.sum()
        d_rec.append(at_rate(yy, ww, s[k], rt)[0] - gf[k][yy == 1].mean())
        d_ap.append(ap(yy, ww, s[k]) - ap(yy, ww, g[k]))
    q = lambda d: f"{np.mean(d):+.3f} [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}]"
    print(f"  vs Gemini {n:24s} recall at Gemini's rate {q(d_rec)}   AP {q(d_ap)}")

"""Leave-one-user-out comparison: every system scored on the same held-out-user ledger B cases.

Folds from agent/split_louo.py (Fred, Max, David). Systems:
  lookup       A labels (minus the held-out user) averaged per (accounts, JET rules) template; no model
  base         Qwen3-30B-A3B zero-shot (eval_verdict.py scores of the base model)
  in-dist      round-1 SFT on all of A, so it saw the held-out user (adam lr 2e-5 / muon 4e-4, step 507)
  louo         SFT with the user held out (adam-louo-<U> / muon-louo-<U>, final step), one model per fold
  gpt, gemini  the probes' B runs (P(exception) = confidence for an exception verdict, 1 - confidence otherwise)
Metrics as eval_verdict.py: ROC-AUC, AP at natural prevalence (stratum weights), recall / FPR / precision at the
0.5 threshold (the verdict for the API models), recall by marking. "pooled" concatenates the three folds' cases.
  python3.9 analysis/louo_eval.py EVAL_DIR
EVAL_DIR holds the *.eval.json files (base, in-dist and louo ones, any steps; the last step of each louo arm is used).
"""
import collections
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
FOLDS = ("Fred", "Max", "David")
EVALS = Path(sys.argv[1])


def evidence(r):
    return json.loads(r["instruction"].split("Evidence:\n", 1)[1].rsplit("\nGive your finding.", 1)[0])


def template(ev):
    return json.dumps(sorted({line[0] for line in ev["case"]["lines"]})), json.dumps(sorted(ev["jet_rules"]))


def probe_scores(path):
    out = {}
    for line in open(path):
        r = json.loads(line)
        f = r["finding"]
        c = float(f.get("confidence", 1.0))
        out[r["entry_id"]] = (c if f["verdict"] == "audit_exception" else 1 - c, f["verdict"] == "audit_exception")
    return out


def eval_scores(path):
    return {k: (v, v >= 0.5) for k, v in json.load(open(path))["scores"].items()}


def last_step(arm):
    files = glob.glob(str(EVALS / f"{arm}-step-*.eval.json"))
    return max(files, key=lambda f: int(re.search(r"step-(\d+)", f).group(1))) if files else None


cases = {}  # entry_id -> (fold, label, weight, marking)
lookups = {}
for u in FOLDS:
    d = ROOT / "sft_louo" / u
    for line in open(d / "eval_B_labels.jsonl"):
        r = json.loads(line)
        cases[r["entry_id"]] = (u, r["label"], r["weight"], r["marking"])
    table = collections.defaultdict(list)
    for line in open(d / "train.jsonl"):
        r = json.loads(line)
        table[template(evidence(r))].append(json.loads(r["output"])["verdict"] == "audit_exception")
    prior = np.mean([v for vs in table.values() for v in vs])
    for line in open(d / "eval_B.jsonl"):
        r = json.loads(line)
        t = template(evidence(r))
        s = float(np.mean(table[t])) if t in table else prior
        lookups[r["entry_id"]] = (s, s >= 0.5)

systems = {"lookup (accounts+rules)": lookups}
if (EVALS / "base.eval.json").exists():
    systems["base Qwen3-30B-A3B, zero-shot"] = eval_scores(EVALS / "base.eval.json")
for name, f in (("in-dist SFT adam 2e-5 (saw user)", "adam-lr2.0e-05-step-507"),
                ("in-dist SFT muon 4e-4 (saw user)", "muon-mlr4.0e-04-step-507")):
    if (EVALS / f"{f}.eval.json").exists():
        systems[name] = eval_scores(EVALS / f"{f}.eval.json")
for opt in ("adam", "muon"):
    merged = {}
    for u in FOLDS:
        f = last_step(f"{opt}-louo-{u}")
        if f:
            merged.update(eval_scores(f))
    if merged:
        systems[f"LOUO SFT {opt} (user held out)"] = merged
systems["gpt-6.1-sol v2-medium"] = probe_scores(ROOT / "runs/B_v2_medium.jsonl")
systems["gemini-3.8-flash v2-medium"] = probe_scores(ROOT / "runs/gemini/B_v2_medium.jsonl")


def metrics(ids, sc):
    ids = [i for i in ids if i in sc]
    if not ids:
        return "(no cases: this fold has not finished)"
    y = np.array([cases[i][1] for i in ids])
    w = np.array([cases[i][2] for i in ids])
    mk = np.array([cases[i][3] for i in ids])
    s = np.array([sc[i][0] for i in ids])
    flag = np.array([sc[i][1] for i in ids])
    p = y == 1
    roc = (rankdata(s)[p].sum() - p.sum() * (p.sum() + 1) / 2) / (p.sum() * (~p).sum())
    o = np.lexsort((np.random.RandomState(0).rand(len(s)), -s))
    tp, fp = np.cumsum((w * y)[o]), np.cumsum((w * (1 - y))[o])
    ap = float((tp / (tp + fp) * (w * y)[o]).sum() / (w * y).sum())
    tpw, fpw = (w * (flag & p)).sum(), (w * (flag & ~p)).sum()
    by_m = " ".join(f"M{m} {flag[p & (mk == m)].mean():.2f}" for m in sorted(set(mk[p])) if (p & (mk == m)).sum() >= 5)
    return (f"n {len(ids):4d} ({p.sum():3d} anom)  ROC {roc:.3f}  AP {ap:.3f}  recall {flag[p].mean():.3f}  "
            f"FPR {flag[~p].mean():.3f}  prec {tpw / (tpw + fpw) if tpw + fpw else float('nan'):.3f} | {by_m}")


def at_budget(ids, sc, rate):
    """Flag the highest-scored cases until `rate` of the (weighted) candidates are flagged: recall and precision."""
    y = np.array([cases[i][1] for i in ids])
    w = np.array([cases[i][2] for i in ids])
    o = np.lexsort((np.random.RandomState(0).rand(len(ids)), -np.array([sc[i][0] for i in ids])))
    n = np.searchsorted(np.cumsum(w[o]), rate * w.sum()) + 1
    f = np.zeros(len(ids), bool)
    f[o[:n]] = True
    return f[y == 1].mean(), (w * (f & (y == 1))).sum() / (w * f).sum()


def ap_of(y, w, s):
    o = np.lexsort((np.random.RandomState(0).rand(len(s)), -s))
    tp, fp = np.cumsum((w * y)[o]), np.cumsum((w * (1 - y))[o])
    return float((tp / (tp + fp) * (w * y)[o]).sum() / (w * y).sum())


def recall_at(y, w, s, rate):
    o = np.lexsort((np.random.RandomState(0).rand(len(s)), -s))
    n = np.searchsorted(np.cumsum(w[o]), rate * w.sum()) + 1
    return y[o[:n]].sum() / y.sum()


def vs_gemini(ids, sc, n_boot=2000):
    """Differences to Gemini in recall at Gemini's own review rate (primary) and AP (secondary)."""
    y = np.array([cases[i][1] for i in ids])
    w = np.array([cases[i][2] for i in ids])
    s = np.array([sc[i][0] for i in ids])
    gs = np.array([gemini[i][0] for i in ids])
    gf = np.array([gemini[i][1] for i in ids])
    rng = np.random.RandomState(1)
    d_rec, d_ap = [], []
    for _ in range(n_boot):
        k = rng.randint(0, len(ids), len(ids))
        yy, ww = y[k], w[k]
        rate = (ww * gf[k]).sum() / ww.sum()
        d_rec.append(recall_at(yy, ww, s[k], rate) - gf[k][yy == 1].mean())
        d_ap.append(ap_of(yy, ww, s[k]) - ap_of(yy, ww, gs[k]))
    q = lambda d: f"{np.mean(d):+.3f} [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}]"
    return f"recall@Gemini budget {q(d_rec)}   AP {q(d_ap)}"


gemini = systems["gemini-3.8-flash v2-medium"]
for fold in FOLDS + ("pooled",):
    ids = [i for i, c in cases.items() if fold == "pooled" or c[0] == fold]
    print(f"== {fold} held out" if fold != "pooled" else "== pooled over the three folds")
    for name, sc in systems.items():
        print(f"  {name:34s} {metrics(ids, sc)}")
    paired = [i for i in ids if i in gemini]
    w = np.array([cases[i][2] for i in paired])
    rate = (w * np.array([gemini[i][1] for i in paired])).sum() / w.sum()
    print(f"  -- paired with Gemini ({len(paired)} cases); at Gemini's review rate ({1000 * rate:.0f} per 1k candidates):")
    for name, sc in systems.items():
        if all(i in sc for i in paired):
            rec, prec = at_budget(paired, sc, rate)
            print(f"  {name:34s} {metrics(paired, sc)[:62]}  @Gemini budget: recall {rec:.3f} prec {prec:.3f}")
    if fold == "pooled":  # the pre-registered criterion: paired bootstrap of (system - Gemini) over these cases
        print("  -- vs Gemini, paired bootstrap (2,000 resamples of the cases), mean and 95% CI:")
        for name, sc in systems.items():
            covered = [i for i in paired if i in sc]
            if name != "gemini-3.8-flash v2-medium" and covered:
                folds = sorted({cases[i][0] for i in covered})
                tag = "" if len(covered) == len(paired) else f" (only {'/'.join(folds)}: {len(covered)} cases)"
                print(f"  {name:34s} {vs_gemini(covered, sc)}{tag}")

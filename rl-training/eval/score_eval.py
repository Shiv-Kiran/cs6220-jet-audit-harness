"""Score sampled answers on eval_dev.jsonl, eval_B.jsonl, or eval_D.jsonl.

Each completion is scored with reward/reward.py. A case's ranking score is the mean p_exception
over its parsed samples (cases with zero parsed samples receive the weighted base rate).
Metrics are weighted back to natural candidate prevalence using each row's `weight`:
  - ROC-AUC, Average Precision (AP), recall@56/1k, recall@193/1k
  - recall@56/1k by anomaly marking (M1-M8)
  - mean reward, parse rate, untraceable claim rate, truncation rate, per-ledger AP

Protocol: select checkpoints strictly on eval_dev.jsonl; score eval_B.jsonl and eval_D.jsonl
once on dev-selected checkpoints only.

Usage:
    python eval/score_eval.py PROMPTS.jsonl SAMPLES.jsonl [--out SUMMARY.json]
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval.metrics import weighted_roc_auc  # noqa: E402
from reward import reward  # noqa: E402

RATES = {"recall_at_56": 0.056, "recall_at_193": 0.193}


def order(scores):
    """Descending score order with deterministic random tie-breaking."""
    return np.lexsort((np.random.RandomState(0).rand(len(scores)), -scores))


def ap(y, w, s):
    o = order(s)
    tp = np.cumsum((w * y)[o])
    fp = np.cumsum((w * (1 - y))[o])
    return float((tp / (tp + fp) * (w * y)[o]).sum() / (w * y).sum())


def at_rate(y, w, s, rate):
    """Return (flagged indices, recall) when top-scored cases fill `rate` of weighted candidates."""
    o = order(s)
    n = np.searchsorted(np.cumsum(w[o]), rate * w.sum()) + 1
    return o[:n], float(y[o[:n]].sum() / y.sum())


def metrics(y, w, s, marking):
    out = {"roc": round(weighted_roc_auc(y, s, sample_weight=w), 4), "ap": round(ap(y, w, s), 4)}
    for name, rate in RATES.items():
        flagged, val = at_rate(y, w, s, rate)
        out[name] = round(val, 4)
        if name == "recall_at_56":
            hit = np.zeros(len(y), bool)
            hit[flagged] = True
            out["recall_at_56_by_marking"] = {
                f"M{k}": round(float(hit[(y == 1) & (marking == k)].mean()), 3)
                for k in sorted(set(marking[y == 1]))
            }
    return out


def main():
    ap_ = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap_.add_argument("prompts")
    ap_.add_argument("samples")
    ap_.add_argument("--out", help="Optional path to save summary JSON")
    args = ap_.parse_args()

    with open(args.prompts) as f:
        rows = {r["case_id"]: r for r in map(json.loads, f)}
    per_case, parts = defaultdict(list), defaultdict(int)
    rewards = []
    seen_cases = set()
    with open(args.samples) as f:
        for s in map(json.loads, f):
            cid = s["case_id"]
            seen_cases.add(cid)
            lab = rows[cid]["label"]
            sc = reward.score(s["text"], lab["evidence"], lab["y"])
            rewards.append(sc.reward)
            parts["samples"] += 1
            parts["truncated"] += s.get("finish_reason") == "length"
            if sc.format_ok:
                parts["parsed"] += 1
                parts["untraceable"] += sc.untraceable > 0
                per_case[cid].append(sc.p)

    # Support partial-limit smoke evals cleanly by restricting to evaluated cases when fewer than full prompt file.
    ids = [c for c in rows if c in seen_cases] if len(seen_cases) < len(rows) else list(rows)
    y = np.array([rows[c]["label"]["y"] for c in ids])
    w = np.array([rows[c].get("weight", 1.0) for c in ids], float)
    marking = np.array([rows[c]["label"]["marking"] for c in ids])
    base_rate = float((w * y).sum() / w.sum())
    scores = np.array([np.mean(per_case[c]) if per_case[c] else base_rate for c in ids])

    summary = {
        "cases": len(ids),
        "anomalies": int(y.sum()),
        "samples": parts["samples"],
        "parse_ok": round(parts["parsed"] / max(parts["samples"], 1), 4),
        "untraceable": round(parts["untraceable"] / max(parts["parsed"], 1), 4),
        "truncated": round(parts["truncated"] / max(parts["samples"], 1), 4),
        "cases_without_parsed_sample": int(sum(not per_case[c] for c in ids)),
        "reward_mean": round(float(np.mean(rewards)), 4) if rewards else None,
        "p_anomaly": round(float(scores[y == 1].mean()), 4) if (y == 1).any() else None,
        "p_normal": round(float(scores[y == 0].mean()), 4) if (y == 0).any() else None,
    }
    if len(set(y)) == 2:
        summary.update(metrics(y, w, scores, marking))
        ledgers = sorted({c.split(":")[0] for c in ids})
        if len(ledgers) > 1:
            summary["ap_by_ledger"] = {}
            for L in ledgers:
                m = np.array([c.startswith(L + ":") for c in ids])
                if (y[m] == 1).any() and (y[m] == 0).any():
                    summary["ap_by_ledger"][L] = round(ap(y[m], w[m], scores[m]), 4)

    print(json.dumps(summary, indent=2))
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()

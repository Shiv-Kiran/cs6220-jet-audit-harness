"""Paired bootstrap of two runs on the same cases: metric(B) - metric(A), mean and 95% interval.

Either run can be single-turn (agent/score_single_turn.py: "score" is the mean p_exception) or multi-turn
(agent/probe_openai.py: P(exception) = confidence for an exception verdict, 1 - confidence otherwise, as in
analysis/louo_eval.py). Both runs must cover exactly the same entry ids. Each resample draws cases with
replacement and recomputes the stratum weights, so the anomaly share can move as it would in a new sample.

  python3 analysis/compare_ab.py --a runs/st/Qwen3-30B-A3B_A.jsonl --b runs/st/Qwen3-30B-A3B-RL_A.jsonl \\
      --out reports/ab_A.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from ranking import labels_for, pool_counts, summarize

METRICS = ("recall@56", "recall@193", "ap", "roc_auc")


def scores(path):
    """entry id -> P(exception), from either run format."""
    out = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if "samples" in record:
            out[record["entry_id"]] = record["score"] if record["score"] is not None else 0.0
        else:
            finding = record["finding"]
            c = float(finding.get("confidence", 1.0))
            out[record["entry_id"]] = c if finding["verdict"] == "audit_exception" else 1 - c
    return out


def compare(a, b, y, marking, pool, resamples=2000, seed=6220):
    point = {name: summarize(y, s, marking, pool) for name, s in (("a", a), ("b", b))}
    rng = np.random.default_rng(seed)
    diffs = {m: [] for m in METRICS}
    n = len(y)
    for _ in range(resamples):
        idx = rng.integers(0, n, n)
        if y[idx].min() == y[idx].max():
            continue
        sa, sb = summarize(y[idx], a[idx], marking[idx], pool), summarize(y[idx], b[idx], marking[idx], pool)
        for m in METRICS:
            diffs[m].append(sb[m] - sa[m])
    delta = {m: {"point": point["b"][m] - point["a"][m], "mean": float(np.mean(v)),
                 "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]}
             for m, v in diffs.items()}
    return {"a": point["a"], "b": point["b"], "b_minus_a": delta, "resamples": len(diffs[METRICS[0]]), "seed": seed}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--a", required=True, help="reference run (e.g. the base model)")
    parser.add_argument("--b", required=True, help="compared run (e.g. the RL model)")
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=6220)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    sa, sb = scores(ROOT / args.a), scores(ROOT / args.b)
    if set(sa) != set(sb):
        raise SystemExit(f"runs cover different cases: {len(set(sa) - set(sb))} only in a, "
                         f"{len(set(sb) - set(sa))} only in b; a paired comparison needs the same cases")
    ids = sorted(sa)
    ledgers = {i.split("-")[1] for i in ids}
    if len(ledgers) != 1:
        raise SystemExit(f"runs mix ledgers {sorted(ledgers)}")
    ledger = ledgers.pop()
    y, marking = labels_for(ledger, ids)
    result = compare(np.array([sa[i] for i in ids]), np.array([sb[i] for i in ids]), y, marking,
                     pool_counts(ledger), args.resamples, args.seed)
    result.update(ledger=ledger, a=args.a, b=args.b, a_metrics=result.pop("a"), b_metrics=result.pop("b"))
    for m, d in result["b_minus_a"].items():
        print(f"{m:11s} a={result['a_metrics'][m]:.3f} b={result['b_metrics'][m]:.3f} "
              f"b-a={d['point']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]")
    if args.out:
        path = ROOT / args.out
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()

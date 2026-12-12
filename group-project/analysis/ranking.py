"""Ranking metrics at natural prevalence, shared by agent/score_single_turn.py and analysis/compare_ab.py.

A ledger's sample_main over-samples anomalies (about 40% of the sample, about 3.3% of the JET candidates).
Each stratum is weighted back to the candidate pool, as agent/probe.py score() does: an anomaly counts
N_anom / n_anom, a normal N_norm / n_norm, where N is the candidate pool and n the evaluated cases.

recall_at(k) is recall when the top-scored k of every 1,000 candidates are reviewed (the model card's
recall @56 and @193). Scores tie often (the RL model answers on a 0.1 grid, averaged over 4 samples), so the
tie group that straddles the budget is reviewed in part: each of its cases counts the fraction of the group
that fits. Without that, the order of tied cases would decide the metric.

  python3 analysis/ranking.py     # self-test on made-up scores
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BUDGETS = (56, 193)  # reviews per 1,000 candidates: the GPT and Gemini agents' own flag rates on B


def pool_counts(ledger):
    """(anomalies, normals) among the ledger's JET candidates."""
    labels = pd.read_parquet(ROOT / "data" / "heldout" / ledger / "labels.parquet")
    cand = labels[labels["is_jet_candidate"]]
    return int((cand["label"] == 1).sum()), int((cand["label"] == 0).sum())


def labels_for(ledger, entry_ids):
    """label and marking of each entry id, in order."""
    labels = pd.read_parquet(ROOT / "data" / "heldout" / ledger / "labels.parquet").set_index("entry_id")
    rows = labels.loc[list(entry_ids)]
    return rows["label"].to_numpy(dtype=int), rows["marking"].to_numpy(dtype=int)


def weights(y, pool):
    n_anom, n_norm = int((y == 1).sum()), int((y == 0).sum())
    if n_anom == 0 or n_norm == 0:
        raise ValueError("need both anomalies and normals")
    return np.where(y == 1, pool[0] / n_anom, pool[1] / n_norm)


def _groups(s):
    """Tie groups in descending score order: list of index arrays."""
    order = np.argsort(-s, kind="mergesort")
    values = s[order]
    cuts = np.flatnonzero(np.diff(values) != 0) + 1
    return np.split(order, cuts)


def reviewed(s, w, k):
    """Fraction of each case reviewed when the top k per 1,000 of the weighted pool are reviewed."""
    budget = k / 1000 * w.sum()
    out = np.zeros(len(s))
    used = 0.0
    for group in _groups(s):
        mass = w[group].sum()
        if used + mass <= budget + 1e-9:
            out[group] = 1.0
            used += mass
            continue
        out[group] = max(0.0, budget - used) / mass
        break
    return out


def roc_auc(y, s):
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    for v in np.unique(s):
        tie = s == v
        ranks[tie] = ranks[tie].mean()
    pos = y == 1
    return float((ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum()))


def weighted_ap(y, s, w):
    """Average precision at natural prevalence. A tie group enters at once, with one precision."""
    tp = fp = 0.0
    ap = 0.0
    n_anom = (y == 1).sum()
    for group in _groups(s):
        hits = (y[group] == 1).sum()
        tp += (w[group] * (y[group] == 1)).sum()
        fp += (w[group] * (y[group] == 0)).sum()
        if hits:
            ap += hits / n_anom * tp / (tp + fp)
    return float(ap)


def summarize(y, s, marking, pool, budgets=BUDGETS):
    """ROC, weighted AP, recall at each budget, and recall by marking at the first budget."""
    y, s, marking = np.asarray(y), np.asarray(s, dtype=float), np.asarray(marking)
    w = weights(y, pool)
    out = {"cases": int(len(y)), "anomalies": int((y == 1).sum()), "roc_auc": roc_auc(y, s),
           "ap": weighted_ap(y, s, w)}
    for k in budgets:
        out[f"recall@{k}"] = float(reviewed(s, w, k)[y == 1].mean())
    first = reviewed(s, w, budgets[0])
    out[f"recall@{budgets[0]}_by_marking"] = {
        int(m): round(float(first[(y == 1) & (marking == m)].mean()), 3)
        for m in sorted(set(marking[y == 1].tolist()))}
    return out


def _selftest():
    # 2 anomalies, 4 normals, pool 1 : 99. A perfect ranking reviews the anomalies first.
    y = np.array([1, 1, 0, 0, 0, 0])
    pool = (100, 9900)
    w = weights(y, pool)
    assert np.allclose(w, [50, 50, 2475, 2475, 2475, 2475])
    s = np.array([0.9, 0.8, 0.1, 0.1, 0.1, 0.1])
    assert roc_auc(y, s) == 1.0
    assert abs(weighted_ap(y, s, w) - 1.0) < 1e-12
    # budget 10 per 1,000 = 100 of 10,000: both anomalies fit, recall 1.
    assert reviewed(s, w, 10)[:2].tolist() == [1.0, 1.0]
    # budget 5 per 1,000 = 50: only the top anomaly fits.
    assert reviewed(s, w, 5)[:2].tolist() == [1.0, 0.0]
    # Both anomalies tied: budget 50 of their 100 reviews half of each.
    tied = np.array([0.8, 0.8, 0.1, 0.1, 0.1, 0.1])
    assert reviewed(tied, w, 5)[:2].tolist() == [0.5, 0.5]
    # Shuffling tied cases must not change any metric.
    perm = np.array([1, 0, 5, 4, 3, 2])
    a = summarize(y, tied, [6, 7, 0, 0, 0, 0], pool, (5, 10))
    b = summarize(y[perm], tied[perm], np.array([6, 7, 0, 0, 0, 0])[perm], pool, (5, 10))
    assert a == b, (a, b)
    print("ranking self-test passed")


if __name__ == "__main__":
    _selftest()

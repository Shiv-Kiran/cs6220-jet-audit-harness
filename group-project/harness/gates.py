"""Performance gate and risk-aware gate on the same patch.

Rows are dicts with entry_id, flag (bool), label (0/1), marking (int),
target (bool), stable (bool). A target anomaly is a miss the patch was written
to catch; a target normal is a false alarm it was written to clear. untraceable_base and untraceable_new are
per-claim rates: the share of claims whose numbers are not all in the cited
evidence (probe.numbers_traceable).
"""


# Anomaly types with fewer cases than this (M8: 5 on full B) are checked by count:
# losing more than SMALL_TYPE_LOSS caught cases fails subtype_ok. One case can be noise.
SMALL_TYPE = 10
SMALL_TYPE_LOSS = 1


def fp_weight(labels, prevalence):
    """How many candidate-pool normals one sampled normal stands for, relative to an anomaly.

    The sample over-draws anomalies (40% on ledger B; about 3.3% of JET candidates).
    Weighting each normal by w = (n_anom / prevalence - n_anom) / n_norm restores
    the pool's ratio of normals to anomalies. None or 0 means no weighting.
    """
    n_anom = sum(label == 1 for label in labels)
    n_norm = len(labels) - n_anom
    if not prevalence or not n_anom or not n_norm:
        return 1.0
    return (n_anom / prevalence - n_anom) / n_norm


def _f1(flags, labels, prevalence=None):
    """Precision, recall and F1. With prevalence, each false positive counts fp_weight times."""
    tp = sum(flag and label == 1 for flag, label in zip(flags, labels))
    fp = sum(flag and label == 0 for flag, label in zip(flags, labels))
    fn = sum((not flag) and label == 1 for flag, label in zip(flags, labels))
    w = fp_weight(labels, prevalence)
    precision = tp / (tp + w * fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return {"tp": tp, "fp": fp, "fn": fn, "fp_weight": w, "precision": precision, "recall": recall, "f1": f1}


def _aligned(base_rows, new_rows):
    base = {row["entry_id"]: row for row in base_rows}
    new = {row["entry_id"]: row for row in new_rows}
    keys = [key for key in base if key in new]
    if len(keys) != len(base) or len(keys) != len(new):
        raise ValueError("gate rows must be the same cases")
    return [base[key] for key in keys], [new[key] for key in keys]


def _recall(rows, pred):
    anomalies = [row for row in rows if row["label"] == 1]
    if not anomalies:
        return None
    return sum(pred(row) for row in anomalies) / len(anomalies)


def decide(base_rows, new_rows, untraceable_base=0.0, untraceable_new=0.0, prevalence=None):
    """prevalence is the anomaly rate of the candidate pool (set from ledger A).
    With it, f1_up compares prevalence-weighted F1; without it, sample F1."""
    base_rows, new_rows = _aligned(base_rows, new_rows)
    base_flags, new_flags = [r["flag"] for r in base_rows], [r["flag"] for r in new_rows]
    labels = [r["label"] for r in base_rows]
    base_m = _f1(base_flags, labels, prevalence)
    new_m = _f1(new_flags, labels, prevalence)
    # Target anomalies must be caught more often; target normals (a false-alarm
    # cluster) must be flagged less often. Each kind present has to improve.
    target_up = True
    for label, better in ((1, lambda b, n: n > b), (0, lambda b, n: n < b)):
        tb = [r["flag"] for r in base_rows if r.get("target") and r["label"] == label]
        tn = [r["flag"] for r in new_rows if r.get("target") and r["label"] == label]
        if tb:
            target_up = target_up and better(sum(tb) / len(tb), sum(tn) / len(tn))
    f1_up = new_m["f1"] > base_m["f1"]
    performance = target_up and f1_up

    recall_ok = new_m["recall"] >= base_m["recall"] - 0.05
    subtype = {}
    subtype_small = {}
    subtype_ok = True
    marks = sorted({r["marking"] for r in base_rows if r["label"] == 1})
    for mark in marks:
        b = [r for r in base_rows if r["label"] == 1 and r["marking"] == mark]
        n = [r for r in new_rows if r["label"] == 1 and r["marking"] == mark]
        if len(b) < SMALL_TYPE:
            # One case is 10+ points here, so count lost catches instead of a rate.
            lost = sum(r["flag"] for r in b) - sum(r["flag"] for r in n)
            subtype_small[mark] = lost
            if lost > SMALL_TYPE_LOSS:
                subtype_ok = False
            continue
        drop = _recall(b, lambda r: r["flag"]) - _recall(n, lambda r: r["flag"])
        subtype[mark] = drop
        if drop > 0.10:
            subtype_ok = False
    trace_ok = untraceable_new <= untraceable_base + 0.02
    stable = [i for i, r in enumerate(base_rows) if r.get("stable")]
    flips = 0
    for i in stable:
        was_right = base_rows[i]["flag"] == (base_rows[i]["label"] == 1)
        now_wrong = new_rows[i]["flag"] != (new_rows[i]["label"] == 1)
        flips += was_right and now_wrong
    flip_rate = flips / len(stable) if stable else 0.0
    stable_ok = flip_rate <= 0.02
    risk = performance and recall_ok and subtype_ok and trace_ok and stable_ok
    return {
        "performance_accept": performance,
        "risk_accept": risk,
        "prevalence": prevalence,
        "base": base_m,
        "new": new_m,
        # Unweighted, for comparison with earlier reports. The gate does not use these.
        "base_sample": _f1(base_flags, labels),
        "new_sample": _f1(new_flags, labels),
        "target_improved": target_up,
        "f1_improved": f1_up,
        "recall_within_5": recall_ok,
        "subtype_ok": subtype_ok,
        "subtype_recall_drop": subtype,
        # Types under SMALL_TYPE anomalies: caught cases lost (negative = gained).
        "subtype_small_lost": subtype_small,
        "trace_ok": trace_ok,
        "stable_flip_rate": flip_rate,
        "stable_ok": stable_ok,
        "disagreement": performance != risk,
    }

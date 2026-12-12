"""Per-anomaly-type attribution, Reviewer overturn summary, and 2x2 failure split (RQ3).

Reproduces the Experiment 5 / Section 6.5 & 6.7 breakdowns from saved run JSONLs and
data/heldout/<L>/labels.parquet. Ledger D is the frozen final test set and requires FINAL=1.

  FINAL=1 python3 analysis/attribution.py --preset D
  python3 analysis/attribution.py --preset B
  python3 analysis/attribution.py --selftest
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))

PRESETS = {
    "D": {
        "ledger": "D",
        "runs": {
            "base_h0": "runs/Qwen_Qwen3-30B-A3B_D_v0_w16.jsonl",
            "base_rev": "runs/Qwen_Qwen3-30B-A3B_D_0b7cec9c67_w16.jsonl",
            "rl_h0": "runs/bds-2026-group12_qwen3-30b-a3b-audit-triage-rl_D_v0_w16.jsonl",
            "rl_rev": "runs/bds-2026-group12_qwen3-30b-a3b-audit-triage-rl_D_0b7cec9c67_w16.jsonl",
        },
    },
    "B": {
        "ledger": "B",
        "runs": {
            "base_h0": "runs/Qwen_Qwen3-30B-A3B_B_v0_full_w16.jsonl",
            "base_rev": "runs/Qwen_Qwen3-30B-A3B_B_0b7cec9c67_w16.jsonl",
            "base_r1": "runs/Qwen_Qwen3-30B-A3B_B_abdcbd5590_w16.jsonl",
            "base_r2": "runs/Qwen_Qwen3-30B-A3B_B_8f8a1e4c5f_w16.jsonl",
            "rl_h0": "runs/bds-2026-group12_qwen3-30b-a3b-audit-triage-rl_B_v0_full_w16.jsonl",
            "rl_rev": "runs/bds-2026-group12_qwen3-30b-a3b-audit-triage-rl_B_0b7cec9c67_w16.jsonl",
            "rl_r1": "runs/bds-2026-group12_qwen3-30b-a3b-audit-triage-rl_B_57d0832916_w16.jsonl",
            "rl_r2": "runs/bds-2026-group12_qwen3-30b-a3b-audit-triage-rl_B_c7cc8f0c49_w16.jsonl",
        },
    },
}

MONEY_TRAIL_RE = re.compile(r"(related|invoice|payment|matching|consistent\s+transaction|money\s+trail)", re.I)
USER_PEER_RE = re.compile(r"(peer|median|other\s+users|user['’]?s\s+(posting|rate|pattern|history)|rare\s+for|unusual\s+for)", re.I)


def load_run(path):
    """Return dict entry_id -> record from a JSONL trace file."""
    out = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            rec = json.loads(line)
            out[rec["entry_id"]] = rec
    return out


def is_timing_only(record):
    """True when EV-0 shows only J3_* / J4_* JET rules."""
    ev0 = json.loads(record["evidence"]["EV-0"])
    rules = ev0.get("flagged_by_jet_rules") or []
    return bool(rules) and all(r.startswith(("J3_", "J4_")) for r in rules)


def reasoning_text(record):
    finding = record["finding"]
    parts = [finding.get("reasoning", "")]
    for c in finding.get("claims", []):
        parts.append(str(c.get("value") or c.get("claim") or ""))
    return " ".join(parts)


def cites_money_trail(record):
    return bool(MONEY_TRAIL_RE.search(reasoning_text(record)))


def cites_user_pattern(record):
    return bool(USER_PEER_RE.search(reasoning_text(record)))


def classify_split(rl_flag, base_flag, label):
    """Return Easy/Medium/Hard bucket name matching Table 16."""
    rl_ok = (rl_flag == bool(label))
    base_ok = (base_flag == bool(label))
    if rl_ok and base_ok:
        return "easy_both_correct"
    if rl_ok and not base_ok:
        return "medium_rl_only"
    if not rl_ok and base_ok:
        return "medium_base_only"
    return "hard_both_wrong"


def verdict_metrics(flags, labels, pool):
    """Compute recall, FP rate, natural-prevalence precision, and reviews per 1k."""
    tp = sum(1 for f, y in zip(flags, labels) if f and y == 1)
    fp = sum(1 for f, y in zip(flags, labels) if f and y == 0)
    n_anom = sum(1 for y in labels if y == 1)
    n_norm = sum(1 for y in labels if y == 0)
    w_anom = pool[0] / n_anom
    w_norm = pool[1] / n_norm
    weighted_pos = tp * w_anom + fp * w_norm
    return {
        "recall": tp / n_anom,
        "fp_rate": fp / n_norm,
        "precision_3pct": (tp * w_anom / weighted_pos) if weighted_pos else 0.0,
        "reviews_per_1k": 1000.0 * weighted_pos / (pool[0] + pool[1]),
    }


def summarize_run(records_by_id, ids, y, marking, pool):
    from compare_ab import scores as load_scores
    from ranking import summarize

    flags = [records_by_id[i]["finding"]["verdict"] == "audit_exception" for i in ids]
    vm = verdict_metrics(flags, y.tolist(), pool)
    # Build score vector matching compare_ab.py
    score_vals = []
    for i in ids:
        finding = records_by_id[i]["finding"]
        c = float(finding.get("confidence", 1.0))
        score_vals.append(c if finding["verdict"] == "audit_exception" else 1.0 - c)
    import numpy as np
    rm = summarize(y, np.array(score_vals, dtype=float), marking, pool)
    by_marking = {}
    for m in range(1, 9):
        idx = [k for k, mk in enumerate(marking.tolist()) if mk == m]
        if idx:
            by_marking[f"M{m}"] = round(sum(flags[k] for k in idx) / len(idx), 4)
    norm_idx = [k for k, lbl in enumerate(y.tolist()) if lbl == 0]
    by_marking["normal"] = round(sum(flags[k] for k in norm_idx) / len(norm_idx), 4)
    overturns = [i for i in ids if (records_by_id[i].get("review") or {}).get("overturned")]
    return {
        **vm,
        **rm,
        "flagged_share_by_marking": by_marking,
        "reviewer_overturns": len(overturns),
        "reviewer_cleared_anomalies": sum(1 for k, i in enumerate(ids) if i in set(overturns) and y[k] == 1),
        "reviewer_cleared_normals": sum(1 for k, i in enumerate(ids) if i in set(overturns) and y[k] == 0),
    }


def split_diagnostics(base_runs, rl_runs, ids, y, marking, leak_flags):
    buckets = {b: {"total": 0, "anomalies": 0, "normals": 0, "anom_ids": []}
               for b in ("easy_both_correct", "medium_rl_only", "medium_base_only", "hard_both_wrong")}
    for i, lbl in zip(ids, y.tolist()):
        rl_flag = rl_runs[i]["finding"]["verdict"] == "audit_exception"
        base_flag = base_runs[i]["finding"]["verdict"] == "audit_exception"
        b = classify_split(rl_flag, base_flag, lbl)
        buckets[b]["total"] += 1
        if lbl == 1:
            buckets[b]["anomalies"] += 1
            buckets[b]["anom_ids"].append(i)
        else:
            buckets[b]["normals"] += 1

    out = {}
    for b, info in buckets.items():
        aids = info.pop("anom_ids")
        if aids:
            n = len(aids)
            info["anomaly_diagnostics"] = {
                "timing_only_share": round(sum(is_timing_only(rl_runs[i]) for i in aids) / n, 4),
                "leak_share": round(sum(bool(leak_flags[i]) for i in aids) / n, 4),
                "rl_money_trail_share": round(sum(cites_money_trail(rl_runs[i]) for i in aids) / n, 4),
                "rl_user_peer_share": round(sum(cites_user_pattern(rl_runs[i]) for i in aids) / n, 4),
                "base_user_peer_share": round(sum(cites_user_pattern(base_runs[i]) for i in aids) / n, 4),
                "rl_amount_pct_calls": round(
                    sum(sum(1 for t in rl_runs[i]["tool_calls"] if t["tool"] == "amount_percentile") for i in aids) / n, 3
                ),
                "rl_mean_confidence": round(sum(float(rl_runs[i]["finding"].get("confidence", 0.0)) for i in aids) / n, 3),
            }
        out[b] = info
    return out


def run_attribution(ledger, run_paths, out_path=None):
    import pandas as pd
    from ranking import labels_for, pool_counts

    if ledger == "D" and os.environ.get("FINAL") != "1":
        raise SystemExit("ledger D is the E7 test set; set FINAL=1 only once every harness is frozen")

    loaded = {name: load_run(ROOT / rel) for name, rel in run_paths.items()}
    ids = sorted(set.intersection(*(set(r) for r in loaded.values())))
    if {i.split("-")[1] for i in ids} != {ledger}:
        raise SystemExit(f"runs do not match ledger {ledger}")

    y, marking = labels_for(ledger, ids)
    pool = pool_counts(ledger)
    labels_df = pd.read_parquet(ROOT / "data" / "heldout" / ledger / "labels.parquet").set_index("entry_id")
    leak_flags = labels_df.loc[ids, "linked_user_mismatch"].to_dict()

    systems = {name: summarize_run(recs, ids, y, marking, pool) for name, recs in loaded.items()}
    result = {"ledger": ledger, "cases": len(ids), "runs": run_paths, "systems": systems}
    if "base_h0" in loaded and "rl_h0" in loaded:
        result["case_split_rl_vs_base"] = split_diagnostics(
            loaded["base_h0"], loaded["rl_h0"], ids, y, marking, leak_flags
        )

    print(f"=== Attribution on ledger {ledger} ({len(ids)} cases) ===")
    print(f"{'system':12s} {'recall':>7s} {'fp_rate':>8s} {'prec@3.3%':>10s} {'rev/1k':>7s} {'ap':>7s} {'r@56':>7s} {'r@193':>7s}")
    for name, s in systems.items():
        print(f"{name:12s} {s['recall']:7.3f} {s['fp_rate']:8.3f} {s['precision_3pct']:10.3f} "
              f"{s['reviews_per_1k']:7.0f} {s['ap']:7.3f} {s['recall@56']:7.3f} {s['recall@193']:7.3f}")
    print("\nFlagged share by marking (M1-M8, normal):")
    cols = [f"M{m}" for m in range(1, 9)] + ["normal"]
    print(f"{'system':12s} " + " ".join(f"{c:>7s}" for c in cols))
    for name, s in systems.items():
        fm = s["flagged_share_by_marking"]
        print(f"{name:12s} " + " ".join(f"{fm.get(c, 0.0):7.3f}" for c in cols))
    if "case_split_rl_vs_base" in result:
        print("\nRL vs Base H0 case split:")
        for b, info in result["case_split_rl_vs_base"].items():
            print(f"  {b:20s}: total={info['total']:4d} (anom={info['anomalies']:3d}, norm={info['normals']:3d})")

    if out_path:
        target = ROOT / out_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(result, indent=1) + "\n")
        print(f"\nwritten to {out_path}")
    return result


def _selftest():
    assert classify_split(True, True, 1) == "easy_both_correct"
    assert classify_split(False, True, 0) == "medium_rl_only"
    assert classify_split(False, True, 1) == "medium_base_only"
    assert classify_split(True, True, 0) == "hard_both_wrong"
    rec = {
        "evidence": {"EV-0": json.dumps({"flagged_by_jet_rules": ["J3_delayed_10_29d", "J4_weekend"]})},
        "finding": {"reasoning": "Linked invoice matches in amount, consistent transaction.", "claims": []},
    }
    assert is_timing_only(rec) is True
    assert cites_money_trail(rec) is True
    assert cites_user_pattern(rec) is False
    vm = verdict_metrics([True, False, True, False], [1, 1, 0, 0], (100, 1900))
    assert abs(vm["recall"] - 0.5) < 1e-9 and abs(vm["fp_rate"] - 0.5) < 1e-9
    print("attribution self-test passed")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", choices=sorted(PRESETS), help="preset run set (B or D)")
    parser.add_argument("--ledger", choices=["B", "C", "D"], help="custom ledger if not using --preset")
    parser.add_argument("--run", action="append", default=[], help="custom name=path pair (repeatable)")
    parser.add_argument("--out", default=None, help="optional JSON output path relative to group-project/")
    parser.add_argument("--selftest", action="store_true", help="run pure-Python unit checks")
    args = parser.parse_args()
    if args.selftest:
        _selftest()
        return
    if args.preset:
        cfg = PRESETS[args.preset]
        run_attribution(cfg["ledger"], cfg["runs"], args.out)
        return
    if not args.ledger or not args.run:
        parser.error("pass --preset {B,D}, --selftest, or --ledger <L> with --run name=path")
    runs = dict(item.split("=", 1) for item in args.run)
    run_attribution(args.ledger, runs, args.out)


if __name__ == "__main__":
    main()

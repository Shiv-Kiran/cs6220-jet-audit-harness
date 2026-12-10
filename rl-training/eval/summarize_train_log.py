"""Summarize per-sample training logs (runs/<recipe>/samples.jsonl) into training-dynamics windows.

Computes windowed statistics over completed rollout groups (G=8 samples each):
  - generated prompt groups and cumulative kept groups (and estimated DAPO updates = kept // groups_per_update)
  - windowed mean rollout reward vs constant baseline 1 - q(1-q) and lift
  - kept-group yield (% of groups with reward range > 0.05; detects DAPO equal-group starvation)
  - parse validity, untraceable-claim rate, mean response length, and ROC-AUC of p_exception

Usage:
    python eval/summarize_train_log.py runs/muon_fast/samples.jsonl [--window 64] [--group-size 8]
                                       [--groups-per-update 64] [--out runs/muon_fast/train_curves.json]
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
from reward.reward import constant_baseline  # noqa: E402

MIN_RANGE = 0.05


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("samples", help="Path to samples.jsonl written by train/miles_hooks.py")
    ap.add_argument("--window", type=int, default=64, help="Prompt groups per reporting window")
    ap.add_argument("--group-size", type=int, default=8, help="Expected samples per prompt group (G)")
    ap.add_argument("--groups-per-update", type=int, default=64, help="Kept prompt groups per DAPO update")
    ap.add_argument("--out", help="Optional JSON output path")
    args = ap.parse_args()

    by_group = defaultdict(list)
    order = []
    with open(args.samples) as f:
        for line in f:
            row = json.loads(line)
            gid = row["group"]
            if gid not in by_group:
                order.append(gid)
            by_group[gid].append(row)

    closed = [by_group[g] for g in order if len(by_group[g]) >= args.group_size]
    if not closed:
        raise SystemExit(f"No complete groups (size >= {args.group_size}) found in {args.samples}")

    windows = []
    header = (
        f"{'groups':>8} {'upd~':>5} {'kept%':>7} {'reward':>8} {'const':>8} {'lift':>8} "
        f"{'parse%':>7} {'untr%':>7} {'roc':>7} {'tok':>6}"
    )
    print(header)
    print("-" * len(header))

    total_kept = 0
    for start in range(0, len(closed), args.window):
        chunk = closed[start : start + args.window]
        if not chunk:
            continue
        kept = sum((max(r["reward"] for r in grp) - min(r["reward"] for r in grp)) > MIN_RANGE for grp in chunk)
        total_kept += kept
        flat = [r for grp in chunk for r in grp]
        y = np.array([r["y"] for r in flat], float)
        rew = np.array([r["reward"] for r in flat], float)
        ok = [r for r in flat if r["format_ok"]]
        q = float(y.mean())
        base = constant_baseline(q)
        mean_rew = float(rew.mean())
        parse_rate = len(ok) / len(flat)
        untr_rate = sum(r["untraceable"] > 0 for r in ok) / max(len(ok), 1)
        toks = float(np.mean([r["response_length"] for r in flat]))
        ok_y = np.array([r["y"] for r in ok])
        ok_p = np.array([r["p"] for r in ok])
        roc = weighted_roc_auc(ok_y, ok_p) if len(set(ok_y)) == 2 else None
        rec = {
            "groups_end": start + len(chunk),
            "window_groups": len(chunk),
            "kept_groups": kept,
            "kept_pct": round(100.0 * kept / len(chunk), 2),
            "cum_kept_groups": total_kept,
            "est_updates": total_kept // args.groups_per_update,
            "reward_mean": round(mean_rew, 4),
            "constant_baseline": round(base, 4),
            "lift": round(mean_rew - base, 4),
            "parse_ok": round(parse_rate, 4),
            "untraceable": round(untr_rate, 4),
            "roc": round(roc, 4) if roc is not None else None,
            "mean_tokens": round(toks, 1),
        }
        windows.append(rec)
        roc_s = f"{roc:.3f}" if roc is not None else "   -- "
        print(
            f"{rec['groups_end']:>8d} {rec['est_updates']:>5d} {rec['kept_pct']:>6.1f}% {rec['reward_mean']:>8.4f} "
            f"{rec['constant_baseline']:>8.4f} {rec['lift']:>+8.4f} {100*parse_rate:>6.1f}% "
            f"{100*untr_rate:>6.1f}% {roc_s:>7} {toks:>6.1f}"
        )

    summary = {
        "total_closed_groups": len(closed),
        "total_kept_groups": total_kept,
        "est_updates": total_kept // args.groups_per_update,
        "overall_kept_pct": round(100.0 * total_kept / len(closed), 2),
        "windows": windows,
    }
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()

"""Score pre-training base-model samples and check within-group reward variance for DAPO.

GRPO/DAPO learns only from groups whose rewards differ across rollouts, and dynamic sampling
drops groups with reward range <= 0.05. This script reports format/traceability failure rates,
truncation, mean reward vs constant baseline, within-group std/range, drop rate, within-group
variance share, and ROC-AUC of group-mean p_exception.

Usage:
    python eval/score_base_check.py data/rl_jsonl/base_check_prompts.jsonl SAMPLES.jsonl \
        [--out eval_out/base_check_summary.json]
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval.metrics import weighted_roc_auc  # noqa: E402
from reward import reward  # noqa: E402

DROP_RANGE = 0.05


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prompts")
    ap.add_argument("samples")
    ap.add_argument("--out", default="eval_out/base_check_summary.json")
    args = ap.parse_args()

    with open(args.prompts) as f:
        cases = {c["case_id"]: c for c in map(json.loads, f)}
    for c in cases.values():
        if isinstance(c["label"], dict):
            c.update(evidence=c["label"]["evidence"], marking=c["label"]["marking"], label=c["label"]["y"])

    rows = []
    with open(args.samples) as f:
        for s in map(json.loads, f):
            c = cases[s["case_id"]]
            arm = s.get("arm", s.get("set", "default"))
            sc = reward.score(s["text"], c["evidence"], c["label"])
            verdict = reward.parse(s["text"])[0]["verdict"] if sc.format_ok else None
            rows.append({
                "arm": arm,
                "case_id": s["case_id"],
                "label": c["label"],
                "marking": c["marking"],
                "reward": sc.reward,
                "p": sc.p,
                "format_ok": sc.format_ok,
                "error": sc.error.split(":")[0],
                "untraceable": sc.untraceable,
                "verdict": verdict,
                "truncated": s.get("finish_reason") == "length",
                "tokens": s.get("completion_tokens", 0),
            })

    df = pd.DataFrame(rows)
    q = df.groupby("case_id")["label"].first().mean()
    summary = {
        "cases": int(df["case_id"].nunique()),
        "anomaly_share": round(float(q), 3),
        "constant_baseline": round(reward.constant_baseline(q), 3),
        "arms": {},
    }
    for arm, a in df.groupby("arm", sort=False):
        g = a.groupby("case_id")
        rng_, std = g["reward"].max() - g["reward"].min(), g["reward"].std(ddof=0)
        ok = a[a["format_ok"]]
        same_verdict = ok.groupby("case_id")["verdict"].nunique().eq(1).mean() if len(ok) else float("nan")
        mean_p = ok.groupby("case_id")["p"].mean()
        labels = g["label"].first().reindex(mean_p.index)
        total_var = a["reward"].var(ddof=0)
        within = (std ** 2).mean()
        summary["arms"][arm] = {
            "samples": len(a),
            "format_ok": round(float(a["format_ok"].mean()), 3),
            "format_errors": dict(Counter(a.loc[~a["format_ok"], "error"]).most_common(4)),
            "truncated": round(float(a["truncated"].mean()), 3),
            "tokens_mean": round(float(a["tokens"].mean()), 1),
            "untraceable_share_of_ok": round(float((ok["untraceable"] > 0).mean()), 3) if len(ok) else None,
            "reward_mean": round(float(a["reward"].mean()), 3),
            "reward_mean_formatted": round(float(ok["reward"].mean()), 3) if len(ok) else None,
            "group_reward_std_mean": round(float(std.mean()), 3),
            "group_reward_range_median": round(float(rng_.median()), 3),
            "groups_dropped_range_le_0.05": round(float((rng_ <= DROP_RANGE).mean()), 3),
            "within_group_share_of_reward_variance": round(float(within / total_var), 3) if total_var else None,
            "groups_with_one_verdict": round(float(same_verdict), 3),
            "p_mean_anomaly": round(float(ok.loc[ok["label"] == 1, "p"].mean()), 3) if (ok["label"] == 1).any() else None,
            "p_mean_normal": round(float(ok.loc[ok["label"] == 0, "p"].mean()), 3) if (ok["label"] == 0).any() else None,
            "distinct_p_values": int(ok["p"].nunique()),
            "roc_group_mean_p": round(weighted_roc_auc(labels, mean_p), 3) if labels.nunique() == 2 else None,
            "verdict_exception_rate": round(float((ok["verdict"] == "audit_exception").mean()), 3) if len(ok) else None,
        }
        print(f"\n{arm}\n" + "\n".join(f"  {k}: {v}" for k, v in summary["arms"][arm].items()))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n")
    df.to_csv(out.with_suffix(".samples.csv"), index=False)


if __name__ == "__main__":
    main()

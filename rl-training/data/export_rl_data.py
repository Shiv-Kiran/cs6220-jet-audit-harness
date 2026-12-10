"""Export single-turn RL training and evaluation JSONL files.

Each row has:
  {"case_id": "<LEDGER>:<ENTRY_ID>",
   "prompt": [{"role": "system", "content": SYSTEM_PROMPT},
              {"role": "user",   "content": "Evidence EV-0:\\n<JSON>\\nGive your finding. /no_think"}],
   "label":  {"y": 0|1, "marking": 0..8, "evidence": {"EV-0": "<JSON>"}}}
Evaluation rows additionally carry `"weight"` (natural-prevalence inverse inclusion probability).

Splits exported into --out-dir (default data/rl_jsonl/):
  train.jsonl     40 anonymized R* ledgers x 300 cases = 12,000 rows, 30% anomalies (round-robin
                  over markings), deterministically shuffled
  eval_dev.jsonl  4 anonymized V* dev ledgers x (150 anomalies + 350 normals) = 2,000 weighted rows
  eval_B.jsonl    stock ledger B's 2,002 sample cases with natural-prevalence weights
  eval_D.jsonl    stock ledger D's 2,003 sample cases with natural-prevalence weights

The trailing " /no_think" activates Qwen3's non-thinking mode under default chat-template rendering;
the model opens its response with an empty `<think>\\n\\n</think>` block, which reward.py strips.

Usage:
    python data/export_rl_data.py [--data-dir data] [--out-dir data/rl_jsonl] [--workers 4]
                                  [--splits train eval_dev eval_B eval_D]
"""
import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data.ledger_tools import Ledger, build_dossier  # noqa: E402
from reward.prompts import SYSTEM_PROMPT, user_message  # noqa: E402

PER_LEDGER = 300
ANOMALY_SHARE = 0.3
DEV_ANOMALIES = 150
DEV_NORMALS = 350
EXPORT_SEED = 20261110
NO_THINK = " /no_think"


def pick_stratified(labels, n, share, rng):
    """Select n JET candidates: round(n * share) anomalies round-robin across markings + random normals."""
    cand = labels[labels["is_jet_candidate"]]
    anomalies = cand[cand["label"] == 1]
    n_anom = int(round(n * share))
    by_marking = [
        g.sample(frac=1, random_state=int(rng.integers(1 << 31)))["entry_id"].tolist()
        for _, g in anomalies.groupby("marking")
    ]
    chosen = []
    while len(chosen) < n_anom:
        for ids in by_marking:
            if ids and len(chosen) < n_anom:
                chosen.append(ids.pop())
    normals = cand[cand["label"] == 0]["entry_id"].to_numpy()
    chosen += list(rng.choice(normals, size=n - n_anom, replace=False))
    return chosen


def make_row(case_id, dossier, label, marking, **extra):
    return {
        "case_id": case_id,
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message(dossier) + NO_THINK},
        ],
        "label": {"y": int(label), "marking": int(marking), "evidence": {"EV-0": dossier}},
        **extra,
    }


def _ledger_rows(job):
    root, name, cases = job
    ledger = Ledger(name, root=Path(root))
    lab = pd.read_parquet(Path(root) / "heldout" / name / "labels.parquet").set_index("entry_id")
    return [
        make_row(f"{name}:{c}", build_dossier(ledger, c), lab.at[c, "label"], lab.at[c, "marking"], **extra)
        for c, extra in cases
    ]


def _dev_cases(rl_dir, name, rng):
    lab = pd.read_parquet(rl_dir / "heldout" / name / "labels.parquet")
    cand = lab[lab["is_jet_candidate"]]
    out = []
    for y, k in ((1, DEV_ANOMALIES), (0, DEV_NORMALS)):
        pool = cand.loc[cand["label"] == y, "entry_id"].to_numpy()
        out += [(c, {"weight": len(pool) / k}) for c in rng.choice(pool, size=k, replace=False)]
    return out


def _stock_cases(data_dir, name):
    design = pd.read_parquet(data_dir / "heldout" / name / "sample_design.parquet").set_index("entry_id")
    order = pd.read_parquet(data_dir / "cases" / name / "sample_main.parquet").sort_values("case_order")["entry_id"]
    return [(c, {"weight": float(design.at[c, "weight"])}) for c in order]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    ap.add_argument("--out-dir", default=str(ROOT / "data" / "rl_jsonl"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument(
        "--splits",
        nargs="+",
        choices=["train", "eval_dev", "eval_A", "eval_B", "eval_C", "eval_D"],
        default=["train", "eval_dev", "eval_B", "eval_D"],
    )
    args = ap.parse_args()

    data_dir = Path(args.data_dir).resolve()
    rl_dir = data_dir / "rl"
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Deterministic RNG draw order across splits (train -> eval_dev -> train shuffle).
    rng = np.random.default_rng(EXPORT_SEED)
    jobs = {}
    need_rl = any(s in args.splits for s in ("train", "eval_dev"))
    if need_rl:
        manifest = json.loads((rl_dir / "manifest.json").read_text())["ledgers"]
        train_ids = sorted(k for k, v in manifest.items() if v["stats"]["split"] == "train")
        dev_ids = sorted(k for k, v in manifest.items() if v["stats"]["split"] == "dev")
        train_jobs = [
            (str(rl_dir), n, [(c, {}) for c in pick_stratified(
                pd.read_parquet(rl_dir / "heldout" / n / "labels.parquet"), PER_LEDGER, ANOMALY_SHARE, rng
            )])
            for n in train_ids
        ]
        dev_jobs = [(str(rl_dir), n, _dev_cases(rl_dir, n, rng)) for n in dev_ids]
        if "train" in args.splits:
            jobs["train"] = train_jobs
        if "eval_dev" in args.splits:
            jobs["eval_dev"] = dev_jobs

    for split in args.splits:
        if split.startswith("eval_") and len(split) == 6:
            ledger_name = split[-1]
            if not (data_dir / "runtime" / ledger_name / "ledger.parquet").exists():
                print(f"Skipping {split}: ledger {ledger_name} not prepared under {data_dir}")
                continue
            jobs[split] = [(str(data_dir), ledger_name, _stock_cases(data_dir, ledger_name))]

    with mp.get_context("fork").Pool(args.workers) as pool:
        for name, js in jobs.items():
            rows = [r for rs in pool.map(_ledger_rows, js) for r in rs]
            if name == "train":
                rows = [rows[i] for i in rng.permutation(len(rows))]
            out_path = out_dir / f"{name}.jsonl"
            with out_path.open("w") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
            y = np.array([r["label"]["y"] for r in rows])
            marks = pd.Series([r["label"]["marking"] for r in rows if r["label"]["y"]]).value_counts().sort_index()
            chars = [len(r["prompt"][1]["content"]) for r in rows]
            print(
                f"{name}: {len(rows)} rows -> {out_path} ({y.mean():.1%} anomalous, "
                f"markings {marks.to_dict()}, user chars p50={int(np.median(chars))} max={max(chars)})"
            )


if __name__ == "__main__":
    main()

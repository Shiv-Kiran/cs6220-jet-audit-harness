"""Build the 128-case dev check set for measuring within-group reward variance on the base model.

Draws N cases per anonymized dev ledger (V20010-V20040) at the RL training anomaly share (30%,
round-robin over markings). Dev ledgers only; stock ledgers B and D remain strictly held out.

Usage:
    python data/build_base_check.py [--rl-dir data/rl] [--per-ledger 32]
                                    [--out data/rl_jsonl/base_check_prompts.jsonl]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data.export_rl_data import NO_THINK, pick_stratified  # noqa: E402
from data.ledger_tools import Ledger, build_dossier  # noqa: E402
from reward.prompts import SYSTEM_PROMPT, user_message  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rl-dir", default=str(ROOT / "data" / "rl"))
    ap.add_argument("--per-ledger", type=int, default=32)
    ap.add_argument("--anomaly-share", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "data" / "rl_jsonl" / "base_check_prompts.jsonl"))
    args = ap.parse_args()

    rl_dir = Path(args.rl_dir).resolve()
    manifest = json.loads((rl_dir / "manifest.json").read_text())["ledgers"]
    dev = sorted(k for k, v in manifest.items() if v["stats"]["split"] == "dev")
    rng = np.random.default_rng(args.seed)
    rows = []
    for name in dev:
        labels = pd.read_parquet(rl_dir / "heldout" / name / "labels.parquet")
        ledger = Ledger(name, root=rl_dir)
        lab = labels.set_index("entry_id")
        for entry_id in pick_stratified(labels, args.per_ledger, args.anomaly_share, rng):
            dossier = build_dossier(ledger, entry_id)
            rows.append({
                "case_id": f"{name}:{entry_id}",
                "prompt": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_message(dossier) + NO_THINK},
                ],
                "label": {
                    "y": int(lab.at[entry_id, "label"]),
                    "marking": int(lab.at[entry_id, "marking"]),
                    "evidence": {"EV-0": dossier},
                },
            })
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    marks = pd.Series([r["label"]["marking"] for r in rows if r["label"]["y"]]).value_counts().sort_index()
    print(f"{len(rows)} cases from {dev} -> {out}: {sum(r['label']['y'] for r in rows)} anomalies, "
          f"markings {marks.to_dict()}")


if __name__ == "__main__":
    main()

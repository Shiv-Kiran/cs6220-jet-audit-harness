"""Print the sbatch commands of the day-1 afternoon batch, for both Qwen3 models.

File names come from harness/loop.py (run_out, run_command), so loop.py finds every run this batch makes.
Runs already complete on disk are skipped; a partial one is resubmitted and resumes where it stopped.

  cd group-project
  python3 sft_cluster/plan_day1.py > day1.sh      # review it, then:
  bash day1.sh

Per model (2 models, 16 jobs in all):
  E1      single-turn, all of A                          runs/st/<short>_A.jsonl
  E2      multi-turn v0, first 400 of A                  runs/<tag>_A_v0_w16.jsonl (the critic's round-1 run)
  base    multi-turn v0 on B, three times                runs/<tag>_B_v0_full{,_r2,_r3}_w16.jsonl (gate baseline)
  C base  multi-turn v0 on C                             runs/<tag>_C_v0_w16.jsonl (C confirmation baseline)
  E3      multi-turn v_peer on B                         runs/<tag>_B_<hash>_w16.jsonl
  E4      multi-turn v_reviewer, first 400 of A          runs/<tag>_A_<hash>_w16.jsonl
Time limits are flags; set them from the smoke tests' seconds per case.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harness"))

import pandas as pd

import loop

MODELS = {"Qwen/Qwen3-30B-A3B": "Qwen3-30B-A3B",
          "bds-2026-group12/qwen3-30b-a3b-audit-triage-rl": "Qwen3-30B-A3B-RL"}


def sample_size(ledger):
    return len(pd.read_parquet(ROOT / "data" / "cases" / ledger / "sample_main.parquet"))


def status(out, expected):
    """complete, partial (n lines) or missing."""
    path = ROOT / out
    if not path.exists():
        return "missing"
    n = sum(1 for line in path.read_text().splitlines() if line.strip())
    return "complete" if n >= expected else f"partial ({n}/{expected})"


def jobs(t_single, t_a400, t_full):
    peer = loop.GROUPS["peer"]["patches"]
    for model, short in MODELS.items():
        setup = loop.SETUPS[model]
        a400 = setup["critic_sample"]
        out = f"runs/st/{short}_A.jsonl"
        yield (f"E1 single-turn A, {short}", out, sample_size("A"),
               f"MODEL={model} LEDGER=A OUT={out} sbatch -t {t_single} --export=ALL sft_cluster/job_ice_single.sh")
        yield (f"E2 multi-turn v0, A first {a400}, {short}", loop.run_out("A", [], model), a400,
               loop.run_command("A", [], model, time=t_a400))
        for name in [setup["baseline"]] + setup["repeats"]:
            out = loop.run_out("B", [], model, name=name)
            yield (f"B v0 baseline {name}, {short}", out, sample_size("B"),
                   loop.run_command("B", [], model, out=out, time=t_full))
        yield (f"C v0 baseline, {short}", loop.run_out("C", [], model), sample_size("C"),
               loop.run_command("C", [], model, time=t_full))
        yield (f"E3 v_peer on B, {short}", loop.run_out("B", peer, model), sample_size("B"),
               loop.run_command("B", peer, model, time=t_full))
        yield (f"E4 v_reviewer, A first {a400}, {short}", loop.run_out("A", ["reviewer"], model), a400,
               loop.run_command("A", ["reviewer"], model, time=t_a400))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--t-single", default="03:00:00", help="E1: all of A, single-turn, 4 samples per case")
    parser.add_argument("--t-a400", default="02:00:00", help="multi-turn, 400 cases of A")
    parser.add_argument("--t-full", default="06:00:00", help="multi-turn, all of B or C (about 2,000 cases)")
    args = parser.parse_args()
    print("#!/bin/bash")
    print("# day-1 afternoon batch, from sft_cluster/plan_day1.py. Run from group-project/.")
    print("set -euo pipefail")
    print("mkdir -p logs runs/st")
    submitted = 0
    for label, out, expected, command in jobs(args.t_single, args.t_a400, args.t_full):
        state = status(out, expected)
        print(f"\n# {label}: {out} [{state}]")
        if state == "complete":
            print("#   skipped: already complete")
            continue
        print(command)
        submitted += 1
    print(f"\n# {submitted} jobs")
    print("squeue -u \"$USER\"")


if __name__ == "__main__":
    main()

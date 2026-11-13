"""Leave-one-user-out SFT split: the test user never appears in training.

The generator ties every M1-M6 anomaly to one user (M1/M5 Max, M2/M3/M6 Fred, M4 David) and repeats
(user, accounts, JET rules) templates across seeds, so a lookup of ledger A's labels scores AP 0.81 on B
(analysis/template_lookup.py). Holding a user out removes that user's templates, profile and anomaly types from
training: the model has to judge the unseen user from the evidence.

Per fold U in Max / Fred / David, writes sft_louo/<U>/:
  train.jsonl          sft/train_A_full.jsonl without U's cases (pre-shuffled order kept)
  eval_B.jsonl         sft/eval_B.jsonl cases of user U (eval_verdict.py reads this name)
  eval_B_labels.jsonl  their labels; the stratum weights stay valid, since the B sample is uniform per stratum
  dataset_info.json    registers audit_jet_louo_<U>
  python3.9 agent/split_louo.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SFT, OUT = ROOT / "sft", ROOT / "sft_louo"
FOLDS = ("Fred", "Max", "David")
BATCH, EPOCHS, GPUS = 144, 3, 8


def user(line):
    r = json.loads(line)
    return json.loads(r["instruction"].split("Evidence:\n", 1)[1].rsplit("\nGive your finding.", 1)[0])["case"]["user"]


train = open(SFT / "train_A_full.jsonl").read().splitlines()
evals = open(SFT / "eval_B.jsonl").read().splitlines()
labels = {json.loads(l)["entry_id"]: l for l in open(SFT / "eval_B_labels.jsonl").read().splitlines()}
train_users, eval_users = [user(l) for l in train], [user(l) for l in evals]
for u in FOLDS:
    d = OUT / u
    d.mkdir(parents=True, exist_ok=True)
    tr = [l for l, x in zip(train, train_users) if x != u]
    if 0 < len(tr) % BATCH < GPUS:  # a last batch smaller than the GPU count leaves a worker empty: train.py dies (job 5321)
        tr = tr[: len(tr) - len(tr) % BATCH]
    ev = [l for l, x in zip(evals, eval_users) if x == u]
    lab = [labels[json.loads(l)["entry_id"]] for l in ev]
    (d / "train.jsonl").write_text("\n".join(tr) + "\n")
    (d / "eval_B.jsonl").write_text("\n".join(ev) + "\n")
    (d / "eval_B_labels.jsonl").write_text("\n".join(lab) + "\n")
    cols = {"prompt": "instruction", "response": "output", "system": "system"}
    (d / "dataset_info.json").write_text(json.dumps({f"audit_jet_louo_{u}": {"file_name": "train.jsonl", "columns": cols}},
                                                    indent=2) + "\n")
    anomalies = sum(json.loads(l)["label"] for l in lab)
    steps = EPOCHS * -(-len(tr) // BATCH)
    print(f"{u}: train {len(tr)} ({sum('audit_exception' in json.loads(l)['output'] for l in tr)} exceptions), "
          f"{steps} steps; test {len(ev)} ({anomalies} anomalies)")

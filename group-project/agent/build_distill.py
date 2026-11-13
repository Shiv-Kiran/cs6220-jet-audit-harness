"""Distillation SFT set: Qwen learns gpt-6.1-sol's verdicts, never the generator's labels.

Teacher cases are a label-agnostic uniform draw of ledger A JET candidates (runs/teacher_A_cases.txt); the teacher
is probe.py v2-medium on them (runs/teacher_A_v2_medium.jsonl). Each sample is the case's SFT dossier with the
target replaced by the teacher's {"verdict", "risk_type"}. The system prompt is the one chosen on the ledger A
development set (route 1). Writes sft_distill/:
  train.jsonl          dossier + teacher target
  eval_B.jsonl         sft/eval_B.jsonl with the same system prompt (the test, scored once)
  eval_B_labels.jsonl  copy of sft/eval_B_labels.jsonl
  dataset_info.json    registers audit_jet_distill_gpt
  python3.9 agent/build_distill.py PROMPT.txt
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "sft_distill"
BATCH, GPUS = 144, 8

system = Path(sys.argv[1]).read_text().strip()
dossiers = {json.loads(l)["entry_id"]: json.loads(l) for l in open(ROOT / "sft/train_A_full.jsonl")}
teacher = [json.loads(l) for l in open(ROOT / "runs/teacher_A_v2_medium.jsonl")]
OUT.mkdir(exist_ok=True)
rows = []
for t in teacher:
    r = dict(dossiers[t["entry_id"]], system=system)
    r["output"] = json.dumps({"verdict": t["finding"]["verdict"], "risk_type": t["finding"]["risk_type"]},
                             separators=(",", ":"))
    rows.append(r)
if 0 < len(rows) % BATCH < GPUS:  # a last batch smaller than the GPU count leaves a worker empty (job 5321)
    rows = rows[: len(rows) - len(rows) % BATCH]
(OUT / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
evals = [dict(json.loads(l), system=system) for l in open(ROOT / "sft/eval_B.jsonl")]
(OUT / "eval_B.jsonl").write_text("".join(json.dumps(r) + "\n" for r in evals))
shutil.copy(ROOT / "sft/eval_B_labels.jsonl", OUT / "eval_B_labels.jsonl")
cols = {"prompt": "instruction", "response": "output", "system": "system"}
(OUT / "dataset_info.json").write_text(json.dumps({"audit_jet_distill_gpt": {"file_name": "train.jsonl", "columns": cols}},
                                                  indent=2) + "\n")
exc = sum('"audit_exception"' in r["output"] for r in rows)
print(f"{len(rows)} samples ({exc} teacher exceptions), {-(-len(rows) // BATCH)} steps per epoch; eval_B {len(evals)}")

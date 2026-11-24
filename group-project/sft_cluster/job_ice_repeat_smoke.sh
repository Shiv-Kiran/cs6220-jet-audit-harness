#!/bin/bash
#SBATCH -J audit-smoke
#SBATCH -A coc
#SBATCH -p ice-gpu
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --gres=gpu:l40s:1
#SBATCH -t 01:00:00
#SBATCH -o logs/%x-%j.out
# Smoke test for job_ice_repeat.sh: same environment, model, server and commands,
# but 4 hand-picked ledger-B cases and throwaway outputs under runs/smoke/.
# It checks the account, the L40S, the vLLM startup, and that v_account's hold
# path runs. Its outputs are not results; delete runs/smoke/ afterwards.
#
# The 4 cases, picked from the committed v_clear full-B run:
#   JE-B-059958  M7 anomaly that v_clear cleared   (v_account should hold it)
#   JE-B-018656  M8 anomaly that v_clear cleared   (v_account should hold it)
#   JE-B-069960  normal timing case v_clear cleared after review
#   JE-B-087592  normal case v_clear flagged
#
# Submit from group-project/:  mkdir -p logs && sbatch sft_cluster/job_ice_repeat_smoke.sh
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
if [ ! -f agent/probe_openai.py ]; then
  echo "submit from group-project/"; exit 1
fi
mkdir -p logs runs/smoke
# Fresh outputs every time, or the resume logic would skip every case.
rm -f runs/smoke/*.jsonl
printf '%s\n' JE-B-059958 JE-B-018656 JE-B-069960 JE-B-087592 > runs/smoke/cases.txt
module load python/3.12.5 cuda/12.6.1
nvidia-smi -L
MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
echo "GPU memory MiB: $MEM"
WORK=${SLURM_TMPDIR:-/tmp}/audit-$SLURM_JOB_ID
mkdir -p "$WORK"
python3 -m venv "$WORK/venv"
source "$WORK/venv/bin/activate"
pip install -q -U pip
pip install -q pandas pyarrow numpy
if [ "$MEM" -ge 40000 ]; then
  MODEL=Qwen/Qwen2.5-32B-Instruct-AWQ
  MAXLEN=8192
else
  echo "refusing a non-L40S GPU: the repeats must match job_ice_full.sh"
  exit 1
fi
echo "MODEL $MODEL"
export HF_HOME="$WORK/hf"
pip install -q vllm
python -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" --max-model-len "$MAXLEN" --gpu-memory-utilization 0.90 \
  --port 8000 --enable-auto-tool-choice --tool-call-parser hermes \
  > "$WORK/vllm.log" 2>&1 &
VPID=$!
trap 'kill $VPID 2>/dev/null || true' EXIT
for i in $(seq 1 180); do
  if curl -sf http://127.0.0.1:8000/v1/models >/dev/null; then
    echo "server ready after ${i}0s"
    break
  fi
  if ! kill -0 $VPID 2>/dev/null; then
    echo "vLLM exited"; tail -80 "$WORK/vllm.log"; exit 1
  fi
  sleep 10
done
curl -sf http://127.0.0.1:8000/v1/models >/dev/null

run() {  # harness, output file
  echo "=== $1 -> $2  $(date)"
  python agent/probe_openai.py run --ledger B --base-url http://127.0.0.1:8000/v1 \
    --model "$MODEL" --harness "$1" --cases runs/smoke/cases.txt --workers 4 --out "$2"
  echo "=== $1 done: $(wc -l < "$2") cases  $(date)"
}

run v_account runs/smoke/v_account.jsonl
run v0 runs/smoke/v0.jsonl

# One line per case, so the log shows at a glance whether the hold path ran.
python - <<'EOF'
import json
for name in ("v_account", "v0"):
    for line in open(f"runs/smoke/{name}.jsonl"):
        r = json.loads(line)
        c = r.get("clearance", {})
        tools = [t["tool"] + ("*" if t.get("forced") else "") for t in r["tool_calls"]]
        print(f"{name:9s} {r['entry_id']}  verdict={r['finding']['verdict']:15s} "
              f"model_verdict={c.get('model_verdict')}  held={c.get('held')}  "
              f"turns={r['turns']}  latency={r['latency_s']}s  tools={tools}")
EOF
echo "SMOKE OK"

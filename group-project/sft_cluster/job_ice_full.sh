#!/bin/bash
#SBATCH -J audit-full
#SBATCH -A coc
#SBATCH -p ice-gpu
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --gres=gpu:l40s:1
#SBATCH -t 16:00:00
#SBATCH -o /home/hice1/sbagathi3/audit-jet/logs/%x-%j.out
# Full ledger-B sample (sample_main, the same 2,002-case set as the GPT run).
# Ledger D is not mounted into this job. A partial jsonl is resumed on rerun.
set -euo pipefail
cd /home/hice1/sbagathi3/audit-jet/group-project
mkdir -p /home/hice1/sbagathi3/audit-jet/logs runs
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
  echo "refusing a non-L40S GPU for the full sample"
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
TAG=$(echo "$MODEL" | tr '/' '_')
# Clearance harness first, then the static investigator, so a wall-time cutoff
# still leaves the harness file. --n above the sample size runs every case.
python agent/probe_openai.py run --ledger B --base-url http://127.0.0.1:8000/v1 \
  --model "$MODEL" --harness v_clear --n 100000 --workers 4 \
  --out "runs/${TAG}_v4_full.jsonl"
python agent/probe_openai.py run --ledger B --base-url http://127.0.0.1:8000/v1 \
  --model "$MODEL" --harness v0 --n 100000 --workers 4 \
  --out "runs/${TAG}_v0_full.jsonl"
kill $VPID || true
echo DONE

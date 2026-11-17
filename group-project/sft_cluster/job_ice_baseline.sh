#!/bin/bash
#SBATCH -J audit-clear
#SBATCH -A coc
#SBATCH -p ice-gpu
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --gres=gpu:l40s:1
#SBATCH -t 02:00:00
#SBATCH -o /home/hice1/sbagathi3/audit-jet/logs/%x-%j.out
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
  MODEL=Qwen/Qwen2.5-14B-Instruct-AWQ
  MAXLEN=4096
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
# Clearance harness on the same 48 cases. A timing flag stays a false alarm unless
# the matching peer ratio is above the median. The full ledger stays unsubmitted.
python agent/probe_openai.py run --ledger B --base-url http://127.0.0.1:8000/v1 \
  --model "$MODEL" --harness v_clear --cases "runs/slice_B_48.txt" --workers 2 \
  --out "runs/${TAG}_v4.jsonl"
kill $VPID || true
echo DONE

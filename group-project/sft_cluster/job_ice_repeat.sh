#!/bin/bash
#SBATCH -J audit-repeat
#SBATCH -p ice-gpu
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --gres=gpu:l40s:1
#SBATCH -t 16:00:00
#SBATCH -o logs/%x-%j.out
# Full ledger-B sample (sample_main, 2,002 cases), same model and settings as job_ice_full.sh.
#   1. v_peer once                   -> runs/<TAG>_v3_full.jsonl
#   2. v0 twice more (runs 2 and 3)  -> runs/<TAG>_v0_full_r2.jsonl, _r3.jsonl
# Run 1 of v0 is the committed runs/<TAG>_v0_full.jsonl. A case is stable only if
# all three v0 runs got it right; the three runs also measure run-to-run noise.
# Each run has its own file, because a rerun resumes by skipping entry ids already
# in the output. Resubmitting after a wall-time cutoff continues where it stopped.
# Ledger D is not used.
#
# Submit from group-project/:  mkdir -p logs && sbatch sft_cluster/job_ice_repeat.sh
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
if [ ! -f agent/probe_openai.py ]; then
  echo "submit from group-project/"; exit 1
fi
mkdir -p logs runs
module load python/3.12.5 cuda/12.6.1
nvidia-smi -L
MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
echo "GPU memory MiB: $MEM"
if [ "$MEM" -ge 40000 ]; then
  MODEL=Qwen/Qwen2.5-32B-Instruct-AWQ
  MAXLEN=8192
else
  echo "refusing a non-L40S GPU: the repeats must match job_ice_full.sh"
  exit 1
fi
echo "MODEL $MODEL"
# Persistent cache: the venv and the model download (about 19 GB) happen once, in the
# first job, not in every job. Override with: AUDIT_CACHE=/some/path sbatch ...
# The lock makes a second job wait while the first one installs.
CACHE=${AUDIT_CACHE:-$HOME/scratch/audit-cache}
mkdir -p "$CACHE"
export HF_HOME="$CACHE/hf"
(
  flock 9
  if [ ! -f "$CACHE/venv/.ready" ]; then
    echo "installing the venv into $CACHE/venv"
    rm -rf "$CACHE/venv"
    python3 -m venv "$CACHE/venv"
    "$CACHE/venv/bin/pip" install -q -U pip
    "$CACHE/venv/bin/pip" install -q pandas pyarrow numpy vllm
    touch "$CACHE/venv/.ready"
  fi
) 9>"$CACHE/.install.lock"
source "$CACHE/venv/bin/activate"
python -c "import vllm; print('vllm', vllm.__version__)"
VLLM_LOG=logs/vllm-$SLURM_JOB_ID.log
# A free port for this job. A shared node can already have another server on 8000,
# which answers /v1/models and makes every request fail with "model does not exist".
PORT=$(python -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
BASE_URL=http://127.0.0.1:$PORT/v1
echo "vLLM port $PORT"
# Ready means this server lists this model, not just that something answers.
ready() { curl -sf "$BASE_URL/models" 2>/dev/null | grep -q "\"$MODEL\""; }
python -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" --max-model-len "$MAXLEN" --gpu-memory-utilization 0.90 \
  --port "$PORT" --enable-auto-tool-choice --tool-call-parser hermes \
  > "$VLLM_LOG" 2>&1 &
VPID=$!
trap 'kill $VPID 2>/dev/null || true' EXIT
for i in $(seq 1 180); do
  if ready; then
    echo "server ready after ${i}0s"
    break
  fi
  if ! kill -0 $VPID 2>/dev/null; then
    echo "vLLM exited"; tail -80 "$VLLM_LOG"; exit 1
  fi
  sleep 10
done
if ! ready; then
  echo "vLLM did not list $MODEL on port $PORT"; tail -80 "$VLLM_LOG"; exit 1
fi
TAG=$(echo "$MODEL" | tr '/' '_')

run() {  # harness, output file
  echo "=== $1 -> $2  $(date)"
  python agent/probe_openai.py run --ledger B --base-url "$BASE_URL" \
    --model "$MODEL" --harness "$1" --n 100000 --workers 4 --out "$2"
  if [ ! -s "$2" ]; then
    echo "=== $1 wrote no results to $2; stopping"; exit 1
  fi
  echo "=== $1 done: $(wc -l < "$2") cases  $(date)"
}

# v_peer first: it is the round-1 patch, so it is gated against v0 before any bundle
# that stacks on it (v_clear, v_account). The v0 repeats only refine the stable set.
run v_peer "runs/${TAG}_v3_full.jsonl"
run v0 "runs/${TAG}_v0_full_r2.jsonl"
run v0 "runs/${TAG}_v0_full_r3.jsonl"
echo DONE

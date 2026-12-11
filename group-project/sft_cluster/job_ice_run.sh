#!/bin/bash
#SBATCH -J audit-run
#SBATCH -p ice-gpu
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --gres=gpu:l40s:1
#SBATCH -t 08:00:00
#SBATCH -o logs/%x-%j.out
# One full-sample run of one harness on one ledger, for harness/loop.py.
# loop.py prints the exact command for the run it needs next, for example:
#
#   LEDGER=A PATCHES= OUT=runs/Qwen_Qwen2.5-32B-Instruct-AWQ_A_v0.jsonl \
#     sbatch --export=ALL sft_cluster/job_ice_run.sh
#
#   LEDGER  A (the critic reads its failures), B (the gates decide on it), or
#           C (a disagreement is rerun here to see if it recurs; C never decides)
#   PATCHES comma-separated patch ids, in order; empty means v0
#   OUT     output jsonl; a rerun resumes by skipping entry ids already in it
#   WORKERS cases sent to vLLM at once (default 4). At 4 the L40S is about 11% used
#           and a run takes about 4 h; 16 should take about 1 h. Batching changes
#           floating-point order, so runs that are gated against each other must
#           use the same WORKERS. Put it in OUT (e.g. ..._w16.jsonl) when not 4.
#
# Same model and settings as job_ice_repeat.sh (L40S, --max-model-len 8192).
# Submit from group-project/.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
if [ ! -f agent/probe_openai.py ]; then
  echo "submit from group-project/"; exit 1
fi
: "${LEDGER:?set LEDGER=A, B or C}"
: "${OUT:?set OUT=runs/<file>.jsonl}"
PATCHES=${PATCHES:-}
WORKERS=${WORKERS:-4}
if ! [[ "$WORKERS" =~ ^[1-9][0-9]*$ ]]; then
  echo "WORKERS must be a positive integer, not $WORKERS"; exit 1
fi
case "$LEDGER" in
  A|B|C) ;;
  *) echo "LEDGER must be A, B or C, not $LEDGER (D is held out)"; exit 1 ;;
esac
if [ -z "$PATCHES" ]; then
  WHICH=(--harness v0)
else
  WHICH=(--patches "$PATCHES")
fi
echo "LEDGER $LEDGER  PATCHES '${PATCHES}'  WORKERS $WORKERS  OUT $OUT"
mkdir -p logs runs
module load python/3.12.5 cuda/12.6.1
nvidia-smi -L
MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
echo "GPU memory MiB: $MEM"
if [ "$MEM" -ge 40000 ]; then
  MODEL=Qwen/Qwen2.5-32B-Instruct-AWQ
  MAXLEN=8192
else
  echo "refusing a non-L40S GPU: runs must match job_ice_full.sh"
  exit 1
fi
echo "MODEL $MODEL"
# Persistent cache: the venv and the model download (about 19 GB) happen once.
# Override with: AUDIT_CACHE=/some/path sbatch ...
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
# A free port for this job: a shared node can already have another server on 8000.
PORT=$(python -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
BASE_URL=http://127.0.0.1:$PORT/v1
echo "vLLM port $PORT"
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

echo "=== $LEDGER ${PATCHES:-v0} -> $OUT  $(date)"
python agent/probe_openai.py run --ledger "$LEDGER" --base-url "$BASE_URL" \
  --model "$MODEL" "${WHICH[@]}" --n 100000 --workers "$WORKERS" --out "$OUT"
if [ ! -s "$OUT" ]; then
  echo "=== wrote no results to $OUT"; exit 1
fi
echo "=== done: $(wc -l < "$OUT") cases  $(date)"
echo DONE

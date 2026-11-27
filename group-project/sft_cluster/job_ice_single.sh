#!/bin/bash
#SBATCH -J audit-single
#SBATCH -p ice-gpu
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --gres=gpu:h200:1
#SBATCH -t 03:00:00
#SBATCH -o logs/%x-%j.out
# Experiment E1: one single-turn run (the RL model's training format) of one model on one ledger.
#
#   MODEL=Qwen/Qwen3-30B-A3B LEDGER=A OUT=runs/st/Qwen3-30B-A3B_A.jsonl \
#     sbatch --export=ALL sft_cluster/job_ice_single.sh
#   MODEL=bds-2026-group12/qwen3-30b-a3b-audit-triage-rl LEDGER=A OUT=runs/st/Qwen3-30B-A3B-RL_A.jsonl \
#     sbatch --export=ALL sft_cluster/job_ice_single.sh
#
#   MODEL   Qwen/Qwen3-30B-A3B or bds-2026-group12/qwen3-30b-a3b-audit-triage-rl
#   LEDGER  A or B (C is for confirming gate splits; D is held out for E7)
#   OUT     output jsonl under runs/st/; a rerun resumes by skipping entry ids already in it
#   LIMIT   first LIMIT cases of case_order (smoke test: LIMIT=20); default all
#   WORKERS concurrent requests (default 32; each samples 4 answers)
#
# Both models run on one H200, with the same prompt and sampling (agent/score_single_turn.py).
# vLLM ignores the model's generation_config.json (--generation-config vllm): its defaults are the
# base model's, not the model card's. Submit from group-project/.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
if [ ! -f agent/score_single_turn.py ]; then
  echo "submit from group-project/"; exit 1
fi
: "${MODEL:?set MODEL=Qwen/Qwen3-30B-A3B or bds-2026-group12/qwen3-30b-a3b-audit-triage-rl}"
: "${LEDGER:?set LEDGER=A or B}"
: "${OUT:?set OUT=runs/st/<file>.jsonl}"
WORKERS=${WORKERS:-32}
LIMIT=${LIMIT:-}
case "$MODEL" in
  Qwen/Qwen3-30B-A3B|bds-2026-group12/qwen3-30b-a3b-audit-triage-rl) ;;
  *) echo "MODEL must be Qwen/Qwen3-30B-A3B or the RL model, not $MODEL"; exit 1 ;;
esac
case "$LEDGER" in
  A|B) ;;
  *) echo "LEDGER must be A or B, not $LEDGER"; exit 1 ;;
esac
case "$OUT" in
  runs/st/*) ;;
  *) echo "OUT must be under runs/st/, so loop.py never reads a single-turn run"; exit 1 ;;
esac
LIMIT_ARG=()
if [ -n "$LIMIT" ]; then
  LIMIT_ARG=(--limit "$LIMIT")
fi
echo "MODEL $MODEL  LEDGER $LEDGER  LIMIT ${LIMIT:-all}  WORKERS $WORKERS  OUT $OUT"
mkdir -p logs runs/st
module load python/3.12.5 cuda/12.6.1
nvidia-smi -L
NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
if [[ "$NAME" != *H200* ]]; then
  echo "refusing $NAME: single-turn runs use an H200"; exit 1
fi
CACHE=${AUDIT_CACHE:-$HOME/scratch/audit-cache}
export HF_HOME="$CACHE/hf"
if [ ! -f "$CACHE/venv/.ready" ]; then
  echo "no venv in $CACHE/venv: run one job_ice_run.sh job first, which installs it"; exit 1
fi
source "$CACHE/venv/bin/activate"
python -c "import vllm; print('vllm', vllm.__version__)"
python -c "import sys; from huggingface_hub import snapshot_download; print(snapshot_download(sys.argv[1]))" "$MODEL"
VLLM_LOG=logs/vllm-$SLURM_JOB_ID.log
PORT=$(python -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
BASE_URL=http://127.0.0.1:$PORT/v1
echo "vLLM port $PORT"
ready() { curl -sf "$BASE_URL/models" 2>/dev/null | grep -q "\"$MODEL\""; }
python -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" --max-model-len 8192 --gpu-memory-utilization 0.90 \
  --generation-config vllm --port "$PORT" > "$VLLM_LOG" 2>&1 &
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

echo "=== $MODEL $LEDGER -> $OUT  $(date)"
python agent/score_single_turn.py run --ledger "$LEDGER" --model "$MODEL" --base-url "$BASE_URL" \
  --out "$OUT" --workers "$WORKERS" ${LIMIT_ARG[@]+"${LIMIT_ARG[@]}"}
if [ ! -s "$OUT" ]; then
  echo "=== wrote no results to $OUT"; exit 1
fi
echo "=== done: $(wc -l < "$OUT") cases  $(date)"
echo DONE

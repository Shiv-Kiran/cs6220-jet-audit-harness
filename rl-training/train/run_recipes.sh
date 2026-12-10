#!/usr/bin/env bash
# Launch script for the three DAPO optimizer recipes on a single 8-GPU node
# (Miles + Megatron-LM + SGLang).
#
# Required environment variables:
#   MODEL_DIR     directory containing Qwen3-30B-A3B/ (downloaded from Hugging Face)
#   MILES_DIR     path to Miles checkout (https://github.com/radixark/miles)
#   MEGATRON_DIR  path to Megatron-LM checkout (https://github.com/NVIDIA/Megatron-LM)
#
# Usage:
#   MODEL_DIR=/path/to/models MILES_DIR=/path/to/miles MEGATRON_DIR=/path/to/Megatron-LM \
#     bash train/run_recipes.sh [muon_fast|muon_slow|adamw|smoke]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="${1:-muon_fast}"
LAYOUT="${LAYOUT:-colocate}"
DATA="${DATA:-${ROOT}/data/rl_jsonl/train.jsonl}"
OUT_BASE="${OUT_BASE:-${ROOT}/runs}"

: "${MODEL_DIR:?Set MODEL_DIR to the directory containing Qwen3-30B-A3B/}"
: "${MILES_DIR:?Set MILES_DIR to your Miles checkout}"
: "${MEGATRON_DIR:?Set MEGATRON_DIR to your Megatron-LM checkout}"

case "${MODE}" in
  muon_fast)
    # Selected recipe: dist_muon (--lr 1e-6, --muon-extra-scale-factor 30.0)
    python "${ROOT}/train/train_dapo.py" \
      --recipe muon_fast \
      --layout "${LAYOUT}" \
      --model-dir "${MODEL_DIR}" \
      --data "${DATA}" \
      --output-dir "${OUT_BASE}/muon_fast" \
      --miles-dir "${MILES_DIR}" \
      --megatron-dir "${MEGATRON_DIR}" \
      --steps 60 --save-every 25
    ;;
  muon_slow)
    # Slow Muon (--lr 1e-6, --muon-extra-scale-factor 10.0)
    python "${ROOT}/train/train_dapo.py" \
      --recipe muon_slow \
      --layout "${LAYOUT}" \
      --model-dir "${MODEL_DIR}" \
      --data "${DATA}" \
      --output-dir "${OUT_BASE}/muon_slow" \
      --miles-dir "${MILES_DIR}" \
      --megatron-dir "${MEGATRON_DIR}" \
      --steps 150 --save-every 25
    ;;
  adamw)
    # AdamW (--lr 1e-6) baseline
    python "${ROOT}/train/train_dapo.py" \
      --recipe adamw \
      --layout "${LAYOUT}" \
      --model-dir "${MODEL_DIR}" \
      --data "${DATA}" \
      --output-dir "${OUT_BASE}/adamw" \
      --miles-dir "${MILES_DIR}" \
      --megatron-dir "${MEGATRON_DIR}" \
      --steps 75 --save-every 25
    ;;
  smoke)
    # Minimal end-to-end smoke test (2 updates, 8 groups x 8 samples)
    python "${ROOT}/train/train_dapo.py" \
      --recipe "${RECIPE:-muon_fast}" \
      --layout "${LAYOUT}" \
      --model-dir "${MODEL_DIR}" \
      --data "${DATA}" \
      --output-dir "${OUT_BASE}/smoke_${RECIPE:-muon_fast}" \
      --miles-dir "${MILES_DIR}" \
      --megatron-dir "${MEGATRON_DIR}" \
      --groups 8 --group-size 8 --steps 2 --save-every 2
    ;;
  *)
    echo "Unknown mode: ${MODE} (expected muon_fast, muon_slow, adamw, or smoke)" >&2
    exit 1
    ;;
esac

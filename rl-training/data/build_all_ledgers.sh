#!/usr/bin/env bash
# Generate and prepare all 44 anonymized RL ledgers (40 train R10010-R10400 + 4 dev V20010-V20040)
# plus stock evaluation ledgers B (seed 1001) and D (seed 3003).
#
# Usage:
#   bash data/build_all_ledgers.sh [--jobs 4] [--python python3.9] [--all-stock]
#
# Prerequisite: download synthetic_data_4203.ipynb from https://doi.org/10.5281/zenodo.22014653
# into data/raw/synthetic_data_4203.ipynb (and journal_entries_4203.csv if using --all-stock).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${ROOT}/data"
JOBS=4
PY="${PYTHON:-python3}"
ALL_STOCK=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --jobs) JOBS="$2"; shift 2 ;;
    --python) PY="$2"; shift 2 ;;
    --all-stock) ALL_STOCK=1; shift ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

NOTEBOOK="${DATA_DIR}/raw/synthetic_data_4203.ipynb"
if [[ ! -f "${NOTEBOOK}" ]]; then
  echo "Missing ${NOTEBOOK}." >&2
  echo "Download synthetic_data_4203.ipynb from https://doi.org/10.5281/zenodo.22014653" >&2
  exit 1
fi

STOCK_SEEDS=(1001 3003)
STOCK_LEDGERS=(B D)
STOCK_DESC="B=1001, D=3003"
if [[ "${ALL_STOCK}" -eq 1 ]]; then
  STOCK_SEEDS=(1001 2002 3003)
  STOCK_LEDGERS=(A B C D)
  STOCK_DESC="A=42, B=1001, C=2002, D=3003"
fi
echo "==> Generating stock held-out ledgers (${STOCK_DESC})..."

mkdir -p "${DATA_DIR}/generated" "${DATA_DIR}/rl/generated"
printf "%s\n" "${STOCK_SEEDS[@]}" | xargs -n 1 -P "${JOBS}" -I {} \
  "${PY}" "${DATA_DIR}/generate_ledger.py" {} "${DATA_DIR}/generated" --notebook "${NOTEBOOK}"

"${PY}" "${DATA_DIR}/prepare_dataset.py" --data-dir "${DATA_DIR}" --ledgers "${STOCK_LEDGERS[@]}"

echo "==> Generating 40 anonymized training ledgers (10010..10400) + 4 dev ledgers (20010..20040)..."
RL_SEEDS=()
for ((s = 10010; s <= 10400; s += 10)); do RL_SEEDS+=("${s}"); done
for ((s = 20010; s <= 20040; s += 10)); do RL_SEEDS+=("${s}"); done

printf "%s\n" "${RL_SEEDS[@]}" | xargs -n 1 -P "${JOBS}" -I {} \
  "${PY}" "${DATA_DIR}/generate_random_ledger.py" {} "${DATA_DIR}/rl/generated" --notebook "${NOTEBOOK}"

echo "==> Preparing anonymized Parquet ledgers and manifest..."
"${PY}" "${DATA_DIR}/prepare_random.py" --rl-dir "${DATA_DIR}/rl"

echo "==> Done. Next: ${PY} data/export_rl_data.py --workers ${JOBS}"

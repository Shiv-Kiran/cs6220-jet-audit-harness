#!/bin/bash
#SBATCH -A residents -p gpu -q res-high -N 1 --gres=gpu:8 --exclusive --mem=0 -t 01:00:00 -x yotta-26
#SBATCH -J audit-base -o /mnt/shared/yuxuan/audit-sft-20261008/results/job-%j.log
# Base-model eval for audit SFT round 1 (job 5091's in-job base eval died on the megatrain_triton experts kernel
# under device_map=auto; eval_verdict.py now uses plain transformers). $1 results dir to write base.eval.json into.
source /mnt/shared/yuxuan/nextron/env/bin/activate
P=/mnt/shared/yuxuan/audit-sft-20261008
export HF_HOME=/mnt/shared/yuxuan/megatrain-muon/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
timeout 1800 python $P/eval_verdict.py /mnt/shared/yuxuan/models/Qwen3-30B-A3B $P/data $1/base.eval.json > $1/base.eval.log 2>&1
echo "exit $?" >> $1/base.eval.log

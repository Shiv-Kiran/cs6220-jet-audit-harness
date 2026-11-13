#!/bin/bash
#SBATCH -A residents -p gpu -q res-low -N 1 --gres=gpu:8 --exclusive --mem=0 -t 02:00:00 -x yotta-26
#SBATCH -J audit-zs -o /mnt/shared/yuxuan/audit-sft-20261008/results/job-%j.log
# Zero-shot prompt variants (route 1 of beating Gemini): eval_verdict.py scores of one checkpoint under each system
# prompt. $1 checkpoint; $2 "variant:eval ..." pairs, prompts/<variant>.txt, eval = eval_A (ledger A development set
# in data-dev, used to choose the prompt) or eval_B (the test, run once for the chosen prompt).
source /mnt/shared/yuxuan/nextron/env/bin/activate
P=/mnt/shared/yuxuan/audit-sft-20261008 R=$P/results/j$SLURM_JOB_ID
mkdir -p $R
export HF_HOME=/mnt/shared/yuxuan/megatrain-muon/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
for pair in $2; do
  v=${pair%%:*} e=${pair#*:} d=$P/data
  [ $e = eval_A ] && d=$P/data-dev
  timeout 1800 python $P/eval_verdict.py $1 $d $R/$v-$e.eval.json --eval $e --system-file $P/prompts/$v.txt \
    > $R/$v-$e.eval.log 2>&1
  echo "exit $?" >> $R/$v-$e.eval.log
done

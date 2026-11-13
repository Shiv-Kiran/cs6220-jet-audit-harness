#!/bin/bash
#SBATCH -A residents -p gpu -q res-high -N 1 --gres=gpu:8 --exclusive --mem=0 -t 12:00:00 -x yotta-26
#SBATCH -J audit-sft -o /mnt/shared/yuxuan/audit-sft-20261008/results/job-%j.log
# Audit-JET SFT round 1 (CS6220 group project ledgers) on Qwen3-30B-A3B: bwd-adam vs legacy bwd-muon LR grid,
# 3 epochs of audit_jet_train_A_full. Env, sitecustomize, timed_train.py and hang watcher as
# paper-20261008/job_paper.sh. $1 code dir (feature/audit-sft), $2 arms (configs/<arm>.yaml), in priority order.
# Checkpoints go to node-local /data/_staging only (top-level /data is not writable: job 5091; /mnt/shared is 99%
# full), at most 3 per arm and fewer if the disk is short; each is deleted after its eval. Evals retry once at batch 8.
# The base model is evaluated first as a canary for the GPU eval path; if it fails, arms train without saving (loss
# curves only). The trap removes the job's checkpoint dir on any exit.
# Round 2 (megatrain-next main): $3 configs dir (default configs); BASE_EVAL=<earlier base.eval.json> reuses that base
# eval. An arm whose evals finished leaves <arm>.done, so a requeued (preempted res-low) job skips it. Each arm is
# evaluated on the eval_B.jsonl in its config's dataset_dir (leave-one-user-out folds carry their own test subset).
source /mnt/shared/yuxuan/nextron/env/bin/activate
AB=/mnt/shared/yuxuan/qwen27b-ab P=/mnt/shared/yuxuan/audit-sft-20261008 R=$P/results/j$SLURM_JOB_ID
SITE=/mnt/shared/yuxuan/muon-cpu/site CK=/data/_staging/yuxuan-audit-$SLURM_JOB_ID
mkdir -p $R; mkdir -p $CK || { CK=/tmp/yuxuan-audit-$SLURM_JOB_ID; mkdir -p $CK; }
touch $CK/.w || { echo "no writable checkpoint dir" > $R/disk.txt; CK=""; }
trap '[ -n "$CK" ] && rm -rf $CK' EXIT; trap 'exit 143' TERM INT
export TORCH_EXTENSIONS_DIR=$R/torch_ext MUON_LANE_BUILD=$R/muon_lane_build HF_HOME=/mnt/shared/yuxuan/megatrain-muon/hf HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8 TEXT_ONLY=1 AB_K=1 AB_MARKERS=1
export TRITON_CACHE_AUTOTUNING=1 TRITON_CACHE_DIR=$AB/triton-cache
export TORCH_NCCL_TRACE_BUFFER_SIZE=2000 TORCH_NCCL_DEBUG_INFO_TEMP_FILE=$R/nccl_trace_rank_
watch_hang() {  # no new step line for 7 min: every training process dumps all thread stacks (site/sitecustomize.py)
  local last=$(date +%s) n=0 c
  while sleep 30; do
    c=$(grep -c "Step [0-9]*/" $1 2>/dev/null); [ "$c" != "$n" ] && { n=$c; last=$(date +%s); continue; }
    [ $(( $(date +%s) - last )) -gt 420 ] && { pkill -USR1 -f "^[^ ]*python[^ ]* .*sft/train.py"; last=$(date +%s); }
  done
}
evaluate() {  # $1 checkpoint dir, $2 tag, $3 eval data dir (default $P/data); second attempt at a smaller batch
  for b in 32 8; do
    timeout 1800 python $P/eval_verdict.py $1 ${3:-$P/data} $R/$2.eval.json --batch $b > $R/$2.eval.log 2>&1
    rc=$?; echo "exit $rc" >> $R/$2.eval.log; [ $rc = 0 ] && return 0
    mv $R/$2.eval.log $R/$2.eval.b$b.failed.log
  done
  return 1
}
CODE=$1 CFG=$P/${3:-configs}
{ hostname; date -u; nvidia-smi --query-gpu=index,name,pci.bus_id,memory.used --format=csv,noheader; free -g | head -2
  df -h /data /mnt/shared | tail -2; } > $R/hw.txt 2>&1
if [ -n "$BASE_EVAL" ]; then cp $BASE_EVAL $R/base.eval.json; else evaluate /mnt/shared/yuxuan/models/Qwen3-30B-A3B base; fi
eval_ok=$([ -f $R/base.eval.json ] && echo 1 || echo 0)
cd $AB
for arm in $2; do
  [ -f $R/$arm.done ] && continue
  steps=$(grep -o "num_steps: [0-9]*" $CFG/$arm.yaml | grep -o "[0-9]*$")
  data=$(grep -o 'dataset_dir: "[^"]*"' $CFG/$arm.yaml | cut -d'"' -f2)  # the arm's eval_B.jsonl lives beside its training data
  free=0; [ -n "$CK" ] && free=$(df -BG --output=avail $CK | tail -1 | tr -dc 0-9)
  keep=$(( (free - 100) / 60 )); [ $keep -gt 3 ] && keep=3; [ $eval_ok = 0 ] && keep=0
  save=""; [ $keep -ge 1 ] && save="--save-dir $CK/$arm --save-steps $((steps / 3)) --save-total-limit $keep"
  [ $keep = 1 ] && save="--save-dir $CK/$arm --save-total-limit 1"
  echo "$arm: $CK free ${free}G, keeping $keep checkpoints (base eval ok: $eval_ok)" >> $R/disk.txt
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -lms 1000 > $R/$arm.mem.csv & mem=$!
  watch_hang $R/$arm.log & hang=$!
  PYTHONPATH=$SITE:$AB/probe:$CODE timeout $((1800 + steps * ${TPS:-12})) python $AB/probe/timed_train.py \
    $CODE/examples/sft/train.py --config $CFG/$arm.yaml --devices 0,1,2,3,4,5,6,7 --num-steps $steps $save \
    > $R/$arm.log 2>&1
  echo "exit $?" >> $R/$arm.log; kill $mem $hang; wait $mem $hang 2>/dev/null
  for n in $(ls $CK/$arm 2>/dev/null | sed 's/^step-//' | sort -n); do
    evaluate $CK/$arm/step-$n $arm-step-$n $data; rm -rf $CK/$arm/step-$n
  done
  touch $R/$arm.done
done

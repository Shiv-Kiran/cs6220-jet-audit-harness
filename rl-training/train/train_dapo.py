"""Launch single-turn DAPO training with Miles + Megatron-LM + SGLang.

Runs three optimizer recipes on a single 8-GPU node (constant --lr 1e-6):

  - muon_fast (selected): dist_muon with --muon-extra-scale-factor 30.0 (aux AdamW 1e-6)
  - muon_slow:            dist_muon with --muon-extra-scale-factor 10.0 (aux AdamW 1e-6)
  - adamw:                adam at 1e-6 on all parameters

Two GPU layouts are supported:
  - --layout colocate (default): shares all 8 GPUs between the Megatron-LM actor (TP=4, SP,
    EP=8, DP=2) and SGLang rollout engines (4 x TP=2) via Miles --colocate (train.py), fitting
    all three recipes on 8x80 GB GPUs.
  - --layout async: splits 8 GPUs into 4 Megatron-LM actor GPUs (TP=4, SP, EP=4) + 4 SGLang
    rollout GPUs (2 x TP=2) running asynchronous DAPO (train_async.py --fully-async, bounded
    staleness <= 1).

Mathematical configuration (shared across recipes):
  - 64 kept prompt groups x G=8 rollouts (global batch 512, 1 gradient update per batch)
  - Group-normalized advantages (--advantage-estimator grpo), token-level policy gradient loss
    (--calculate-per-token-loss), rollout log-probs (--use-rollout-logprobs --skip-actor-forward-only)
  - Decoupled clipping (eps_low=0.20, eps_high=0.28), zero KL penalty (beta_KL=0), zero entropy
  - Dynamic sampling range filter: drops groups whose 8 rewards span <= 0.05
  - Verifiable Brier + traceability + schema reward (miles_hooks.reward)
  - Rollout temperature 1.0, max response length 512, file-order prompts (--no-rollout-shuffle),
    non-thinking mode via trailing ` /no_think`
  - Constant learning rate, weight decay 0.1, Adam betas (0.9, 0.98), gradient clip 1.0
  - Muon (dist_muon): momentum 0.95, Nesterov, 5 Newton-Schulz steps (--muon-coefficient-type
    simple, coeffs 3.4445/-4.7750/2.0315), shape_scaling sqrt(max(1, rows/cols)),
    --muon-extra-scale-factor 10.0 (muon_slow) or 30.0 (muon_fast) over base --lr 1e-6

Usage:
    python train/train_dapo.py \
        --recipe muon_fast \
        --model-dir /path/to/models \
        --data data/rl_jsonl/train.jsonl \
        --output-dir runs/muon_fast \
        --miles-dir /path/to/miles \
        --megatron-dir /path/to/Megatron-LM
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RECIPES = {
    "adamw": {
        "optimizer": "adam",
        "lr": "1e-6",
        "muon_extra_scale": None,
    },
    "muon_slow": {
        "optimizer": "muon",
        "lr": "1e-6",
        "muon_extra_scale": "10.0",
    },
    "muon_fast": {
        "optimizer": "muon",
        "lr": "1e-6",
        "muon_extra_scale": "30.0",
    },
}


def build_train_args(args, hf_dir, torch_dist_dir, save_dir, dump_dir):
    recipe = RECIPES[args.recipe]
    global_batch = args.groups * args.group_size

    if args.layout == "colocate":
        total_gpus = args.num_gpus
        actor_gpus = total_gpus
        ep_size = total_gpus
        tp_size = args.tp_size
        oversample = args.oversample_groups or (2 * args.groups)
    else:
        total_gpus = args.actor_gpus + args.rollout_gpus
        actor_gpus = args.actor_gpus
        ep_size = args.actor_gpus
        tp_size = args.actor_gpus
        oversample = None

    parts = [
        # Model checkpoints & saving
        f"--hf-checkpoint {hf_dir}/",
        f"--ref-load {torch_dist_dir}",
        f"--load {save_dir}",
        f"--save {save_dir}",
        f"--save-interval {args.save_every}",
        f"--save-retain-interval {args.save_every}",
        "--no-save-optim",
        "--no-save-rng",
        # Dataset, reward, and dynamic sampling filter (file order: train.jsonl is pre-shuffled)
        f"--prompt-data {args.data}",
        "--input-key prompt",
        "--label-key label",
        "--apply-chat-template",
        "--no-rollout-shuffle",
        "--custom-rm-path miles_hooks.reward",
        "--dynamic-sampling-filter-path miles_hooks.range_filter",
        # Rollout batching
        f"--num-rollout {args.steps}",
        f"--rollout-batch-size {args.groups}",
        f"--n-samples-per-prompt {args.group_size}",
        f"--global-batch-size {global_batch}",
        f"--rollout-max-response-len {args.max_new}",
        f"--rollout-temperature {args.temperature}",
        "--balance-data",
    ]

    if args.layout == "colocate":
        parts += [f"--over-sampling-batch-size {oversample}"]
    else:
        parts += [
            "--fully-async",
            f"--max-weight-staleness {args.staleness}",
            "--async-data-buffer-capacity-factor 2",
            f"--async-max-concurrent-samples {args.inflight}",
        ]

    # DAPO policy-gradient objective (zero KL, decoupled clip, token-level loss)
    parts += [
        "--advantage-estimator grpo",
        "--use-rollout-logprobs",
        "--skip-actor-forward-only",
        "--calculate-per-token-loss",
        "--kl-loss-coef 0.00",
        "--kl-loss-type low_var_kl",
        "--entropy-coef 0.00",
        "--eps-clip 0.2",
        "--eps-clip-high 0.28",
        # Shared optimizer hyperparameters
        f"--lr {recipe['lr']}",
        "--lr-decay-style constant",
        "--weight-decay 0.1",
        "--adam-beta1 0.9",
        "--adam-beta2 0.98",
        "--clip-grad 1.0",
        f"--seed {args.seed}",
    ]

    if recipe["optimizer"] == "adam":
        parts += [
            "--optimizer adam",
            "--optimizer-cpu-offload",
            "--overlap-cpu-optimizer-d2h-h2d",
            "--use-precision-aware-optimizer",
        ]
    else:
        parts += [
            "--optimizer dist_muon",
            "--muon-momentum 0.95",
            "--muon-nesterov",
            "--muon-num-ns-steps 5",
            "--muon-coefficient-type simple",
            "--muon-scale-mode shape_scaling",
            f"--muon-extra-scale-factor {recipe['muon_extra_scale']}",
            f"--muon-tp-mode {args.muon_tp_mode}",
            "--chunked-optimizer-state-offload",
            "--optimizer-state-offload-fraction 1.0",
            f"--optimizer-state-offload-chunk-size-mb {args.muon_offload_chunk_mb}",
        ]

    # Parallelism, activation recomputation, and SGLang rollout engines
    parts += [
        "--recompute-granularity full",
        "--recompute-method uniform",
        "--recompute-num-layers 1",
        "--use-dynamic-batch-size",
        f"--max-tokens-per-gpu {args.max_tokens_per_gpu}",
        f"--tensor-model-parallel-size {tp_size}",
        "--sequence-parallel",
        "--pipeline-model-parallel-size 1",
        "--context-parallel-size 1",
        f"--expert-model-parallel-size {ep_size}",
        "--expert-tensor-parallel-size 1",
        f"--rollout-num-gpus-per-engine {args.rollout_tp}",
        f"--sglang-mem-fraction-static {args.sglang_mem_fraction}",
        "--sglang-cuda-graph-max-bs-decode 512",
        "--attention-dropout 0.0",
        "--hidden-dropout 0.0",
        "--accumulate-allreduce-grads-in-fp32",
        "--attention-softmax-in-fp32",
        "--attention-backend flash",
        "--actor-num-nodes 1",
        f"--num-gpus-per-node {total_gpus}",
        f"--actor-num-gpus-per-node {actor_gpus}",
    ]

    if args.layout == "colocate":
        parts.append("--colocate")
    else:
        parts.append(f"--rollout-num-gpus {args.rollout_gpus}")

    parts.append(f"--dump-details {dump_dir}")

    if args.extra_args:
        parts.append(args.extra_args.strip())

    return " ".join(parts)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recipe", choices=list(RECIPES), default="muon_fast")
    ap.add_argument("--layout", choices=["colocate", "async"], default="colocate",
                    help="colocate: 8-GPU shared actor+rollout (train.py, EP=8); "
                         "async: 4 actor + 4 rollout GPUs (train_async.py, EP=4, staleness <= 1)")
    ap.add_argument("--model-name", default="Qwen3-30B-A3B", help="Subdirectory under --model-dir holding HF weights")
    ap.add_argument("--megatron-model-type", default="qwen3-30B-A3B")
    ap.add_argument("--model-dir", required=True, help="Directory containing <model-name>/ (and <model-name>_torch_dist/)")
    ap.add_argument("--data", default=str(ROOT / "data" / "rl_jsonl" / "train.jsonl"))
    ap.add_argument("--output-dir", required=True, help="Output directory for checkpoints, logs, and sample scores")
    ap.add_argument("--miles-dir", default=os.environ.get("MILES_DIR", ""), help="Path to Miles checkout")
    ap.add_argument("--megatron-dir", default=os.environ.get("MEGATRON_DIR", ""), help="Path to Megatron-LM checkout")
    # DAPO training hyperparameters
    ap.add_argument("--steps", type=int, default=200, help="Max DAPO updates (recipes starve earlier; best fast Muon = 50)")
    ap.add_argument("--groups", type=int, default=64, help="Kept prompt groups per update (rollout_batch_size)")
    ap.add_argument("--group-size", type=int, default=8, help="Rollouts G per prompt (n_samples_per_prompt)")
    ap.add_argument("--oversample-groups", type=int, default=0,
                    help="Colocate mode: groups submitted per wave for dynamic sampling (default: 2 * groups)")
    ap.add_argument("--max-new", type=int, default=512, help="Max generated tokens per rollout")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--staleness", type=int, default=1, help="Async mode: max weight staleness")
    ap.add_argument("--inflight", type=int, default=256, help="Async mode: max concurrent rollout samples")
    ap.add_argument("--save-every", type=int, default=25, help="Checkpoint interval (updates)")
    ap.add_argument("--seed", type=int, default=42)
    # Hardware / parallelism layout
    ap.add_argument("--num-gpus", type=int, default=8, help="Colocate mode: total GPUs on the node")
    ap.add_argument("--tp-size", type=int, default=4, help="Colocate mode: actor tensor-parallel size")
    ap.add_argument("--actor-gpus", type=int, default=4, help="Async mode: actor GPUs")
    ap.add_argument("--rollout-gpus", type=int, default=4, help="Async mode: rollout GPUs")
    ap.add_argument("--rollout-tp", type=int, default=2, help="GPUs per SGLang rollout engine")
    ap.add_argument("--max-tokens-per-gpu", type=int, default=32768)
    ap.add_argument("--sglang-mem-fraction", type=float, default=0.7)
    ap.add_argument("--muon-tp-mode", choices=["duplicated", "distributed", "blockwise"], default="duplicated")
    ap.add_argument("--muon-offload-chunk-mb", type=int, default=512)
    ap.add_argument("--extra-args", default="", help="Additional Miles/Megatron CLI flags appended at the end")
    ap.add_argument("--skip-convert", action="store_true", help="Skip HF -> torch_dist conversion check")
    ap.add_argument("--dry-run", action="store_true", help="Print resolved train_args and exit without launching")
    args = ap.parse_args()

    model_dir = Path(args.model_dir).resolve()
    hf_dir = model_dir / args.model_name
    torch_dist_dir = model_dir / f"{args.model_name}_torch_dist"
    data_path = Path(args.data).resolve()
    output_dir = Path(args.output_dir).resolve()
    save_dir = output_dir / "checkpoints"
    dump_dir = output_dir / "dump_details"
    audit_log = output_dir / "samples.jsonl"

    train_args = build_train_args(args, hf_dir, torch_dist_dir, save_dir, dump_dir)
    if args.dry_run:
        print(train_args)
        return

    if not hf_dir.exists():
        raise SystemExit(f"HF model directory not found: {hf_dir}")
    if not data_path.exists():
        raise SystemExit(f"Training JSONL not found: {data_path}")
    if not args.miles_dir or not Path(args.miles_dir).exists():
        raise SystemExit("Pass --miles-dir /path/to/miles (or set MILES_DIR)")
    if not args.megatron_dir or not Path(args.megatron_dir).exists():
        raise SystemExit("Pass --megatron-dir /path/to/Megatron-LM (or set MEGATRON_DIR)")

    miles_dir = Path(args.miles_dir).resolve()
    megatron_dir = Path(args.megatron_dir).resolve()
    save_dir.mkdir(parents=True, exist_ok=True)
    dump_dir.mkdir(parents=True, exist_ok=True)
    # Record resolved Miles/Megatron CLI arguments for reproducibility.
    (output_dir / "train_args.txt").write_text(train_args + "\n")

    sys.path.insert(0, str(miles_dir))
    os.chdir(miles_dir)

    from miles.utils.external_utils import command_utils  # noqa: E402

    total_gpus = args.num_gpus if args.layout == "colocate" else (args.actor_gpus + args.rollout_gpus)
    train_script = "train.py" if args.layout == "colocate" else "train_async.py"

    cfg = command_utils.ExecuteTrainConfig(num_nodes=1, output_dir=str(output_dir))
    backend = cfg.create_backend()

    if not args.skip_convert:
        backend.convert_checkpoint(
            model_name=args.model_name,
            megatron_model_type=args.megatron_model_type,
            num_gpus_per_node=total_gpus,
            dir_dst=str(model_dir),
            hf_checkpoint=str(hf_dir),
            megatron_path=str(megatron_dir),
        )

    existing_pp = os.environ.get("PYTHONPATH", "")
    repo_pp = f"{ROOT}:{ROOT / 'train'}"
    pythonpath = f"{repo_pp}:{existing_pp}" if existing_pp else repo_pp
    extra_env = {
        "PYTHONPATH": pythonpath,
        "AUDIT_TOKENIZER": str(hf_dir),
        "AUDIT_LOG": str(audit_log),
    }

    print(f"Launching recipe={args.recipe} layout={args.layout} ({train_script})", flush=True)
    backend.execute_train(
        train_args=train_args,
        num_gpus_per_node=total_gpus,
        megatron_model_type=args.megatron_model_type,
        train_script=train_script,
        extra_env_vars=extra_env,
        megatron_path=str(megatron_dir),
        job_lifetime="launcher",
    )


if __name__ == "__main__":
    main()

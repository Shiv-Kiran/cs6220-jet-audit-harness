"""Convert saved Miles/Megatron torch_dist checkpoints into Hugging Face safetensors.

Converts checkpoints selected by 1-indexed DAPO update number (mapping update u to Miles'
0-indexed rollout_id directory `iter_{u-1:07d}`) using Miles' `tools/convert_torch_dist_to_hf.py`,
writes `<run-dir>/hf-v<u>`, and verifies tensor keys, shapes, dtypes, and the fraction of modified
elements relative to the base Hugging Face checkpoint (runs on CPU).

Usage:
    python train/convert_ckpt_to_hf.py \
        --run-dir runs/muon_fast \
        --update 25 50 \
        --base-hf /path/to/models/Qwen3-30B-A3B \
        --miles-dir /path/to/miles \
        --megatron-dir /path/to/Megatron-LM
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import torch
from safetensors import safe_open


def diff_hf(base_dir: Path, export_dir: Path):
    """Check tensor keys, shapes, dtypes, and fraction of bit-level differences vs base HF model."""
    bi = json.loads((base_dir / "model.safetensors.index.json").read_text())["weight_map"]
    oi = json.loads((export_dir / "model.safetensors.index.json").read_text())["weight_map"]
    missing = sorted(set(bi) - set(oi))
    extra = sorted(set(oi) - set(bi))
    changed = total = 0
    files = {}
    for k in sorted(set(bi) & set(oi)):
        files.setdefault((bi[k], oi[k]), []).append(k)
    for (fb, fo), keys in files.items():
        with safe_open(str(base_dir / fb), "pt") as a, safe_open(str(export_dir / fo), "pt") as b:
            for k in keys:
                x, y = a.get_tensor(k), b.get_tensor(k)
                if x.shape != y.shape or x.dtype != y.dtype:
                    raise SystemExit(f"{k}: base {tuple(x.shape)} {x.dtype}, export {tuple(y.shape)} {y.dtype}")
                if x.element_size() == 2:
                    changed += int((x.view(torch.int16) != y.view(torch.int16)).sum())
                else:
                    changed += int((x != y).sum())
                total += x.numel()
    frac = changed / max(total, 1)
    print(
        f"{export_dir}: {len(oi)} tensors, missing={len(missing)} {missing[:3]}, "
        f"extra={len(extra)} {extra[:3]}; {frac:.4%} of elements differ from base"
    )
    if missing or extra:
        raise SystemExit("Converted checkpoint key set does not match base model")
    return frac


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True, help="Output directory passed to train/train_dapo.py")
    ap.add_argument("--update", nargs="+", required=True,
                    help="1-indexed DAPO update number(s) (e.g. 25 50) or 'latest'")
    ap.add_argument("--base-hf", required=True, help="Base Hugging Face model directory")
    ap.add_argument("--miles-dir", default=os.environ.get("MILES_DIR", ""))
    ap.add_argument("--megatron-dir", default=os.environ.get("MEGATRON_DIR", ""))
    ap.add_argument("--out-prefix", default="", help="Optional output directory prefix (default: <run-dir>/hf-v<update>)")
    ap.add_argument("--skip-diff", action="store_true")
    args = ap.parse_args()

    run_dir = Path(args.run_dir).resolve()
    base_hf = Path(args.base_hf).resolve()
    miles_dir = Path(args.miles_dir).resolve()
    megatron_dir = Path(args.megatron_dir).resolve()
    ck_root = run_dir / "checkpoints"

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["CUDA_DEVICE_MAX_CONNECTIONS"] = "1"
    env["PYTHONPATH"] = f"{miles_dir}:{megatron_dir}:{miles_dir / 'miles' / 'utils' / 'external_utils'}"

    resolved = []
    for raw in args.update:
        if raw == "latest":
            tracker = ck_root / "latest_checkpointed_iteration.txt"
            if not tracker.exists():
                raise SystemExit(f"Missing {tracker}; pass explicit update numbers")
            iter_id = int(tracker.read_text().strip())
            resolved.append((iter_id + 1, iter_id))
        else:
            upd = int(raw)
            if upd < 1:
                raise SystemExit(f"Update number must be >= 1, got {upd}")
            resolved.append((upd, upd - 1))

    for upd, it in resolved:
        tag = f"{it:07d}"
        iter_dir = ck_root / f"iter_{tag}"
        if not iter_dir.exists():
            raise SystemExit(f"Checkpoint not found for update {upd}: {iter_dir}")
        out_dir = Path(f"{args.out_prefix}{upd}").resolve() if args.out_prefix else (run_dir / f"hf-v{upd}")
        cmd = [
            sys.executable,
            str(miles_dir / "tools" / "convert_torch_dist_to_hf.py"),
            "--input-dir",
            str(iter_dir),
            "--output-dir",
            str(out_dir),
            "--origin-hf-dir",
            str(base_hf),
            "-f",
        ]
        print("Running:", " ".join(cmd), flush=True)
        subprocess.run(cmd, cwd=str(miles_dir), env=env, check=True)
        if not args.skip_diff:
            diff_hf(base_hf, out_dir)


if __name__ == "__main__":
    main()

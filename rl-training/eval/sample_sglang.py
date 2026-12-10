"""Sample K completions per prompt using SGLang for dev selection or held-out evaluation.

Prompts are rendered identically to training (tokenizer.apply_chat_template with
add_generation_prompt=True and add_special_tokens=False) and sampled at temperature=1.0,
top_p=1.0, max_new_tokens=512.

Usage:
    python eval/sample_sglang.py \
        --model runs/muon_fast/hf-v50 \
        --out eval_out/muon_fast_v50 \
        --set eval_dev=data/rl_jsonl/eval_dev.jsonl:4 \
        --tp 2

Each --set argument has format NAME=PROMPTS_JSONL:K[:LIMIT].
"""
import argparse
import json
import time
from pathlib import Path

import sglang as sgl
from transformers import AutoTokenizer


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="HF model directory (base model or converted checkpoint)")
    ap.add_argument("--out", required=True, help="Output directory for <set_name>.jsonl sample files")
    ap.add_argument("--set", action="append", required=True, help="NAME=PROMPTS_JSONL:K[:LIMIT]")
    ap.add_argument("--tp", type=int, default=2, help="SGLang tensor-parallel size")
    ap.add_argument("--mem-fraction", type=float, default=0.85)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    t0 = time.time()
    engine = sgl.Engine(
        model_path=args.model,
        tp_size=args.tp,
        mem_fraction_static=args.mem_fraction,
        random_seed=args.seed,
        log_level="warning",
    )
    print(f"SGLang engine ready in {time.time() - t0:.1f}s (tp={args.tp})", flush=True)

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    sampling = {"temperature": args.temperature, "top_p": args.top_p, "max_new_tokens": args.max_new}

    try:
        for spec in args.set:
            name, rest = spec.split("=", 1)
            path, k_str, *limit = rest.split(":")
            k = int(k_str)
            with open(path) as f:
                rows = [json.loads(line) for line in f]
            if limit:
                rows = rows[: int(limit[0])]
            ids = [
                tok(
                    tok.apply_chat_template(r["prompt"], add_generation_prompt=True, tokenize=False),
                    add_special_tokens=False,
                )["input_ids"]
                for r in rows
            ]
            t = time.time()
            outs = engine.generate(input_ids=[x for x in ids for _ in range(k)], sampling_params=sampling)
            dt = max(time.time() - t, 1e-6)
            gen = sum(o["meta_info"]["completion_tokens"] for o in outs)
            print(f"{name}: {len(rows)} prompts x {k}, {gen} tokens in {dt:.1f}s ({gen / dt:.0f} tok/s)", flush=True)
            out_path = out_dir / f"{name}.jsonl"
            with out_path.open("w") as f:
                for j, o in enumerate(outs):
                    fr = o["meta_info"]["finish_reason"]
                    f.write(
                        json.dumps({
                            "set": name,
                            "case_id": rows[j // k]["case_id"],
                            "sample": j % k,
                            "text": o["text"],
                            "finish_reason": fr.get("type") if isinstance(fr, dict) else fr,
                            "completion_tokens": o["meta_info"]["completion_tokens"],
                            "prompt_tokens": o["meta_info"]["prompt_tokens"],
                        })
                        + "\n"
                    )
    finally:
        engine.shutdown()


if __name__ == "__main__":
    main()

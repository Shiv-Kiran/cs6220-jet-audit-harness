"""Verdict-token evaluation of an audit-SFT checkpoint on eval_B: one forward pass per case, no generation.

Scores each case by P(audit_exception) = softmax over the first verdict tokens ("audit" vs "false") at the
position after '{"verdict":"' in the training chat format, then reports ROC-AUC, prevalence-weighted AP and
the 0.5-threshold metrics of agent/probe.py (within-candidate recall, FPR, natural-prevalence precision).

  python eval_verdict.py CKPT DATA_DIR OUT_JSON [--batch 32] [--limit N] [--experts eager]
                         [--eval eval_B] [--system-file PROMPT.txt]
--eval NAME reads NAME.jsonl and NAME_labels.jsonl from DATA_DIR; --system-file replaces every case's system prompt
(zero-shot prompt variants).
CKPT is a HF checkpoint (train.py --save-dir) or the base model. Plain transformers only: megatrain's
megatrain_triton experts kernel launches on the current device, which is wrong under device_map="auto"
(illegal memory access in job 5091), so the experts use transformers' eager loop (grouped_mm is CUDA-only and
SM90-oriented) and attention uses SDPA.
"""
import argparse
import json
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Qwen3's template renders the final assistant turn of a training sample as "<think>\n\n</think>\n\n" + content
PREFIX = '<think>\n\n</think>\n\n{"verdict":"'


def roc_auc(y, s):
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    for v in np.unique(s):  # average ranks over ties
        tie = s == v
        ranks[tie] = ranks[tie].mean()
    pos = y == 1
    return float((ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum()))


def weighted_ap(y, s, w):
    order = np.argsort(-s, kind="mergesort")
    y, w = y[order], w[order]
    tp, fp = np.cumsum(w * y), np.cumsum(w * (1 - y))
    precision = tp / (tp + fp)
    return float((precision * w * y).sum() / (w * y).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("data")
    ap.add_argument("out")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--experts", default="eager", help="transformers experts implementation")
    ap.add_argument("--limit", type=int, default=None, help="first N cases only (smoke tests)")
    ap.add_argument("--eval", default="eval_B", help="cases NAME.jsonl and labels NAME_labels.jsonl in DATA_DIR")
    ap.add_argument("--system-file", default=None, help="system prompt for every case instead of the dossier's")
    args = ap.parse_args()
    started = time.time()

    rows = [json.loads(l) for l in open(f"{args.data}/{args.eval}.jsonl")][: args.limit]
    meta = {r["entry_id"]: r for r in map(json.loads, open(f"{args.data}/{args.eval}_labels.jsonl"))}
    if args.system_file:
        system = open(args.system_file).read().strip()
        for r in rows:
            r["system"] = system
    tok = AutoTokenizer.from_pretrained(args.ckpt)
    tok.padding_side = "left"

    def prompt(r):
        msgs = [{"role": "system", "content": r["system"]}, {"role": "user", "content": r["instruction"]}]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + PREFIX

    # the eval prompt must be a prefix of the rendered training sample, and the two verdicts must split at once
    full = tok.apply_chat_template([{"role": "system", "content": rows[0]["system"]},
                                    {"role": "user", "content": rows[0]["instruction"]},
                                    {"role": "assistant", "content": rows[0]["output"]}], tokenize=False)
    assert full.startswith(prompt(rows[0])), (full[-300:], prompt(rows[0])[-120:])
    base = tok(PREFIX, add_special_tokens=False).input_ids
    first = {}
    for word in ("audit_exception", "false_alarm"):
        ids = tok(PREFIX + word, add_special_tokens=False).input_ids
        assert ids[:len(base)] == base, word
        first[word] = ids[len(base)]
    assert first["audit_exception"] != first["false_alarm"]

    model = AutoModelForCausalLM.from_pretrained(
        args.ckpt, torch_dtype=torch.bfloat16, device_map="auto",
        attn_implementation="sdpa", experts_implementation=args.experts)
    model.eval()
    pair = torch.tensor([first["audit_exception"], first["false_alarm"]])

    texts = [prompt(r) for r in rows]
    order = sorted(range(len(rows)), key=lambda i: len(texts[i]))
    p_audit = np.zeros(len(rows))
    with torch.no_grad():
        for start in range(0, len(order), args.batch):
            idx = order[start:start + args.batch]
            enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False)
            device = model.get_input_embeddings().weight.device
            ids, mask = enc.input_ids.to(device), enc.attention_mask.to(device)
            pos = (mask.cumsum(-1) - 1).clamp(min=0)  # left padding: positions start at 0 like training
            hidden = model.model(input_ids=ids, attention_mask=mask, position_ids=pos).last_hidden_state[:, -1]
            logits = model.lm_head(hidden.to(model.lm_head.weight.device)).float()
            p_audit[idx] = torch.softmax(logits[:, pair.to(logits.device)], dim=-1)[:, 0].cpu().numpy()

    y = np.array([meta[r["entry_id"]]["label"] for r in rows])
    w = np.array([meta[r["entry_id"]]["weight"] for r in rows])
    marking = np.array([meta[r["entry_id"]]["marking"] for r in rows])
    flag = p_audit >= 0.5
    tp_w, fp_w = (w * (flag & (y == 1))).sum(), (w * (flag & (y == 0))).sum()
    result = {
        "ckpt": args.ckpt, "eval": args.eval, "system_file": args.system_file, "cases": len(rows), "anomalies": int(y.sum()),
        "roc_auc": roc_auc(y, p_audit), "ap_natural_prevalence": weighted_ap(y, p_audit, w),
        "recall_at_0.5": float(flag[y == 1].mean()), "fpr_at_0.5": float(flag[y == 0].mean()),
        "precision_natural_at_0.5": float(tp_w / (tp_w + fp_w)) if tp_w + fp_w else None,
        "recall_by_marking_at_0.5": {int(m): float(flag[(y == 1) & (marking == m)].mean())
                                     for m in sorted(set(marking[y == 1]))},
        "mean_p_audit": {"anomalies": float(p_audit[y == 1].mean()), "normals": float(p_audit[y == 0].mean())},
        "seconds": round(time.time() - started, 1),
    }
    json.dump({**result, "scores": {r["entry_id"]: float(p) for r, p in zip(rows, p_audit)}}, open(args.out, "w"))
    print(json.dumps(result))


if __name__ == "__main__":
    main()

"""Miles rollout hooks for the single-turn JET audit RL task.

Passed to Miles via (with both the repo root and train/ on PYTHONPATH):
  --custom-rm-path miles_hooks.reward
  --dynamic-sampling-filter-path miles_hooks.range_filter

Environment variables read by Ray workers (set automatically by train/train_dapo.py):
  AUDIT_TOKENIZER  path to the Hugging Face model/tokenizer directory (for decoding response tokens
                   with skip_special_tokens=True so stop tokens are not treated as trailing text)
  AUDIT_LOG        optional path to a JSONL file; every scored sample appends one record atomically
"""
import json
import os
import sys
import time
from pathlib import Path

from miles.rollout.filter_hub.base_types import FilterOutput

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
from reward import reward as audit_reward  # noqa: E402

MIN_RANGE = 0.05

_tokenizer = None


def _label(sample):
    label = sample.label
    return json.loads(label) if isinstance(label, str) else label


def _text(sample):
    """Decode generated response tokens without special/stop tokens."""
    global _tokenizer
    if _tokenizer is None:
        from transformers import AutoTokenizer

        _tokenizer = AutoTokenizer.from_pretrained(os.environ["AUDIT_TOKENIZER"])
    n = sample.response_length
    ids = sample.tokens[len(sample.tokens) - n :] if n else []
    return _tokenizer.decode(ids, skip_special_tokens=True)


def _log(sample, label, sc):
    path = os.environ.get("AUDIT_LOG")
    if not path:
        return
    status = getattr(sample.status, "value", str(sample.status))
    row = {
        "t": time.time(),
        "index": sample.index,
        "group": sample.group_index,
        "case": label.get("case_id"),
        "y": int(label["y"]),
        "marking": label.get("marking"),
        "reward": sc.reward,
        "p": sc.p,
        "format_ok": sc.format_ok,
        "untraceable": sc.untraceable,
        "error": sc.error,
        "response_length": sample.response_length,
        "status": status,
    }
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        os.write(fd, (json.dumps(row, default=str) + "\n").encode())
    finally:
        os.close(fd)


async def reward(args, sample, **kwargs):
    """Deterministic verifiable audit reward: 1 - (p - y)^2 - 0.25*untraceable, or -1 on parse fail."""
    label = _label(sample)
    sc = audit_reward.score(_text(sample), label["evidence"], label["y"])
    _log(sample, label, sc)
    return sc.reward


def range_filter(args, samples, **kwargs):
    """DAPO dynamic sampling filter: drop prompt groups whose reward range is at most MIN_RANGE (0.05)."""
    rewards = []
    for s in samples:
        for x in (s if isinstance(s, list) else [s]):
            rewards.append(x.get_reward_value(args))
    keep = (max(rewards) - min(rewards)) > MIN_RANGE
    return FilterOutput(keep=keep, reason=None if keep else "range_le_0.05")

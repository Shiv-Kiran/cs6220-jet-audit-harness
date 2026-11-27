"""Typed harness patches. Free-form rewrites and label leaks are rejected."""
import re

OPS = {"add_procedure", "add_tool", "set_middleware"}
CAUSES = {"prompt_ambiguity", "tool_schema_error", "skill_missing", "middleware_mismatch", "agent_error"}
DIMS = {"P", "T", "S", "Mid"}
# independent_reviewer is the static system's Reviewer (patch "reviewer"); the LLM critic may not set it.
MIDDLEWARE_KEYS = {"force_peer_rate", "force_clearance", "hold_for_other_signal", "independent_reviewer"}
TOOLS = {"peer_rate", "conditional_share", "linkage_check", "account_rarity"}

# The filter may name the leaked fields. Patch text may not.
_BANNED = [
    re.compile(r"\b(Max|Fred|David|Bob|Charlie)\b"),
    re.compile(r"\bM[1-8]\b"),
    re.compile(r"\bJE-[A-D]-"),
    re.compile(r"linked[_\s-]?user", re.I),
    re.compile(r"\b1500\b"),
    re.compile(r"\bmarking\b", re.I),
    re.compile(r"\bsource_posting_id\b"),
]


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def violations(patch):
    found = []
    for text in _strings(patch):
        for pattern in _BANNED:
            if pattern.search(text):
                found.append(pattern.pattern)
    return found


def validate(patch):
    missing = [key for key in ("id", "root_cause", "harness_dim", "target_cluster", "evidence", "op") if key not in patch]
    if missing:
        raise ValueError(f"{patch.get('id', '?')} missing {missing}")
    if patch["op"] not in OPS:
        raise ValueError(f"{patch['id']}: op {patch['op']} is not whitelisted")
    if patch["root_cause"] not in CAUSES:
        raise ValueError(f"{patch['id']}: root_cause {patch['root_cause']}")
    if patch["harness_dim"] not in DIMS:
        raise ValueError(f"{patch['id']}: harness_dim {patch['harness_dim']}")
    if patch["root_cause"] == "agent_error":
        raise ValueError(f"{patch['id']}: agent_error is an abstention, not a patch")
    leaked = violations(patch)
    if leaked:
        raise ValueError(f"{patch['id']}: banned text {leaked}")
    if patch["op"] == "add_procedure" and not str(patch.get("text", "")).strip():
        raise ValueError(f"{patch['id']}: empty procedure text")
    if patch["op"] == "add_tool" and patch.get("tool") not in TOOLS:
        raise ValueError(f"{patch['id']}: tool {patch.get('tool')} is not in the catalog")
    if patch["op"] == "set_middleware":
        unknown = set(patch.get("middleware", {})) - MIDDLEWARE_KEYS
        if unknown or not patch.get("middleware"):
            raise ValueError(f"{patch['id']}: middleware keys must be {sorted(MIDDLEWARE_KEYS)}")
    return patch

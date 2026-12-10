"""Deterministic verifiable reward for the single-turn JET audit agent (no LLM judge).

The model must output one JSON object, optionally after a <think>...</think> block or inside
a ```json code fence:
  {"p_exception": 0.0-1.0,
   "verdict": "audit_exception" | "false_alarm",
   "risk_type": "unusual_user" | "unusual_account" | "timing" | "amount" | "linkage" | "other" | "none",
   "claims": [1..5 objects {"field": str, "value": str, "evidence_id": str}],
   "reasoning": str}

Reward formula:
  R = -1.0                                                          if JSON parsing or schema fails
  R = 1 - (p_exception - y)^2 - 0.25 * 1[any claim untraceable]     otherwise

The Brier score 1 - (p_exception - y)^2 is strictly proper, training p_exception as a calibrated
ranking probability. At training anomaly share q = 0.30, always answering p = 0.30 achieves the
constant baseline 1 - q * (1 - q) = 0.790.
"""
import json
import re
from typing import NamedTuple, Optional

FORMAT_PENALTY = -1.0
UNTRACEABLE_PENALTY = 0.25
MAX_CLAIMS = 5
VERDICTS = {"audit_exception", "false_alarm"}
RISK_TYPES = {"unusual_user", "unusual_account", "timing", "amount", "linkage", "other", "none"}

THINK = re.compile(r"\A\s*<think>.*?</think>", re.S)
FENCE = re.compile(r"\A```(?:json)?\s*(.*?)\s*```\Z", re.S)
NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
SPACE = re.compile(r"\s+")


class Score(NamedTuple):
    reward: float
    p: Optional[float]      # None when parsing/schema check fails
    brier: Optional[float]  # (p - label)^2
    format_ok: bool
    untraceable: int        # count of claims not traceable to cited evidence
    error: str              # failure reason when format_ok is False, "" otherwise


def traceable(claim, evidence):
    """Check whether a claim's value appears in its cited evidence text.

    - Numeric values (ignoring thousands commas) match any number in the cited evidence within 0.006.
    - Non-numeric text matches as a case- and whitespace-insensitive substring (commas preserved so
      verbatim dossier line quotes such as ["1600","429.83","D","Rake"] remain traceable).
    """
    text = evidence.get(claim["evidence_id"])
    if text is None:
        return False
    value = claim["value"].strip()
    number = value.replace(",", "")
    if re.fullmatch(r"-?\d+(\.\d+)?", number):
        return any(abs(float(n) - float(number)) < 0.006 for n in NUMBER.findall(text))
    return SPACE.sub("", value).lower() in SPACE.sub("", text).lower()


def _reject_constant(name):
    raise ValueError(f"non-finite number {name}")


def parse(answer):
    """Return (finding dict, error string). Rejects prose outside the JSON object."""
    text = THINK.sub("", answer, count=1).strip()
    fenced = FENCE.match(text)
    if fenced:
        text = fenced.group(1)
    try:
        finding = json.loads(text, parse_constant=_reject_constant)
    except ValueError as err:
        return None, f"not one JSON object: {err}"
    if not isinstance(finding, dict):
        return None, "not a JSON object"
    p = finding.get("p_exception")
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not 0 <= p <= 1:
        return None, "p_exception must be a number in [0, 1]"
    if not isinstance(finding.get("verdict"), str) or finding["verdict"] not in VERDICTS:
        return None, "verdict must be audit_exception or false_alarm"
    if "risk_type" in finding and not (isinstance(finding["risk_type"], str) and finding["risk_type"] in RISK_TYPES):
        return None, "unknown risk_type"
    if "reasoning" in finding and not isinstance(finding["reasoning"], str):
        return None, "reasoning must be a string"
    claims = finding.get("claims")
    if not isinstance(claims, list) or not 1 <= len(claims) <= MAX_CLAIMS:
        return None, f"claims must be a list of 1-{MAX_CLAIMS} objects"
    for c in claims:
        if not (isinstance(c, dict) and all(isinstance(c.get(k), str) for k in ("field", "value", "evidence_id"))):
            return None, "each claim needs string field, value and evidence_id"
    return finding, ""


def score(answer, evidence, label):
    """Score one completion against evidence={"EV-0": dossier_json} and binary label in {0, 1}."""
    finding, error = parse(answer)
    if finding is None:
        return Score(FORMAT_PENALTY, None, None, False, 0, error)
    p = float(finding["p_exception"])
    brier = (p - label) ** 2
    untraceable = sum(not traceable(c, evidence) for c in finding["claims"])
    reward = 1.0 - brier - (UNTRACEABLE_PENALTY if untraceable else 0.0)
    return Score(reward, p, brier, True, untraceable, "")


def constant_baseline(prevalence):
    """Expected reward of always answering p = prevalence: 1 - prevalence * (1 - prevalence)."""
    return 1.0 - prevalence * (1.0 - prevalence)

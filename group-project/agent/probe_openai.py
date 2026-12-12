"""OpenAI-compatible Investigator. The harness is a composed JSON bundle.

  python3 agent/probe_openai.py run --ledger B --base-url http://127.0.0.1:8000/v1 \\
      --model MODEL --harness v0 --slice --out runs/qwen_v0.jsonl
  python3 agent/probe_openai.py run --harness v_peer --cases runs/slice_B_48.txt --out runs/qwen_v_peer.jsonl
  python3 agent/probe_openai.py run --patches peer_rate,money_trail,typical_peer,force_reviewer,clear_unless_peer \
      --cases runs/slice_B_48.txt --out runs/qwen_candidate.jsonl

Every record stores the applied patch list ("patches"), which harness/loop.py
checks before it gates a run.

Bundles live in harness/apply.py. v0 is the static Investigator. v_peer adds the
peer-rate tool, the two procedure lines, and the forced Reviewer follow-up.
v_conflict adds the "flag above 2x median" line the risk gate is meant to catch.
v_clear treats a weekend, off-hours, or late flag as a false alarm unless the
matching peer ratio is above the median, and quotes that ratio in the claim.
v_account keeps that clearance unless an account has fewer than 30 lines or a
related entry differs in amount and shares no account.
v_reviewer is v0 plus the independent Reviewer: a second call, without the
Investigator's conversation, that reads every evidence item and the finding and
agrees or overturns it (experiment E4, the static Investigator/Reviewer system).

--no-think turns off Qwen3's thinking through the chat template
(chat_template_kwargs enable_thinking=false). Qwen2.5 runs must not pass it.
"""
import argparse
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from probe import Ledger, PROMPTS, TOOLS, numbers_traceable, score, traceable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harness"))
from apply import BUNDLES, compose, load_bundle
import tools as harness_tools

TIMING_RULES = {"J3_delayed_10_29d", "J3_very_delayed_gt29d", "J4_non_working_hours", "J4_weekend"}
RATE_FOR_RULE = {
    "J4_weekend": "weekend_rate",
    "J4_non_working_hours": "off_hours_rate",
    "J3_delayed_10_29d": "delay_10_29_rate",
    "J3_very_delayed_gt29d": "delay_gt29_rate",
}
CLEARANCE_RATIO = 1.0
ALIASES = {"v2": "v0", "v3": "v_peer", "v4": "v_clear", "v5": "v_account"}
RARE_ACCOUNT_LINES = 30
LINK_AMOUNT_GAP = 1.0
# Set by --no-think: every request asks the chat template for no thinking block (Qwen3).
NO_THINK = False


def resolve_harness(name, patches=None):
    """A named bundle, or, with patches, exactly that patch list on top of the base."""
    if patches is not None:
        return compose(patches)
    return load_bundle(ALIASES.get(name, name))


def parse_patches(text):
    """--patches "a,b,c" -> [a, b, c]; an empty string is the base harness (v0)."""
    return [name.strip() for name in text.split(",") if name.strip()]


def chat_tools(harness):
    catalog = json.loads((ROOT / "harness" / "catalog.json").read_text())
    by_name = {tool["name"]: tool for tool in TOOLS}
    out = []
    for name in harness["tools"]:
        if name in by_name:
            tool = by_name[name]
            spec = {"description": tool["description"], "parameters": tool["parameters"]}
        else:
            spec = catalog[name]
        out.append({"type": "function", "function": {"name": name, **spec}})
    return out


def call_tool(ledger, name, args, case, harness):
    extra = harness_tools.call(ledger, name, args, case)
    if extra is not None:
        if name not in harness["tools"]:
            return {"error": f"{name} is not in this harness"}
        return extra
    result = ledger.run(name, args, case)
    if harness.get("enrich_user_profile") and name == "user_profile" and "user" in args:
        result["peer_comparison"] = harness_tools.peer_rate(ledger, case, args["user"])
    return result


def slice_cases(ledger_name, n_per_mark, n_normal, path):
    labels = pd.read_parquet(ROOT / "data" / "heldout" / ledger_name / "labels.parquet")
    sample = pd.read_parquet(ROOT / "data" / "cases" / ledger_name / "sample_main.parquet")
    df = sample.merge(labels, on="entry_id")
    rng = np.random.default_rng(6220)
    chosen = []
    for marking in range(1, 9):
        pool = df[(df["marking"] == marking) & (df["label"] == 1)]["entry_id"].to_numpy()
        rng.shuffle(pool)
        chosen.extend(pool[:n_per_mark].tolist())
    normals = df[df["label"] == 0]["entry_id"].to_numpy()
    rng.shuffle(normals)
    chosen.extend(normals[:n_normal].tolist())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(chosen) + "\n")
    return chosen


def post(base_url, body):
    if NO_THINK:
        body = {**body, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer none"},
    )
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=600) as response:
                return json.load(response)
        except urllib.error.HTTPError as err:
            detail = err.read().decode()[:400]
            if err.code not in (408, 429, 500, 502, 503) or attempt == 4:
                raise RuntimeError(f"HTTP {err.code}: {detail}")
        except (urllib.error.URLError, TimeoutError):
            if attempt == 4:
                raise
        time.sleep(2 * (attempt + 1))


# Final answers must use this shape. Tool turns stay free-form.
FINDING_RESPONSE = {
    "type": "json_schema",
    "json_schema": {
        "name": "audit_finding",
        "strict": True,
        "schema": {
            "type": "object", "additionalProperties": False,
            "required": ["verdict", "risk_type", "confidence", "claims", "reasoning"],
            "properties": {
                "verdict": {"type": "string", "enum": ["audit_exception", "false_alarm"]},
                "risk_type": {"type": "string", "enum": ["unusual_user", "unusual_account", "timing",
                                                         "amount", "linkage", "other", "none"]},
                "confidence": {"type": "number"},
                "claims": {"type": "array", "items": {
                    "type": "object", "additionalProperties": False,
                    "required": ["claim", "evidence_id"],
                    "properties": {"claim": {"type": "string"}, "evidence_id": {"type": "string"}},
                }},
                "reasoning": {"type": "string"},
            },
        },
    },
}


def normalize_claim(claim):
    if isinstance(claim, str):
        claim = {"claim": claim, "evidence_id": ""}
    if not isinstance(claim, dict):
        return {"claim": "", "evidence_id": ""}
    text = str(claim.get("claim") or claim.get("value") or "")
    return {"claim": text, "value": text, "evidence_id": str(claim.get("evidence_id") or "")}


def parse_finding(text):
    if not text:
        raise ValueError("empty completion")
    raw = text.strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        start, end = raw.find("{"), raw.rfind("}")
        if start < 0 or end <= start:
            raise
        value = json.loads(raw[start:end + 1])
    if value.get("verdict") not in ("audit_exception", "false_alarm"):
        raise ValueError(f"bad verdict {value.get('verdict')!r}")
    value.setdefault("risk_type", "other")
    value.setdefault("confidence", 0.5)
    value["claims"] = [normalize_claim(c) for c in (value.get("claims") or [])]
    value.setdefault("reasoning", "")
    return value


def peer_snapshot(ledger, case, evidence, trace):
    """Return the peer_rate payload, calling the tool if the model never did."""
    for step in trace:
        if step["tool"] == "peer_rate":
            return step["evidence_id"], json.loads(evidence[step["evidence_id"]])
    ev = f"EV-{len(evidence)}"
    user = ledger.entries.at[case, "user"]
    result = harness_tools.peer_rate(ledger, case, user)
    payload = {"evidence_id": ev, **result}
    evidence[ev] = json.dumps(payload, default=str)
    trace.append({"tool": "peer_rate", "args": {"user": user}, "evidence_id": ev, "forced": True})
    return ev, payload


def matched_rates(payload, rules):
    ratios = payload.get("ratio_to_median") or {}
    own = payload.get("self") or {}
    rows = []
    for rule, key in RATE_FOR_RULE.items():
        if rule not in rules:
            continue
        raw = ratios.get(key)
        try:
            ratio = float(raw) if raw is not None else None
        except (TypeError, ValueError):
            ratio = None
        rows.append({
            "rate": key,
            "ratio": ratio,
            "ratio_text": None if raw is None else str(raw),
            "self_text": None if own.get(key) is None else str(own[key]),
        })
    return rows


def above_clearance(rows):
    return any(row["ratio"] is not None and row["ratio"] > CLEARANCE_RATIO for row in rows)


def quoted_ratio(rows):
    for row in rows:
        if row["ratio_text"]:
            return row["ratio_text"], row["rate"]
    for row in rows:
        if row["self_text"]:
            return row["self_text"], row["rate"]
    return None, None


def overturn_clearance(finding, rows, evidence_id):
    quoted, rate = quoted_ratio(rows)
    claim = {"claim": quoted or "", "value": quoted or "", "evidence_id": evidence_id}
    updated = dict(finding)
    updated["verdict"] = "false_alarm"
    updated["risk_type"] = "none"
    updated["claims"] = [claim] + list(finding.get("claims") or [])
    note = f"Clearance rule: {rate or 'the matching rate'} is not above the peer median."
    updated["reasoning"] = (note + " " + str(finding.get("reasoning") or "")).strip()
    return updated


def append_forced(ledger, case, evidence, trace, name, args):
    for step in trace:
        if step["tool"] == name and step.get("args") == args:
            return step["evidence_id"], json.loads(evidence[step["evidence_id"]])
    ev = f"EV-{len(evidence)}"
    result = harness_tools.call(ledger, name, args, case)
    if result is None:
        result = {"error": f"{name} is not available"}
    payload = {"evidence_id": ev, **result}
    evidence[ev] = json.dumps(payload, default=str)
    trace.append({"tool": name, "args": args, "evidence_id": ev, "forced": True})
    return ev, payload


def other_signal(evidence, trace):
    """A rare account or a broken link, which a normal timing rate does not explain."""
    notes = []
    for step in trace:
        if step["tool"] not in ("account_rarity", "linkage_check"):
            continue
        payload = json.loads(evidence[step["evidence_id"]])
        if step["tool"] == "account_rarity":
            lines = payload.get("lines")
            if lines is not None and int(lines) < RARE_ACCOUNT_LINES:
                notes.append((step["evidence_id"], str(lines), f"{payload.get('gl_account')} has {lines} lines"))
        if step["tool"] == "linkage_check":
            for comp in payload.get("comparisons") or []:
                try:
                    gap = float(comp.get("amount_gap") or 0)
                except (TypeError, ValueError):
                    gap = 0.0
                shared = comp.get("shared_accounts") or []
                if gap > LINK_AMOUNT_GAP and not shared:
                    notes.append((step["evidence_id"], str(comp.get("amount_gap")),
                                  f"{comp.get('entry_id')} amount gap {comp.get('amount_gap')}"))
    return notes


def hold_exception(finding, evidence_id, quoted, note):
    claim = {"claim": quoted, "value": quoted, "evidence_id": evidence_id}
    updated = dict(finding)
    updated["verdict"] = "audit_exception"
    updated["risk_type"] = "other"
    updated["claims"] = [claim] + list(finding.get("claims") or [])
    updated["reasoning"] = (note + " " + str(finding.get("reasoning") or "")).strip()
    return updated


REVIEW_RESPONSE = {
    "type": "json_schema",
    "json_schema": {
        "name": "audit_review",
        "strict": True,
        "schema": {
            "type": "object", "additionalProperties": False,
            "required": ["decision", "verdict", "risk_type", "confidence", "claims", "reasoning"],
            "properties": {
                "decision": {"type": "string", "enum": ["agree", "overturn"]},
                **FINDING_RESPONSE["json_schema"]["schema"]["properties"],
            },
        },
    },
}

REVIEWER = (
    "You are the Reviewer. An Investigator has examined the flagged entry with read-only tools and returned "
    "a finding. You see the case, every tool result it saw, and its finding; you cannot call tools. "
    "Check three things: every claim is copied from the evidence item it cites; the verdict follows from "
    "the evidence under the procedure above; and no evidence item contradicts it. "
    "Answer decision agree to keep the verdict. Answer overturn only when the evidence shown supports the "
    "other verdict, and then give that verdict with claims copied from the evidence, each with its "
    "evidence_id. Return one JSON object."
)


def review_finding(base_url, model, harness, evidence, finding):
    """The independent Reviewer: a fresh conversation over all evidence and the finding."""
    extra = "\n".join(harness["procedure"])
    system = PROMPTS["v2"] + (("\n\n" + extra) if extra else "") + "\n\n" + REVIEWER
    shown = "\n".join(evidence[key] for key in sorted(evidence, key=lambda k: int(k.split("-")[1])))
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": f"Evidence:\n{shown}\n\nInvestigator finding:\n{json.dumps(finding)}\n"
                                    "Review it and return the JSON. Each claim must be "
                                    "{\"claim\": \"...\", \"evidence_id\": \"EV-k\"}."},
    ]
    resp = post(base_url, {"model": model, "messages": messages, "temperature": 0, "max_tokens": 800,
                           "response_format": REVIEW_RESPONSE})
    text = resp["choices"][0]["message"].get("content") or ""
    review = parse_finding(text)
    if review.get("decision") not in ("agree", "overturn"):
        raise ValueError(f"bad decision {review.get('decision')!r}")
    return review


def apply_review(finding, review, evidence):
    """The final finding after the Reviewer, and whether the Reviewer changed the verdict.

    finding is the Investigator's parsed finding, review the Reviewer's (decision agree or overturn, plus a
    verdict, risk_type, confidence, claims and reasoning), evidence the EV-k -> JSON text map both saw.

    The Reviewer changes the verdict only when it says overturn, gives the other verdict, and backs it with
    at least one claim the gates' traceability rule (numbers_traceable) finds in the evidence. An overturn
    without such a claim is an opinion, not a review, and the Investigator's finding stands. The rule is the
    same in both directions, so the static system has no built-in lean toward flagging or clearing.
    """
    if review["decision"] != "overturn" or review["verdict"] == finding["verdict"]:
        return finding, False
    if not any(numbers_traceable(claim, evidence) for claim in review.get("claims") or []):
        return finding, False
    updated = dict(finding)
    updated["verdict"] = review["verdict"]
    updated["risk_type"] = review.get("risk_type", "other")
    updated["confidence"] = review.get("confidence", finding.get("confidence", 0.5))
    updated["claims"] = list(review.get("claims") or []) + list(finding.get("claims") or [])
    note = "Reviewer overturned: " + str(review.get("reasoning") or "")
    updated["reasoning"] = (note + " Investigator: " + str(finding.get("reasoning") or "")).strip()
    return updated, True


def ask_finding(base_url, model, messages, content):
    messages.append({"role": "user", "content": content})
    resp = post(base_url, {"model": model, "messages": messages, "temperature": 0, "max_tokens": 800,
                           "response_format": FINDING_RESPONSE})
    return parse_finding(resp["choices"][0]["message"].get("content") or "")


def run_case(ledger, case, base_url, model, harness):
    evidence = {"EV-0": json.dumps({"evidence_id": "EV-0", "case": ledger.show(case, with_user=True),
                                    "flagged_by_jet_rules": list(ledger.rules[case])})}
    extra = "\n".join(harness["procedure"])
    instructions = PROMPTS["v2"] + (("\n\n" + extra) if extra else "")
    messages = [
        {"role": "system", "content": instructions},
        {"role": "user", "content": f"Case dossier:\n{evidence['EV-0']}\nInvestigate and give your finding as JSON. Each claim must be {{\"claim\": \"...\", \"evidence_id\": \"EV-k\"}}."},
    ]
    tools = chat_tools(harness)
    trace, started = [], time.time()
    finding = None
    for turn in range(8):
        body = {"model": model, "messages": messages, "temperature": 0, "max_tokens": 1200}
        if turn < 7:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        else:
            body["response_format"] = FINDING_RESPONSE
        resp = post(base_url, body)
        message = resp["choices"][0]["message"]
        calls = message.get("tool_calls") or []
        if not calls:
            if "response_format" not in body:
                messages.append({"role": "assistant", "content": message.get("content") or ""})
                messages.append({"role": "user", "content": "Return the finding again as one JSON object. Each claim must be {\"claim\": \"...\", \"evidence_id\": \"EV-k\"}."})
                resp = post(base_url, {"model": model, "messages": messages, "temperature": 0, "max_tokens": 800,
                                       "response_format": FINDING_RESPONSE})
                message = resp["choices"][0]["message"]
            try:
                finding = parse_finding(message.get("content") or "")
            except (ValueError, json.JSONDecodeError):
                messages.append({"role": "assistant", "content": message.get("content") or ""})
                messages.append({"role": "user", "content": "Reply with one JSON object only. Each claim is {\"claim\", \"evidence_id\"}."})
                continue
            break
        messages.append({"role": "assistant", "content": message.get("content") or "", "tool_calls": calls})
        for call in calls:
            fn = call["function"]
            try:
                args = json.loads(fn["arguments"]) if isinstance(fn["arguments"], str) else fn["arguments"]
            except json.JSONDecodeError:
                args = {}
            ev = f"EV-{len(evidence)}"
            result = call_tool(ledger, fn["name"], args, case, harness)
            evidence[ev] = json.dumps({"evidence_id": ev, **result}, default=str)
            trace.append({"tool": fn["name"], "args": args, "evidence_id": ev})
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": evidence[ev]})
    if finding is None:
        body = {"model": model, "messages": messages + [{"role": "user", "content": "No more tools. Return the JSON finding now."}],
                "temperature": 0, "max_tokens": 800}
        resp = post(base_url, body)
        finding = parse_finding(resp["choices"][0]["message"].get("content") or "")
    rules = set(ledger.rules[case])
    timing = bool(rules & TIMING_RULES)
    used_peer = any(step["tool"] == "peer_rate" for step in trace)
    clearance = {"reviewed": False, "model_verdict": finding["verdict"], "overturned": False, "held": False, "ratios": {}}
    held_verdict = None
    if harness["middleware"].get("hold_for_other_signal") and timing:
        case_view = ledger.show(case, with_user=True)
        accounts = sorted({line["gl_account"] for line in case_view["lines"]})
        for account in accounts:
            append_forced(ledger, case, evidence, trace, "account_rarity", {"gl_account": account})
        append_forced(ledger, case, evidence, trace, "linkage_check", {})
        notes = other_signal(evidence, trace)
        if notes and finding["verdict"] == "false_alarm":
            evidence_id, quoted, note = notes[0]
            shown = "; ".join(item[2] for item in notes)
            try:
                finding = ask_finding(
                    base_url, model, messages,
                    "Reviewer follow-up. The timing rate is not the whole case. "
                    f"Evidence: {shown}. Keep audit_exception when an account has fewer than 30 lines, "
                    "or a related entry has an amount gap above 1 and no shared account. "
                    "Otherwise keep false_alarm. Quote the line count or the amount gap. Return the JSON finding.",
                )
            except (ValueError, json.JSONDecodeError, RuntimeError):
                pass
            clearance["model_verdict"] = finding["verdict"]
            if finding["verdict"] == "false_alarm":
                finding = hold_exception(finding, evidence_id, quoted, "Hold: " + note + ".")
                clearance["held"] = True
                held_verdict = "audit_exception"
        elif notes:
            held_verdict = finding["verdict"]
    if harness["middleware"].get("force_peer_rate") and finding["verdict"] == "false_alarm" and timing and not used_peer and not clearance["held"]:
        ev, _payload = peer_snapshot(ledger, case, evidence, trace)
        finding = ask_finding(
            base_url, model, messages,
            "Reviewer follow-up. peer_rate evidence "
            f"{evidence[ev]}. Keep false_alarm, or overturn to audit_exception only if ratio_to_median "
            "for the fired test is greater than 1. Each claim must be a number copied from that evidence. "
            "Return the JSON finding.",
        )
        clearance["model_verdict"] = finding["verdict"]
    if (harness["middleware"].get("force_clearance") and finding["verdict"] == "audit_exception" and timing
            and not clearance["held"] and not (harness["middleware"].get("hold_for_other_signal") and other_signal(evidence, trace))):
        ev, payload = peer_snapshot(ledger, case, evidence, trace)
        rows = matched_rates(payload, rules)
        shown = ", ".join(
            f"{row['rate']} ratio_to_median {row['ratio_text']}" if row["ratio_text"]
            else f"{row['rate']} has no ratio_to_median"
            for row in rows
        ) or "no timing rate"
        allow = above_clearance(rows)
        instruction = (
            "Reviewer follow-up. You returned audit_exception on a weekend, off-hours, or late posting. "
            f"peer_rate evidence {evidence[ev]}. Matching rates: {shown}. "
            "That flag is a false alarm unless ratio_to_median for a fired test is greater than 1. "
        )
        instruction += (
            "A matching ratio is above the median, so you may keep audit_exception. "
            if allow else
            "No matching ratio is above the median, so return false_alarm. "
        )
        instruction += "Each claim must be a number copied from the evidence, with its evidence_id. Return the JSON finding."
        try:
            finding = ask_finding(base_url, model, messages, instruction)
        except (ValueError, json.JSONDecodeError, RuntimeError):
            pass
        clearance["reviewed"] = True
        clearance["model_verdict"] = finding["verdict"]
        clearance["ratios"] = {row["rate"]: row["ratio"] for row in rows}
        if finding["verdict"] == "audit_exception" and not allow:
            finding = overturn_clearance(finding, rows, ev)
            clearance["overturned"] = True
    if harness["middleware"].get("force_clearance") and finding.get("claims"):
        if not any(traceable(claim, evidence) for claim in finding["claims"]):
            try:
                retry = ask_finding(
                    base_url, model, messages,
                    "Your claims are not copied from the evidence. Reply again. Each claim text must be a "
                    "number that appears in a tool result, and evidence_id must be that result's id.",
                )
                if clearance["overturned"] or clearance["held"] or held_verdict:
                    retry["verdict"] = finding["verdict"]
                    retry["risk_type"] = finding.get("risk_type", "other")
                elif harness["middleware"].get("hold_for_other_signal"):
                    retry["verdict"] = finding["verdict"]
                    retry["risk_type"] = finding.get("risk_type", "other")
                if any(traceable(claim, evidence) for claim in retry["claims"]):
                    finding = retry
            except (ValueError, json.JSONDecodeError, RuntimeError):
                pass
    review = {"reviewed": False}
    if harness["middleware"].get("independent_reviewer"):
        review = {"reviewed": True, "investigator_verdict": finding["verdict"], "decision": None,
                  "reviewer_verdict": None, "overturned": False, "error": None}
        try:
            verdict = review_finding(base_url, model, harness, evidence, finding)
            review.update(decision=verdict["decision"], reviewer_verdict=verdict["verdict"])
            finding, review["overturned"] = apply_review(finding, verdict, evidence)
        except (ValueError, json.JSONDecodeError, RuntimeError) as err:
            review["error"] = f"{type(err).__name__}: {err}"[:200]
    return {"entry_id": case, "finding": finding, "turns": len(trace) + 1, "tool_calls": trace,
            "clearance": clearance, "review": review, "no_think": NO_THINK,
            "tokens": {"input": 0, "cached": 0, "output": 0, "reasoning": 0},
            "cost_usd": 0.0, "latency_s": round(time.time() - started, 1), "evidence": evidence,
            "service_tier": "local", "prompt": "v2", "effort": "none", "harness": harness["id"],
            "patches": list(harness["applied"]), "model": model}


def completed_cases(out, ledger, model, patches):
    """Resume only traces made with the same ledger, model, and harness settings."""
    if not out.exists():
        return set()
    done = set()
    with out.open() as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            entry_id = record["entry_id"]
            recorded_patches = record.get("patches")
            if recorded_patches is None:
                # Early Qwen2.5 traces recorded only the bundle name.
                name = record.get("harness")
                recorded_patches = BUNDLES.get(ALIASES.get(name, name))
            if (not entry_id.startswith(f"JE-{ledger}-") or record.get("model") != model
                    or recorded_patches != patches or record.get("no_think", False) != NO_THINK):
                raise SystemExit(f"{out}:{line_no} uses a different ledger, model, patch list, or thinking mode; "
                                 "use a new --out")
            done.add(entry_id)
    return done


def run(args):
    harness = resolve_harness(args.harness, parse_patches(args.patches) if args.patches is not None else None)
    print(f"harness {harness['id']} applied={harness['applied']}", flush=True)
    ledger = Ledger(args.ledger)
    if args.slice:
        cases = slice_cases(args.ledger, 3, 24, ROOT / "runs" / f"slice_{args.ledger}_48.txt")
    elif args.cases:
        cases = (ROOT / args.cases).read_text().split()
    else:
        order = pd.read_parquet(ROOT / "data" / "cases" / args.ledger / "sample_main.parquet").sort_values("case_order")
        cases = order["entry_id"].head(args.n).tolist()
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    done = completed_cases(out, args.ledger, args.model, harness["applied"])
    todo = [case for case in cases if case not in done]
    lock = threading.Lock()

    def work(case):
        try:
            result = run_case(ledger, case, args.base_url, args.model, harness)
        except Exception as err:
            print(f"{case}: {err}", flush=True)
            return
        with lock, out.open("a") as handle:
            handle.write(json.dumps(result, default=str) + "\n")
        print(f"{case} {result['finding']['verdict']:16s} tools={len(result['tool_calls'])} {result['latency_s']}s", flush=True)

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(work, todo))
    if out.exists() and out.read_text().strip():
        print("--- score ---")
        score(argparse.Namespace(ledger=args.ledger, out=args.out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cmd", choices=["run", "score"])
    parser.add_argument("--ledger", default="B")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="qwen")
    which = parser.add_mutually_exclusive_group()
    which.add_argument("--harness", default="v0",
                       choices=["v0", "v2", "v3", "v4", "v5", "v_peer", "v_share", "v_conflict", "v_clear", "v_account",
                                "v_reviewer"])
    which.add_argument("--patches", default=None,
                       help="comma-separated patch ids applied in order on the base harness, e.g. "
                            "peer_rate,money_trail; the loop uses this to run accepted patches plus one proposal")
    parser.add_argument("--n", type=int, default=48)
    parser.add_argument("--slice", action="store_true", help="frozen 3-per-marking plus 24 normals, seed 6220")
    parser.add_argument("--cases", default=None)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out", default="runs/openai_v2.jsonl")
    parser.add_argument("--no-think", action="store_true", help="Qwen3: no thinking block (chat template)")
    ns = parser.parse_args()
    NO_THINK = ns.no_think
    run(ns) if ns.cmd == "run" else score(ns)

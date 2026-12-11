"""Zero-shot probe: a single tool-calling Investigator (OpenAI Responses API) on JET candidates.

Leak-closed tools (data/README.md): only the case entry shows a `user`; other entries are
returned without it, and user statistics are aggregates. History tools are as-of the case
entry's entered timestamp. Every tool result carries an evidence id for traceability.

  python3.9 agent/probe.py run   --ledger B --n 6 --effort medium --budget 5 --out runs/pilot.jsonl
  python3.9 agent/probe.py score --ledger B --out runs/pilot.jsonl
"""
import argparse
import json
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ENV = ROOT.parent / "project" / ".env"
MODEL = "gpt-6.1-sol"
# USD per 1M tokens; uncached input at the cache-write rate to stay conservative. Flex bills half.
PRICE = {"input": 2.50, "cached": 0.10, "output": 10.0}
MAX_TURNS = 8

INSTRUCTIONS = """You are a senior financial auditor performing journal-entry testing (JET) on the general ledger of a small trading company that buys and sells garden tools (fiscal years 2023-2024, amounts in EUR, double-entry bookkeeping). Each case is one journal entry that an automated JET rule flagged. JET rules flag many legitimate entries.

Decide from evidence you gather with the read-only tools whether the entry is an `audit_exception` (likely erroneous, unauthorised or fraudulent; needs human follow-up) or a `false_alarm` (consistent with the company's normal posting patterns). History tools only see entries entered on or before the case entry's entered timestamp; related_entries shows entries linked to the case by reference id (users are not shown for other entries).

Every tool result has an evidence_id; the case dossier is EV-0. In the final answer, each claim must quote a value exactly as it appears in the cited evidence. Keep reasoning under 80 words."""

PROCEDURE = """

Investigation procedure:
1. Identify what triggered the JET rule(s) and what would make this entry legitimate.
2. Check whether this user normally makes this kind of posting: accounts and debit/credit side, weekday and hour, entry delay. Compare the user's rate with other users' rates (account_profile lists users per account). A handful of earlier occurrences does not establish a normal pattern; earlier occurrences may be exceptions too.
3. Check the amount against the account's distribution.
4. Check consistency with related entries: amounts, accounts, dates and descriptions should fit one business transaction (invoice, payment, credit note, reversal).
5. Conclude audit_exception when the entry departs from the established patterns of its user, account or related transaction in a way the evidence does not explain. Do not clear an entry only because similar entries occurred before; weigh how rare they are."""
PROMPTS = {"v1": INSTRUCTIONS, "v2": INSTRUCTIONS + PROCEDURE}

FINDING_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["verdict", "risk_type", "confidence", "claims", "reasoning"],
    "properties": {
        "verdict": {"type": "string", "enum": ["audit_exception", "false_alarm"]},
        "risk_type": {"type": "string", "enum": ["unusual_user", "unusual_account", "timing", "amount",
                                                 "linkage", "other", "none"]},
        "confidence": {"type": "number"},
        "claims": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["field", "value", "evidence_id"],
            "properties": {"field": {"type": "string"}, "value": {"type": "string"},
                           "evidence_id": {"type": "string"}}}},
        "reasoning": {"type": "string"},
    },
}


def tool(name, description, **params):
    return {"type": "function", "name": name, "description": description, "strict": True,
            "parameters": {"type": "object", "additionalProperties": False,
                           "required": list(params), "properties": params}}


TOOLS = [
    tool("user_profile", "Aggregate posting history of a user: accounts used, weekdays, hours, entry delays, amounts.",
         user={"type": "string"}),
    tool("account_profile", "Aggregate history of a GL account: amount distribution, users, debit/credit, weekdays, hours.",
         gl_account={"type": "string"}),
    tool("user_account_frequency", "How often a user has posted to a GL account compared with other users.",
         user={"type": "string"}, gl_account={"type": "string"}),
    tool("amount_percentile", "Where an amount ranks among historical lines on a GL account.",
         gl_account={"type": "string"}, amount={"type": "number"}),
    tool("related_entries", "Entries linked to the case entry through reference ids (invoice, payment, credit note, reversal). Users are omitted.",),
]
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def hour_bucket(hours):
    return pd.cut(hours, [-1, 7, 17, 24], labels=["before 08:00", "08:00-17:59", "18:00 or later"])


class Ledger:
    def __init__(self, name):
        lines = pd.read_parquet(DATA / "runtime" / name / "ledger.parquet")
        lines["amount"] = lines["amount"].astype(float)
        lines["document_date"] = pd.to_datetime(lines["document_date"])
        lines["delay_days"] = (lines["entered_date"] - lines["document_date"]).dt.days
        self.lines = lines
        self.entries = lines.groupby("entry_id").agg(
            user=("user", "first"), entered=("entered_date", "first"), ref=("ref_entry_id", "first"),
            delay=("delay_days", "first"), max_amount=("amount", "max"))
        self.children = lines.dropna(subset=["ref_entry_id"]).groupby("ref_entry_id")["entry_id"].unique()
        # entry ids are numbered in entry-time order, so "as of t" is a prefix of both tables
        assert lines["entered_date"].is_monotonic_increasing and self.entries["entered"].is_monotonic_increasing
        cand = pd.read_parquet(DATA / "cases" / name / "candidates.parquet")
        self.rules = dict(zip(cand["entry_id"], cand["jet_rules"]))

    def show(self, entry_id, with_user):
        ids = self.lines["entry_id"]
        rows = self.lines.iloc[ids.searchsorted(entry_id, "left"): ids.searchsorted(entry_id, "right")]
        cols = ["line_no", "gl_account", "gl_account_name", "amount", "cd_flag", "tax_rate", "text"]
        first = rows.iloc[0]
        head = {"entry_id": entry_id, "document_date": f"{first.document_date:%Y-%m-%d}",
                "posting_date": str(first.posting_date),
                "entered": f"{first.entered_date:%Y-%m-%d %H:%M:%S} ({WEEKDAYS[first.entered_date.weekday()]})",
                "entry_delay_days": int(first.delay_days), "ref_entry_id": first.ref_entry_id}
        if with_user:
            head["user"] = first.user
        head["lines"] = [{c: (f"{v:.2f}" if c == "amount" else v) for c, v in r.items()}
                         for r in rows[cols].to_dict("records")]
        return head

    def run(self, name, args, case):
        t = self.entries.at[case, "entered"]
        hist = self.lines.iloc[: self.lines["entered_date"].searchsorted(t, side="right")]
        ent = self.entries.iloc[: self.entries["entered"].searchsorted(t, side="right")]
        if name == "user_profile":
            mine, e = hist[hist["user"] == args["user"]], ent[ent["user"] == args["user"]]
            if e.empty:
                return {"user": args["user"], "entries": 0}
            return {"user": args["user"], "entries": len(e), "first_entered": f"{e['entered'].min():%Y-%m-%d}",
                    "lines_by_account": mine["gl_account"].value_counts().head(12).to_dict(),
                    "entries_by_weekday": {WEEKDAYS[k]: int(v) for k, v in e["entered"].dt.weekday.value_counts().sort_index().items()},
                    "entries_by_hour": hour_bucket(e["entered"].dt.hour).value_counts().to_dict(),
                    "entries_by_delay_days": pd.cut(e["delay"], [-999, 9, 29, 9999], labels=["<=9", "10-29", ">29"]).value_counts().to_dict(),
                    "max_line_amount_quantiles": {q: f"{e['max_amount'].quantile(p):.2f}" for q, p in [("p50", .5), ("p90", .9), ("p99", .99), ("max", 1)]}}
        if name == "account_profile":
            acc = hist[hist["gl_account"] == args["gl_account"]]
            if acc.empty:
                return {"gl_account": args["gl_account"], "lines": 0}
            return {"gl_account": args["gl_account"], "name": acc["gl_account_name"].iloc[0], "lines": len(acc),
                    "amount_quantiles": {q: f"{acc['amount'].quantile(p):.2f}" for q, p in [("p50", .5), ("p90", .9), ("p99", .99), ("max", 1)]},
                    "lines_by_cd_flag": acc["cd_flag"].value_counts().to_dict(),
                    "lines_by_user": acc["user"].value_counts().to_dict(),
                    "lines_by_weekday": {WEEKDAYS[k]: int(v) for k, v in acc["entered_date"].dt.weekday.value_counts().sort_index().items()},
                    "lines_by_hour": hour_bucket(acc["entered_date"].dt.hour).value_counts().to_dict()}
        if name == "user_account_frequency":
            acc = hist[hist["gl_account"] == args["gl_account"]]
            mine = acc[acc["user"] == args["user"]]
            return {"user": args["user"], "gl_account": args["gl_account"], "user_lines": len(mine),
                    "user_lines_by_cd_flag": mine["cd_flag"].value_counts().to_dict(),
                    "all_lines": len(acc), "user_share": f"{len(mine) / max(len(acc), 1):.4f}",
                    "users_on_account": int(acc["user"].nunique())}
        if name == "amount_percentile":
            acc = hist[hist["gl_account"] == args["gl_account"]]["amount"]
            return {"gl_account": args["gl_account"], "amount": f"{args['amount']:.2f}", "lines": len(acc),
                    "share_of_lines_at_or_below": f"{(acc <= args['amount']).mean():.4f}" if len(acc) else None,
                    "lines_at_or_above": int((acc >= args["amount"]).sum())}
        if name == "related_entries":
            parent = self.entries.at[case, "ref"]
            ids = set(self.children.get(case, []))
            if isinstance(parent, str):
                ids |= {parent, *self.children.get(parent, [])}
            ids.discard(case)
            return {"case_entry_id": case, "related": [self.show(i, with_user=False) for i in sorted(ids)]}
        return {"error": f"unknown tool {name}"}


class Budget:
    def __init__(self, cap):
        self.cap, self.spent, self.lock = cap, 0.0, threading.Lock()

    def charge(self, usage, tier):
        cached = usage.get("input_tokens_details", {}).get("cached_tokens", 0)
        cost = ((usage["input_tokens"] - cached) * PRICE["input"] + cached * PRICE["cached"]
                + usage["output_tokens"] * PRICE["output"]) / 1e6 * (0.5 if tier == "flex" else 1.0)
        with self.lock:
            self.spent += cost
        return cost


def api(body, key):
    for attempt in range(6):
        req = urllib.request.Request("https://api.openai.com/v1/responses", data=json.dumps(body).encode(),
                                     headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        try:
            return json.load(urllib.request.urlopen(req, timeout=900))
        except urllib.error.HTTPError as err:
            detail = err.read().decode()[:500]
            if err.code not in (408, 429, 500, 502, 503, 504) or attempt == 5:
                raise RuntimeError(f"HTTP {err.code}: {detail}")
        except (urllib.error.URLError, TimeoutError):
            if attempt == 5:
                raise
        time.sleep(min(60, 4 * 2 ** attempt))


def run_case(ledger, case, key, budget, effort, tier, prompt):
    evidence = {"EV-0": json.dumps({"evidence_id": "EV-0", "case": ledger.show(case, with_user=True),
                                    "flagged_by_jet_rules": list(ledger.rules[case])})}
    body = {"model": MODEL, "instructions": PROMPTS[prompt], "tools": TOOLS, "store": True,
            "reasoning": {"effort": effort}, "service_tier": tier, "max_output_tokens": 32000,
            "text": {"format": {"type": "json_schema", "name": "audit_finding", "schema": FINDING_SCHEMA, "strict": True}},
            "input": [{"role": "user", "content": f"Case dossier:\n{evidence['EV-0']}\nInvestigate and give your finding."}]}
    trace, cost, tokens, started = [], 0.0, {"input": 0, "cached": 0, "output": 0, "reasoning": 0}, time.time()
    for turn in range(MAX_TURNS + 1):
        if turn == MAX_TURNS:
            body["tool_choice"] = "none"
        resp = api(body, key)
        usage = resp["usage"]
        cost += budget.charge(usage, resp.get("service_tier", tier))
        tokens["input"] += usage["input_tokens"]
        tokens["cached"] += usage.get("input_tokens_details", {}).get("cached_tokens", 0)
        tokens["output"] += usage["output_tokens"]
        tokens["reasoning"] += usage.get("output_tokens_details", {}).get("reasoning_tokens", 0)
        calls = [o for o in resp["output"] if o["type"] == "function_call"]
        if not calls:
            text = next(c["text"] for o in resp["output"] if o["type"] == "message" for c in o["content"]
                        if c["type"] == "output_text")
            finding = json.loads(text)
            break
        outputs = []
        for call in calls:
            ev = f"EV-{len(evidence)}"
            result = ledger.run(call["name"], json.loads(call["arguments"]), case)
            evidence[ev] = json.dumps({"evidence_id": ev, **result}, default=str)
            trace.append({"tool": call["name"], "args": call["arguments"], "evidence_id": ev})
            outputs.append({"type": "function_call_output", "call_id": call["call_id"], "output": evidence[ev]})
        body["input"], body["previous_response_id"] = outputs, resp["id"]
    return {"entry_id": case, "finding": finding, "turns": turn + 1, "tool_calls": trace, "tokens": tokens,
            "cost_usd": round(cost, 5), "latency_s": round(time.time() - started, 1), "evidence": evidence,
            "service_tier": resp.get("service_tier"), "prompt": prompt, "effort": effort}


def claim_text(claim):
    """Quoted text from a claim. GPT uses `value`; Qwen used `claim`."""
    if not isinstance(claim, dict):
        return ""
    return str(claim.get("value") or claim.get("claim") or "").strip()


def traceable(claim, evidence):
    if not isinstance(claim, dict):
        return False
    text = evidence.get(claim.get("evidence_id"))
    if text is None:
        return False
    value = claim_text(claim).replace(",", "")
    if not value:
        return False
    if re.fullmatch(r"-?\d+(\.\d+)?", value):
        return any(abs(float(n) - float(value)) < 0.006 for n in re.findall(r"-?\d+(?:\.\d+)?", text))
    return value.lower() in text.lower()


# Scoring rule for the gates (issue #2 item 8). traceable() above stays as it is:
# probe_openai.py's force_clearance retry calls it during a run, so changing it
# would change new runs and break comparison with the committed ones.
NUMBER = re.compile(r"\d+(?:\.\d+)?")  # unsigned: "2023-01-02" must not yield -01, -02


def claim_numbers(text):
    """Numbers in a claim's text. Thousands separators go first, so "7,369" is 7369."""
    return [float(n) for n in NUMBER.findall(re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text))]


def evidence_numbers(text):
    """Numbers in an evidence text, tokenized: "3556.67" is one number and never matches 6.6."""
    return [float(n) for n in NUMBER.findall(text)]


def number_supported(x, numbers):
    """Is one number from a claim backed by the numbers in its cited evidence?

    Backed means equal to an evidence number (the old 0.006 tolerance), or the same
    number written as a percent: "18.21%" for a rate of 0.1821. Ratios the model
    computed itself are not accepted: with dozens of numbers per evidence text,
    almost any small value is some a / b by chance.
    """
    for n in numbers:
        if abs(n - x) < 0.006 or abs(n - x / 100) < 0.0006:
            return True
    return False


def numbers_traceable(claim, evidence):
    """Every number in the claim must be backed by the cited evidence, whether the
    claim is a bare value ("4.64") or a sentence ("510 out of 7369 entries").
    A claim with no numbers must appear verbatim, as in traceable()."""
    if not isinstance(claim, dict):
        return False
    text = evidence.get(claim.get("evidence_id"))
    if text is None:
        return False
    value = claim_text(claim)
    if not value:
        return False
    found = claim_numbers(value)
    if not found:
        return value.lower() in text.lower()
    numbers = evidence_numbers(text)
    return all(number_supported(x, numbers) for x in found)


def run(args):
    key = next(line.split("=", 1)[1].strip().strip("'\"") for line in ENV.read_text().splitlines()
               if line.startswith("OPENAI_KEY="))
    ledger = Ledger(args.ledger)
    if args.cases:  # explicit case list (e.g. label-agnostic teacher cases), one entry id per line
        order = pd.DataFrame({"entry_id": (ROOT / args.cases).read_text().split()})
    else:
        order = pd.read_parquet(DATA / "cases" / args.ledger / "sample_main.parquet").sort_values("case_order")
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["entry_id"] for l in out.read_text().splitlines()} if out.exists() else set()
    todo = [c for c in order["entry_id"][: args.n] if c not in done]
    budget, lock = Budget(args.budget), threading.Lock()

    def work(case):
        if budget.spent + args.reserve > budget.cap:
            return
        try:
            result = run_case(ledger, case, key, budget, args.effort, args.tier, args.prompt)
        except Exception as err:  # keep the batch going; the case is retried on resume
            print(f"{case}: {err}", flush=True)
            return
        with lock, out.open("a") as f:
            f.write(json.dumps(result, default=str) + "\n")
        print(f"{case} {result['finding']['verdict']:15s} turns={result['turns']} ${result['cost_usd']:.3f} "
              f"spent=${budget.spent:.2f}", flush=True)

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(work, todo))
    print(f"run spent ${budget.spent:.2f} (estimate, {args.tier} tier)")


def score(args):
    results = [json.loads(l) for l in (ROOT / args.out).read_text().splitlines()]
    labels = pd.read_parquet(DATA / "heldout" / args.ledger / "labels.parquet").set_index("entry_id")
    cand = labels[labels["is_jet_candidate"]]
    df = pd.DataFrame({"entry_id": [r["entry_id"] for r in results],
                       "flag": [r["finding"]["verdict"] == "audit_exception" for r in results],
                       "cost": [r["cost_usd"] for r in results], "turns": [r["turns"] for r in results],
                       "latency": [r["latency_s"] for r in results],
                       "reasoning": [r["tokens"]["reasoning"] for r in results]}).join(
        labels[["label", "marking", "linked_user_mismatch"]], on="entry_id")
    # the evaluated cases are a prefix of case_order: weight each stratum back to the candidate pool
    n_anom, n_norm = (df["label"] == 1).sum(), (df["label"] == 0).sum()
    w_anom, w_norm = (cand["label"] == 1).sum() / n_anom, (cand["label"] == 0).sum() / n_norm
    tp, fp = (df["flag"] & (df["label"] == 1)).sum(), (df["flag"] & (df["label"] == 0)).sum()
    recall = tp / n_anom
    precision = tp * w_anom / (tp * w_anom + fp * w_norm) if tp + fp else float("nan")
    claims = [(c, r["evidence"]) for r in results for c in r["finding"]["claims"]]
    untraceable = np.mean([not traceable(c, ev) for c, ev in claims]) if claims else float("nan")
    unbacked = np.mean([not numbers_traceable(c, ev) for c, ev in claims]) if claims else float("nan")
    print(f"cases={len(df)} (anomalies {n_anom}, normals {n_norm})  cost=${df['cost'].sum():.2f} "
          f"(${df['cost'].mean():.3f}/case)  turns={df['turns'].mean():.1f}  latency p50={df['latency'].median():.0f}s "
          f"p95={df['latency'].quantile(.95):.0f}s  reasoning tokens/case={df['reasoning'].mean():.0f}")
    print(f"within-candidate recall={recall:.3f}  natural-prevalence precision={precision:.3f}  "
          f"sample accuracy={(df['flag'] == (df['label'] == 1)).mean():.3f}  false-positive rate={fp / n_norm:.3f}")
    print(f"review cases per 1,000 candidates={1000 * (tp * w_anom + fp * w_norm) / len(cand):.0f} (JET alone: 1000)  "
          f"untraceable claims={untraceable:.3f} of {len(claims)}  (numbers not in evidence={unbacked:.3f})")
    print("recall by marking:", df[df["label"] == 1].groupby("marking")["flag"].agg(["mean", "size"]).round(2).to_dict("index"))
    print("flag rate by linked_user_mismatch (normals):",
          df[df["label"] == 0].groupby("linked_user_mismatch")["flag"].mean().round(2).to_dict())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["run", "score"])
    p.add_argument("--ledger", default="B")
    p.add_argument("--n", type=int, default=6)
    p.add_argument("--effort", default="medium")
    p.add_argument("--prompt", default="v2", choices=["v1", "v2"])
    p.add_argument("--tier", default="flex")
    p.add_argument("--budget", type=float, default=5.0)
    p.add_argument("--reserve", type=float, default=0.5, help="stop starting cases within this much of the cap")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", default="runs/pilot.jsonl")
    p.add_argument("--cases", default=None, help="run: file of entry ids to run instead of the sample's case order")
    a = p.parse_args()
    run(a) if a.cmd == "run" else score(a)

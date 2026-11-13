"""OpenAI-compatible Investigator. The harness is a composed JSON bundle.

  python3 agent/probe_openai.py run --ledger B --base-url http://127.0.0.1:8000/v1 \\
      --model MODEL --harness v0 --slice --out runs/qwen_v0.jsonl
  python3 agent/probe_openai.py run --harness v_peer --cases runs/slice_B_48.txt --out runs/qwen_v_peer.jsonl

Bundles live in harness/apply.py. v0 is the static Investigator. v_peer adds the
peer-rate tool, the two procedure lines, and the forced Reviewer follow-up.
v_conflict adds the "flag above 2x median" line the risk gate is meant to catch.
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

from probe import Ledger, PROMPTS, TOOLS, score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harness"))
from apply import load_bundle
import tools as harness_tools

TIMING_RULES = {"J3_delayed_10_29d", "J3_very_delayed_gt29d", "J4_non_working_hours", "J4_weekend"}
ALIASES = {"v2": "v0", "v3": "v_peer"}


def resolve_harness(name):
    return load_bundle(ALIASES.get(name, name))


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
    value.setdefault("claims", [])
    value.setdefault("reasoning", "")
    return value


def run_case(ledger, case, base_url, model, harness):
    evidence = {"EV-0": json.dumps({"evidence_id": "EV-0", "case": ledger.show(case, with_user=True),
                                    "flagged_by_jet_rules": list(ledger.rules[case])})}
    extra = "\n".join(harness["procedure"])
    instructions = PROMPTS["v2"] + (("\n\n" + extra) if extra else "")
    messages = [
        {"role": "system", "content": instructions},
        {"role": "user", "content": f"Case dossier:\n{evidence['EV-0']}\nInvestigate and give your finding as JSON with verdict, risk_type, confidence, claims, reasoning."},
    ]
    tools = chat_tools(harness)
    trace, started = [], time.time()
    finding = None
    for turn in range(8):
        body = {"model": model, "messages": messages, "temperature": 0, "max_tokens": 1200}
        if turn < 7:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        resp = post(base_url, body)
        message = resp["choices"][0]["message"]
        calls = message.get("tool_calls") or []
        if not calls:
            try:
                finding = parse_finding(message.get("content") or "")
            except (ValueError, json.JSONDecodeError):
                messages.append({"role": "assistant", "content": message.get("content") or ""})
                messages.append({"role": "user", "content": "Reply with one JSON object only, matching the finding schema. No markdown."})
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
    used_peer = any(step["tool"] == "peer_rate" for step in trace)
    if harness["middleware"].get("force_peer_rate") and finding["verdict"] == "false_alarm" and (rules & TIMING_RULES) and not used_peer:
        ev = f"EV-{len(evidence)}"
        user = ledger.entries.at[case, "user"]
        result = peer_rate(ledger, case, user)
        evidence[ev] = json.dumps({"evidence_id": ev, **result}, default=str)
        trace.append({"tool": "peer_rate", "args": {"user": user}, "evidence_id": ev, "forced": True})
        messages.append({"role": "user", "content": f"Reviewer follow-up. peer_rate evidence {evidence[ev]}. Keep false_alarm or overturn to audit_exception. Return the JSON finding."})
        resp = post(base_url, {"model": model, "messages": messages, "temperature": 0, "max_tokens": 800})
        finding = parse_finding(resp["choices"][0]["message"].get("content") or "")
    return {"entry_id": case, "finding": finding, "turns": len(trace) + 1, "tool_calls": trace,
            "tokens": {"input": 0, "cached": 0, "output": 0, "reasoning": 0},
            "cost_usd": 0.0, "latency_s": round(time.time() - started, 1), "evidence": evidence,
            "service_tier": "local", "prompt": "v2", "effort": "none", "harness": harness["id"], "model": model}


def run(args):
    harness = resolve_harness(args.harness)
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
    done = {json.loads(line)["entry_id"] for line in out.read_text().splitlines()} if out.exists() else set()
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
    parser.add_argument("--harness", default="v0", choices=["v0", "v2", "v3", "v_peer", "v_share", "v_conflict"])
    parser.add_argument("--n", type=int, default=48)
    parser.add_argument("--slice", action="store_true", help="frozen 3-per-marking plus 24 normals, seed 6220")
    parser.add_argument("--cases", default=None)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out", default="runs/openai_v2.jsonl")
    ns = parser.parse_args()
    run(ns) if ns.cmd == "run" else score(ns)

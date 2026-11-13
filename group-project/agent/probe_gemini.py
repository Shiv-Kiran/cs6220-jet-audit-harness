"""Zero-shot probe on Gemini (generateContent REST): same leak-closed tools, prompts, finding schema,
turn cap and record format as probe.py, so `probe.py score` scores its runs unchanged.

  python3.9 agent/probe_gemini.py --ledger B --n 6 --budget 1 --out runs/gemini/pilot.jsonl
  python3.9 agent/probe.py score --ledger B --out runs/gemini/pilot.jsonl
"""
import argparse
import json
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from probe import DATA, FINDING_SCHEMA, MAX_TURNS, PROMPTS, ROOT, TOOLS, Ledger

ENV = ROOT.parents[1] / ".env"  # ~/do_my_homework/.env
MODEL = "gemini-3.8-flash"
# USD per 1M tokens, standard tier through 2026-12-31; output includes thinking. Flex and batch bill half.
PRICE = {"input": 0.75, "cached": 0.075, "output": 3.75}
DECLARATIONS = [{"name": t["name"], "description": t["description"],
                 "parametersJsonSchema": {k: v for k, v in t["parameters"].items() if k != "additionalProperties"}}
                for t in TOOLS]


class Budget:
    def __init__(self, cap):
        self.cap, self.spent, self.lock = cap, 0.0, threading.Lock()

    def charge(self, usage):
        cached = usage.get("cachedContentTokenCount", 0)
        out = usage.get("candidatesTokenCount", 0) + usage.get("thoughtsTokenCount", 0)
        cost = ((usage["promptTokenCount"] - cached) * PRICE["input"] + cached * PRICE["cached"]
                + out * PRICE["output"]) / 1e6 * (0.5 if usage.get("serviceTier") == "flex" else 1.0)
        with self.lock:
            self.spent += cost
        return cost


def api(body, key):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
    for attempt in range(8):
        req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                     headers={"x-goog-api-key": key, "Content-Type": "application/json"})
        try:
            return json.load(urllib.request.urlopen(req, timeout=900))
        except urllib.error.HTTPError as err:
            detail = err.read().decode()[:500]
            if err.code not in (408, 429, 500, 502, 503, 504) or attempt == 7:
                raise RuntimeError(f"HTTP {err.code}: {detail}")
        except OSError:  # URLError, resets and (py3.9) socket.timeout: flex drops connections under load
            if attempt == 7:
                raise
        time.sleep(min(120, 4 * 2 ** attempt))


def run_case(ledger, case, key, budget, effort, tier, prompt):
    evidence = {"EV-0": json.dumps({"evidence_id": "EV-0", "case": ledger.show(case, with_user=True),
                                    "flagged_by_jet_rules": list(ledger.rules[case])})}
    body = {"systemInstruction": {"parts": [{"text": PROMPTS[prompt]}]},
            "contents": [{"role": "user", "parts": [{"text": f"Case dossier:\n{evidence['EV-0']}\nInvestigate and give your finding."}]}],
            "tools": [{"functionDeclarations": DECLARATIONS}], "serviceTier": tier,
            "generationConfig": {"responseMimeType": "application/json", "responseJsonSchema": FINDING_SCHEMA,
                                 "thinkingConfig": {"thinkingLevel": effort}, "maxOutputTokens": 32000}}
    trace, cost, tokens, started = [], 0.0, {"input": 0, "cached": 0, "output": 0, "reasoning": 0}, time.time()
    for turn in range(MAX_TURNS + 1):
        if turn == MAX_TURNS:
            body["toolConfig"] = {"functionCallingConfig": {"mode": "NONE"}}
        resp = api(body, key)
        usage = resp["usageMetadata"]
        cost += budget.charge(usage)
        tokens["input"] += usage["promptTokenCount"]
        tokens["cached"] += usage.get("cachedContentTokenCount", 0)
        tokens["output"] += usage.get("candidatesTokenCount", 0) + usage.get("thoughtsTokenCount", 0)
        tokens["reasoning"] += usage.get("thoughtsTokenCount", 0)
        cand = resp["candidates"][0]
        parts = cand["content"]["parts"]
        calls = [p["functionCall"] for p in parts if "functionCall" in p]
        if not calls:
            text = "".join(p["text"] for p in parts if "text" in p and not p.get("thought"))
            try:
                finding = json.loads(text)
            except json.JSONDecodeError:
                raise RuntimeError(f"finishReason={cand.get('finishReason')} text={text[:200]!r}")
            break
        # stateless API: resend the model turn verbatim (thought signatures included) plus the tool results
        body["contents"].append(cand["content"])
        outputs = []
        for call in calls:
            ev = f"EV-{len(evidence)}"
            result = ledger.run(call["name"], call.get("args", {}), case)
            evidence[ev] = json.dumps({"evidence_id": ev, **result}, default=str)
            trace.append({"tool": call["name"], "args": json.dumps(call.get("args", {})), "evidence_id": ev})
            outputs.append({"functionResponse": {"name": call["name"], "id": call.get("id"),
                                                 "response": json.loads(evidence[ev])}})
        body["contents"].append({"role": "user", "parts": outputs})
    return {"entry_id": case, "finding": finding, "turns": turn + 1, "tool_calls": trace, "tokens": tokens,
            "cost_usd": round(cost, 5), "latency_s": round(time.time() - started, 1), "evidence": evidence,
            "service_tier": usage.get("serviceTier"), "prompt": prompt, "effort": effort, "model": resp.get("modelVersion")}


def run(args):
    key = next(line.split("=", 1)[1].strip().strip("'\"") for line in ENV.read_text().splitlines()
               if line.startswith("GEMINI_API_KEY="))
    ledger = Ledger(args.ledger)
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
        print(f"{case} {result['finding']['verdict']:15s} turns={result['turns']} ${result['cost_usd']:.4f} "
              f"spent=${budget.spent:.2f}", flush=True)

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(work, todo))
    print(f"run spent ${budget.spent:.2f} (estimate, {args.tier} tier)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ledger", default="B")
    p.add_argument("--n", type=int, default=6)
    p.add_argument("--effort", default="medium", choices=["minimal", "low", "medium", "high"])
    p.add_argument("--prompt", default="v2", choices=["v1", "v2"])
    p.add_argument("--tier", default="flex", choices=["flex", "standard"])
    p.add_argument("--budget", type=float, default=5.0)
    p.add_argument("--reserve", type=float, default=0.2, help="stop starting cases within this much of the cap")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", default="runs/gemini/pilot.jsonl")
    run(p.parse_args())

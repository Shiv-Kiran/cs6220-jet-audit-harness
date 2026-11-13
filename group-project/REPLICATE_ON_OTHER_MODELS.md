# Replicating the zero-shot audit probe on other models

This guide shows how to run our journal-entry-testing (JET) experiment on another LLM so that the results line up
with our two existing runs (gpt-6.1-sol and gemini-3.8-flash). Background, full results and design notes are in
[`agent/README.md`](agent/README.md) §2 and [`data/README.md`](data/README.md).

**The experiment in one paragraph.** Each case is one journal entry that a JET rule flagged. A single
"Investigator" agent receives the entry (dossier `EV-0`). It can call five read-only, leak-closed ledger tools
(`user_profile`, `account_profile`, `user_account_frequency`, `amount_percentile`, `related_entries`) for up to
8 turns. It then returns a JSON finding: `audit_exception` or `false_alarm`, plus claims that cite evidence ids.
We score the findings against the generator's held-out labels. The main metrics are within-candidate recall,
false-positive rate, and precision reweighted to the natural 3.3% anomaly prevalence. Only the model changes.
The ledger, tools, prompt, schema, turn cap and scoring stay fixed.

---

## 1. Setup

### 1.1 Files

Run everything from the `group-project/` folder. You need at least these files:

| Path | Why |
|---|---|
| `agent/probe.py` | Ledger tools, prompts, finding schema, turn cap, and the scorer (`probe.py score`) |
| `agent/probe_gemini.py` | Reference adapter for a second API, useful as a template |
| `analysis/compare_probes.py` | Paired comparison tables with confidence intervals |
| `data/runtime/{A,B}/ledger.parquet` | The only data the tools read |
| `data/cases/{A,B}/candidates.parquet`, `sample_main.parquet` | JET candidates and the frozen, shuffled case order |
| `data/heldout/{A,B}/labels.parquet` | Labels. **Only the scorer reads these.** The model and adapter never touch them |
| `runs/B_v2_medium.jsonl`, `runs/gemini/B_v2_medium.jsonl` | Our GPT and Gemini results, for paired comparison |
| `runs/dev_A_*.jsonl`, `runs/gemini/dev_A_*.jsonl` | Our prompt-development runs on ledger A (optional) |

The whole `data/` folder is about 160 MB, mostly `generated/` and `raw/`. Those two folders are not needed to run
the probe. You only need them to rebuild the ledgers; see `data/README.md` → Reproduce.

### 1.2 Python environment

You need Python 3.9 or newer with **`pandas>=1.4,<3`**, `numpy` and `pyarrow`. We do not use any LLM SDK; the
adapters call the APIs over plain HTTP with `urllib`.

```bash
python -m venv .venv && source .venv/bin/activate
pip install "pandas>=1.4,<3" numpy pyarrow
```

Do not use pandas 3. Under pandas 3.0.6, 57 of 481 replayed tool outputs differ from our recorded ones. Missing
reference ids print as `NaN` instead of `null`, and ties in the top-12 account lists sort differently, so the
model would see different evidence. We checked that pandas 1.4.3 (Python 3.9) and pandas 2.3.3 (Python 3.14)
both reproduce all 481 recorded outputs exactly.

### 1.3 Check that your tools match ours (do this first, no API key needed)

This script replays the tool calls recorded for the first 50 ledger-B cases of our GPT run and compares every
output byte for byte:

```bash
python - <<'EOF'
import json, sys
sys.path.insert(0, "agent")
from probe import Ledger

ledger = Ledger("B")
records = [json.loads(line) for line in open("runs/B_v2_medium.jsonl")][:50]
checked = mismatched = 0
for r in records:
    case = r["entry_id"]
    ev0 = json.dumps({"evidence_id": "EV-0", "case": ledger.show(case, with_user=True),
                      "flagged_by_jet_rules": list(ledger.rules[case])})
    pairs = [(ev0, r["evidence"]["EV-0"])]
    for t in r["tool_calls"]:
        got = ledger.run(t["tool"], json.loads(t["args"]), case)
        pairs.append((json.dumps({"evidence_id": t["evidence_id"], **got}, default=str), r["evidence"][t["evidence_id"]]))
    for got, want in pairs:
        checked += 1
        mismatched += got != want
print(f"{checked} tool outputs checked, {mismatched} differ")
EOF
```

Expected output: `481 tool outputs checked, 0 differ`. If anything differs, fix the environment before you spend
money on API calls.

---

## 2. What must stay fixed

These are what make a new model's numbers comparable with ours. **Import them from `probe.py`. Do not copy and
edit them.**

| Component | Where | Rule |
|---|---|---|
| Tools and their outputs | `probe.Ledger.run`, `probe.Ledger.show` | Unchanged. Results are as of the case's entered timestamp. Other entries never show their `user` (this closes the label leak; see `data/README.md` → Known label leaks) |
| Tool definitions | `probe.TOOLS` | Same names, descriptions and parameters. Only translate the wrapper format for your API |
| System prompt | `probe.PROMPTS["v2"]` | The frozen prompt for ledger B. `v1` is used only in the dev-A ablation |
| First user message | `"Case dossier:\n{EV-0}\nInvestigate and give your finding."` | Unchanged |
| Finding schema | `probe.FINDING_SCHEMA` | `verdict`, `risk_type`, `confidence`, `claims[]`, `reasoning` |
| Turn cap | `probe.MAX_TURNS = 8` | On turn 9 tools are disabled (`tool_choice: none`), which forces an answer |
| Cases | `data/cases/<L>/sample_main.parquet`, in `case_order` | Ledger B: all 2,002. Dev ledger A: the first 40 |
| Evidence ids | `EV-0` is the dossier; each tool result gets the next `EV-n` | Each tool result is sent to the model as the exact JSON **string** stored in `evidence`, so the traceability check works |
| Reasoning effort | Medium. GPT used `reasoning.effort=medium`; Gemini used `thinkingLevel=medium` | Use your provider's medium setting, or its default if it has no such setting. Write down which one you used |

**Hygiene rules**

- **Run only on ledgers A and B.** C is reserved for confirming disagreements, and D is the untouched final test.
- **Never tune anything on B.** If your model needs a harness change, for example JSON instructions in the prompt
  because it has no structured output, develop and justify the change on the 40 dev-A cases. Then freeze it and
  report it.
- **Keep the model away from the data.** No code interpreter, file access or web search. It sees the ledger only
  through the five tools.
- **Do not add hints about specific markings** (M1–M8), anomaly users, or account 1200 to the prompt.
- **Don't overwrite our runs.** Write yours under `runs/<model-name>/`.

---

## 3. Choose an adapter

| Your model is served through… | Use |
|---|---|
| An **OpenAI-compatible Chat Completions** endpoint: OpenRouter (which also routes Claude, Llama, Qwen, DeepSeek, Mistral, Grok, …), vLLM, Ollama, Together, Groq, DeepSeek, Mistral, xAI | `agent/probe_chat.py` (code in §4). This is the recommended path |
| The **OpenAI Responses API** (another OpenAI model) | `agent/probe.py run`. Change `MODEL` and `PRICE` at the top. It reads `OPENAI_KEY=` from `../project/.env`; edit `ENV` to point at your own file |
| The **Gemini API** (another Gemini model) | `agent/probe_gemini.py`. Change `MODEL` and `PRICE`. It reads `GEMINI_API_KEY=` from the `.env` two folders above `group-project/`; edit `ENV` if you need to |
| Another **native API** (for example Anthropic Messages) | Copy `probe_gemini.py` and swap in your API's format; checklist in §8.3. Or reach the same model through OpenRouter with `probe_chat.py` |
| A model **without tool calling**, or a model you fine-tuned | Single-turn dossier eval (§7). The protocol differs, so compare only with other §7 numbers |

Every adapter must write the same JSONL record format (see §8.4). That way `probe.py score` and
`compare_probes.py` work unchanged.

---

## 4. `agent/probe_chat.py`: the generic Chat Completions adapter

Save the code below as `agent/probe_chat.py`, next to `probe.py`. It imports the fixed parts from `probe.py`, runs
the same loop as the other two adapters, and writes the same record format. We tested it end to end against a mock
OpenAI-compatible server. That test covered parallel tool calls, empty and malformed arguments, fenced or `<think>`
output, resuming a run, and scoring the result with `probe.py score` and `compare_probes.py`. We have not yet run
it against a real provider, so start with the 6-case pilot (§5).

```python
"""Zero-shot probe on any OpenAI-compatible Chat Completions endpoint (OpenRouter, vLLM, Ollama, DeepSeek,
Together, Groq, Mistral, xAI, ...): same leak-closed tools, prompts, finding schema, turn cap and record
format as probe.py, so `probe.py score` and analysis/compare_probes.py score its runs unchanged.

  export LLM_API_KEY=...
  python agent/probe_chat.py --base-url https://openrouter.ai/api/v1 --model <model-id> \
      --ledger B --n 6 --budget 1 --out runs/<name>/pilot_medium.jsonl
  python agent/probe.py score --ledger B --out runs/<name>/pilot_medium.jsonl
"""
import argparse
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from probe import DATA, FINDING_SCHEMA, MAX_TURNS, PROMPTS, ROOT, TOOLS, Ledger

# USD per 1M tokens for YOUR model (provider price page); only drives the --budget guard
PRICE = {"input": 1.00, "cached": 0.10, "output": 4.00}
CHAT_TOOLS = [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                                "parameters": t["parameters"]}} for t in TOOLS]
JSON_HINT = "\n\nGive the final answer as one JSON object, with no other text, matching this JSON schema:\n"


class Budget:
    def __init__(self, cap):
        self.cap, self.spent, self.lock = cap, 0.0, threading.Lock()

    def charge(self, usage):
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        cost = ((usage.get("prompt_tokens", 0) - cached) * PRICE["input"] + cached * PRICE["cached"]
                + usage.get("completion_tokens", 0) * PRICE["output"]) / 1e6
        with self.lock:
            self.spent += cost
        return cost


def api(base_url, body, key):
    for attempt in range(6):
        req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        try:
            resp = json.load(urllib.request.urlopen(req, timeout=900))
            if "choices" not in resp:  # some gateways return errors with HTTP 200
                raise RuntimeError(f"no choices: {str(resp)[:300]}")
            return resp
        except urllib.error.HTTPError as err:
            detail = err.read().decode()[:500]
            if err.code not in (408, 429, 500, 502, 503, 504) or attempt == 5:
                raise RuntimeError(f"HTTP {err.code}: {detail}")
        except OSError:
            if attempt == 5:
                raise
        time.sleep(min(60, 4 * 2 ** attempt))


def parse_finding(text):
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    match = re.search(r"\{.*\}", text, re.S)  # tolerate ```json fences and stray prose
    finding = json.loads(match.group(0) if match else text)
    missing = set(FINDING_SCHEMA["required"]) - set(finding)
    if missing or finding["verdict"] not in ("audit_exception", "false_alarm"):
        raise RuntimeError(f"invalid finding (missing {sorted(missing)}): {text[:200]!r}")
    return finding


def run_case(ledger, case, key, budget, a):
    evidence = {"EV-0": json.dumps({"evidence_id": "EV-0", "case": ledger.show(case, with_user=True),
                                    "flagged_by_jet_rules": list(ledger.rules[case])})}
    system = PROMPTS[a.prompt] + (JSON_HINT + json.dumps(FINDING_SCHEMA) if a.json_mode != "schema" else "")
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": f"Case dossier:\n{evidence['EV-0']}\nInvestigate and give your finding."}]
    body = {"model": a.model, "messages": messages, "tools": CHAT_TOOLS, "max_tokens": a.max_tokens, **json.loads(a.extra)}
    if a.json_mode == "schema":
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": "audit_finding", "schema": FINDING_SCHEMA, "strict": True}}
    elif a.json_mode == "object":
        body["response_format"] = {"type": "json_object"}
    if a.effort:
        body["reasoning_effort"] = a.effort
    trace, cost, tokens, started = [], 0.0, {"input": 0, "cached": 0, "output": 0, "reasoning": 0}, time.time()
    for turn in range(MAX_TURNS + 1):
        if turn == MAX_TURNS:
            body["tool_choice"] = "none"
        resp = api(a.base_url, body, key)
        usage = resp.get("usage") or {}
        cost += budget.charge(usage)
        tokens["input"] += usage.get("prompt_tokens", 0)
        tokens["cached"] += (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        tokens["output"] += usage.get("completion_tokens", 0)
        tokens["reasoning"] += (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
        msg = resp["choices"][0]["message"]
        calls = msg.get("tool_calls") or []
        if not calls:
            finding = parse_finding(msg.get("content"))
            break
        messages.append({"role": "assistant", "content": msg.get("content"), "tool_calls": calls})
        for call in calls:
            ev = f"EV-{len(evidence)}"
            raw = call["function"].get("arguments") or "{}"
            args = json.loads(raw) if isinstance(raw, str) else raw
            try:
                result = ledger.run(call["function"]["name"], args, case)
            except (KeyError, TypeError, ValueError) as err:  # malformed arguments: let the model retry
                result = {"error": f"invalid arguments for {call['function']['name']}: {err!r}"}
            # the tool message carries the exact evidence string, so probe.py's traceability check applies
            evidence[ev] = json.dumps({"evidence_id": ev, **result}, default=str)
            trace.append({"tool": call["function"]["name"], "args": json.dumps(args), "evidence_id": ev})
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": evidence[ev]})
    else:
        raise RuntimeError("model kept calling tools after tool_choice=none")
    return {"entry_id": case, "finding": finding, "turns": turn + 1, "tool_calls": trace, "tokens": tokens,
            "cost_usd": round(cost, 5), "latency_s": round(time.time() - started, 1), "evidence": evidence,
            "service_tier": None, "prompt": a.prompt, "effort": a.effort or "default",
            "model": resp.get("model", a.model), "json_mode": a.json_mode}


def run(a):
    key = os.environ.get(a.key_env, "none")  # local vLLM / Ollama servers accept any key
    ledger = Ledger(a.ledger)
    order = pd.read_parquet(DATA / "cases" / a.ledger / "sample_main.parquet").sort_values("case_order")
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["entry_id"] for l in out.read_text().splitlines()} if out.exists() else set()
    todo = [c for c in order["entry_id"][: a.n] if c not in done]
    budget, lock = Budget(a.budget), threading.Lock()

    def work(case):
        if budget.spent + a.reserve > budget.cap:
            return
        try:
            result = run_case(ledger, case, key, budget, a)
        except Exception as err:  # keep the batch going; the case is retried on resume
            print(f"{case}: {err}", flush=True)
            return
        with lock, out.open("a") as f:
            f.write(json.dumps(result, default=str) + "\n")
        print(f"{case} {result['finding']['verdict']:15s} turns={result['turns']} ${result['cost_usd']:.4f} "
              f"spent=${budget.spent:.2f}", flush=True)

    with ThreadPoolExecutor(a.workers) as pool:
        list(pool.map(work, todo))
    print(f"run spent ${budget.spent:.2f} (estimate from PRICE)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", required=True, help="e.g. https://openrouter.ai/api/v1 or http://localhost:8000/v1")
    p.add_argument("--model", required=True)
    p.add_argument("--key-env", default="LLM_API_KEY", help="environment variable holding the API key")
    p.add_argument("--ledger", default="B")
    p.add_argument("--n", type=int, default=6)
    p.add_argument("--effort", default=None, help="sent as reasoning_effort; omit to use the model's default")
    p.add_argument("--prompt", default="v2", choices=["v1", "v2"])
    p.add_argument("--json-mode", default="schema", choices=["schema", "object", "prompt"],
                   help="schema = strict json_schema response_format; object/prompt also append the schema to the system prompt")
    p.add_argument("--max-tokens", type=int, default=16000)
    p.add_argument("--extra", default="{}", help="JSON merged into every request body, e.g. '{\"temperature\": 0}'")
    p.add_argument("--budget", type=float, default=5.0)
    p.add_argument("--reserve", type=float, default=0.2, help="stop starting cases within this much of the cap")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", default="runs/chat/pilot.jsonl")
    run(p.parse_args())
```

**Before the first run**

1. Set `PRICE` to your model's prices per 1M tokens. The `--budget` guard uses it to stop starting new cases;
   the provider's billing page is the authoritative number.
2. Put the key in an environment variable (`export LLM_API_KEY=...`, or choose another name with `--key-env`).
   Never commit keys.
3. Choose `--json-mode`:
   - `schema` (default): strict JSON-schema output. This is what GPT and Gemini used.
   - `object`: JSON mode plus the schema in the system prompt.
   - `prompt`: the schema in the system prompt only.

   If the provider rejects `response_format` together with `tools`, fall back to `object` or `prompt`. Both
   change the system prompt, so report the mode you used. Every record stores it as `json_mode`.
4. Reasoning effort:
   - `--effort medium` sends `reasoning_effort: "medium"`. That is the OpenAI-style field.
   - Providers that name it differently take it through `--extra`, e.g. OpenRouter's
     `--extra '{"reasoning": {"effort": "medium"}}'`.
   - Leave both out for models that don't reason.
   - Don't change `temperature` unless the provider requires it. We used each API's default.
5. If the provider limits output tokens, lower `--max-tokens`. GPT used 32,000; a case rarely needs more than a
   few thousand.

---

## 5. Run protocol (the same steps we followed)

Run from `group-project/`. Each command resumes: rerunning it skips cases already in `--out`, and failed cases
are printed and retried on the next run. Replace `<name>` with a short model tag, for example `qwen3`.

```bash
export LLM_API_KEY=...
BASE=https://openrouter.ai/api/v1   # or http://localhost:8000/v1 for vLLM
MODEL=<provider-model-id>

# Step 1. Pilot: the first 6 ledger-B cases. Check the format, cost per case and latency
python agent/probe_chat.py --base-url $BASE --model $MODEL --effort medium --ledger B --n 6 --budget 1 \
    --out runs/<name>/pilot_medium.jsonl
python agent/probe.py score --ledger B --out runs/<name>/pilot_medium.jsonl

# Step 2 (optional). Prompt sensitivity on the 40 dev-A cases, matching our v1 / v2 / high-effort table
python agent/probe_chat.py --base-url $BASE --model $MODEL --ledger A --n 40 --prompt v1 --effort medium --budget 2 --out runs/<name>/dev_A_v1_medium.jsonl
python agent/probe_chat.py --base-url $BASE --model $MODEL --ledger A --n 40 --prompt v2 --effort medium --budget 2 --out runs/<name>/dev_A_v2_medium.jsonl
python agent/probe_chat.py --base-url $BASE --model $MODEL --ledger A --n 40 --prompt v2 --effort high   --budget 2 --out runs/<name>/dev_A_v2_high.jsonl
python agent/probe.py score --ledger A --out runs/<name>/dev_A_v2_medium.jsonl     # and likewise for the others

# Step 3. Validation: all 2,002 ledger-B cases with the frozen config (v2, medium effort)
python agent/probe_chat.py --base-url $BASE --model $MODEL --ledger B --n 2100 --prompt v2 --effort medium \
    --budget 25 --workers 16 --out runs/<name>/B_v2_medium.jsonl

# Step 4 (optional). Effort ablation on the first 300 ledger-B cases
python agent/probe_chat.py --base-url $BASE --model $MODEL --ledger B --n 300 --prompt v2 --effort high \
    --budget 10 --workers 16 --out runs/<name>/B300_v2_high.jsonl
```

**Before Step 3, size the run.** Our runs averaged per case:

| | Input tokens | Output tokens (incl. reasoning) | Requests (turns) | Tool calls |
|---|---|---|---|---|
| gpt-6.1-sol | 3,980 | 646 | 2.2 | 8.4 |
| gemini-3.8-flash | 8,626 | 1,634 | 4.3 | 4.6 |

So all 2,002 cases come to roughly 8–17M input tokens, 1.3–3.3M output tokens and 4,400–8,700 requests.
Check your provider's **daily request cap** before you start. Gemini's paid tier stopped us at 1,632 cases
(10,000 requests per model per day). If you hit a cap, rerun the same command after the cap resets.
`case_order` is shuffled, so a partial run is still a fair sample, and `compare_probes.py` compares models on
the cases they have in common.

**How many workers.** We used 16 for GPT and 32 for Gemini. Reduce the number if you see many 429 errors.

---

## 6. Score and compare

```bash
# Metrics for one run
python agent/probe.py score --ledger B --out runs/<name>/B_v2_medium.jsonl

# Head-to-head against our runs on the cases all of them share
python analysis/compare_probes.py --ledger B gpt=runs/B_v2_medium.jsonl gemini=runs/gemini/B_v2_medium.jsonl <name>=runs/<name>/B_v2_medium.jsonl

# Paired agreement / McNemar test / union ensemble (exactly two runs)
python analysis/compare_probes.py --ledger B gpt=runs/B_v2_medium.jsonl <name>=runs/<name>/B_v2_medium.jsonl
```

**What `probe.py score` reports**

- **Run cost and speed:** cases, cost, turns, p50/p95 latency, reasoning tokens.
- **Within-candidate recall:** exact, because every anomalous candidate is in the sample.
- **Natural-prevalence precision:** each stratum is reweighted to the full candidate pool.
- **False-positive rate.**
- **Review cases per 1,000 candidates:** JET alone is 1,000.
- **Untraceable claims:** claims whose quoted value does not appear in the cited evidence.
- **Recall by marking:** M1–M8.
- **Flag rate on normals,** split by `linked_user_mismatch`.

**What `compare_probes.py` adds**

- Wilson and bootstrap confidence intervals.
- Recall per JET rule and lift over the rule's base rate.
- Risk types of misses and false positives.
- With exactly two runs: paired agreement.

**Our reference numbers** (ledger B, v2 prompt, medium effort, Flex tier)

| | gpt-6.1-sol (2,002 cases) | gemini-3.8-flash (1,632 cases) |
|---|---|---|
| Within-candidate recall | 0.485 | 0.148 |
| False-positive rate | 0.182 | 0.052 |
| Precision at natural prevalence (JET alone: 0.033) | 0.084 | 0.089 |
| Review cases per 1,000 candidates | 193 | 55 |
| Recall M1 / M2 / M3 / M4 / M5 / M6 / M7 / M8 | .57 / .15 / .22 / 1.0 / 1.0 / .16 / .81 / 1.0 | .60 / .11 / .09 / .06 / .12 / .05 / .05 / 1.0 |
| Cost per case, p50 latency | $0.007, 16 s | $0.0063, 85 s |

On the 40 dev-A cases, recall and false-positive rate were:

| Config | gpt-6.1-sol | gemini-3.8-flash |
|---|---|---|
| v1, medium | 0.18 / 0.17 | 0.12 / 0.04 |
| v2, medium | 0.65 / 0.17 | 0.12 / 0.17 |
| v2, high | 0.65 / 0.22 | 0.24 / 0.13 |

**What to send back**

- The `runs/<name>/*.jsonl` files.
- The exact commands you ran.
- The provider, model id and date.
- `PRICE`, `--json-mode`, the effort setting and any `--extra`.
- How many cases never produced a valid finding (see §8.1).
- Any change you made to the adapter.

---

## 7. Models without tool calling: single-turn dossier eval

`sft/eval_B.jsonl` holds the same 2,002 B cases flattened into one prompt each. The tool outputs are precomputed
into a dossier, and the answer is the short JSON `{"verdict", "risk_type"}`. We built this file for fine-tuning
open-weight models (`agent/README.md` §3), but any chat model can be scored on it.

**Send only `system` and `instruction` to the model.** The `output` field is the label.

```bash
python - <<'EOF'
import json, os, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

BASE, MODEL, OUT = "http://localhost:8000/v1", "<model-id>", "runs/<name>/eval_B_preds.jsonl"
rows = [json.loads(line) for line in open("sft/eval_B.jsonl")]

def generate(r):
    body = {"model": MODEL, "messages": [{"role": "system", "content": r["system"]},
                                         {"role": "user", "content": r["instruction"]}]}  # never send r["output"]
    for attempt in range(5):
        req = urllib.request.Request(BASE + "/chat/completions", json.dumps(body).encode(),
                                     {"Authorization": "Bearer " + os.environ.get("LLM_API_KEY", "none"),
                                      "Content-Type": "application/json"})
        try:
            text = json.load(urllib.request.urlopen(req, timeout=600))["choices"][0]["message"]["content"] or ""
            return {"entry_id": r["entry_id"], "output": text.split("</think>")[-1]}  # drop visible reasoning
        except (OSError, KeyError) as err:
            print(r["entry_id"], err, flush=True)
            time.sleep(2 ** attempt)
    return None  # left out; score_predictions.py counts it as unparseable

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with ThreadPoolExecutor(16) as pool, open(OUT, "w") as f:
    for pred in pool.map(generate, rows):
        if pred:
            f.write(json.dumps(pred) + "\n")
EOF
python agent/score_predictions.py runs/<name>/eval_B_preds.jsonl
```

Each request is retried up to 5 times. Cases that still fail are left out of the file.
`score_predictions.py` counts missing or unparseable outputs as `false_alarm` and reports how many there were.

This mode differs from the agent probe: the model gets precomputed evidence, cannot choose which tools to call,
and gives no claims. Compare its numbers only with other single-turn runs, not with the table in §6.

---

## 8. Gotchas and reference

### 8.1 Failures and missing cases

- A case that errors (HTTP error, bad JSON, missing schema fields) is printed and not written. It is retried on
  the next run of the same command.
- If some cases never succeed, report how many there are. The scorer only sees cases that have records.
- For a fair comparison, use `compare_probes.py`, which restricts all runs to the cases they have in common.

### 8.2 Provider quirks we hit

- **Tool results sent as JSON objects.** Gemini's API re-sorts the keys of JSON-object tool results. Gemini then
  quoted the reordered dicts, so the strict substring check reported 3.5% untraceable claims, an artifact of the
  API. Send tool results as strings wherever the API allows it. `probe_chat.py` does.
- **Slow or overloaded discount tiers.** Gemini's Flex tier sometimes returned 503s and sometimes hung requests
  until the 900 s timeout. The retry loop handles both; rerun to pick up any cases that still failed.
- **Reasoning content in follow-up turns.** Some reasoning models require their reasoning field (or signature) to
  be echoed back on the next turn; others reject it. `probe_chat.py` sends back only `content` and `tool_calls`.
  If the provider complains, add the field it names to the assistant message in `run_case`.
- **Tool argument validation.** The GPT harness used strict tool schemas. `probe_chat.py` does not, for
  compatibility, so a malformed call becomes an `{"error": ...}` evidence item and the model can retry.

### 8.3 Writing a native adapter for another API

Copy `agent/probe_gemini.py` and change only these parts:

- **Tools.** Translate each entry of `probe.TOOLS` (`name`, `description`, `parameters`) into the API's
  function/tool declaration. For Anthropic, `parameters` becomes `input_schema`.
- **Loop.** Send the system prompt and the first user message. While the response contains tool calls:
  1. Append the assistant turn verbatim, including any thinking blocks or signatures.
  2. Run `ledger.run(name, args, case)` for each call.
  3. Store `json.dumps({"evidence_id": ev, **result}, default=str)` under `evidence[ev]`.
  4. Return that string as the tool result. For Anthropic this is a `tool_result` block that carries the
     `tool_use_id`.
- **Turn cap.** On turn `MAX_TURNS`, disable tools (the API's `tool_choice` / `none` equivalent).
- **Final answer.** Request JSON-schema output if the API supports it. Otherwise append the schema to the
  system prompt, as `probe_chat.py --json-mode prompt` does. Parse the JSON into `finding`.
- **Usage and cost.** Map the API's usage fields into `tokens = {input, cached, output, reasoning}` and estimate
  the cost.

### 8.4 Record format (one JSON line per case)

The scorers read `entry_id`, `finding` (all five schema fields), `evidence`, `turns`, `cost_usd`, `latency_s`
and `tokens.reasoning`. Keep the other fields for analysis.

```json
{"entry_id": "JE-B-012941",
 "finding": {"verdict": "false_alarm", "risk_type": "none", "confidence": 0.98,
             "claims": [{"field": "case.user", "value": "Bob", "evidence_id": "EV-0"}], "reasoning": "..."},
 "turns": 3,
 "tool_calls": [{"tool": "user_profile", "args": "{\"user\": \"Bob\"}", "evidence_id": "EV-1"}],
 "tokens": {"input": 3359, "cached": 0, "output": 983, "reasoning": 595},
 "cost_usd": 0.0041, "latency_s": 21.3,
 "evidence": {"EV-0": "{\"evidence_id\": \"EV-0\", ...}", "EV-1": "{\"evidence_id\": \"EV-1\", ...}"},
 "service_tier": "flex", "prompt": "v2", "effort": "medium", "model": "<model id>"}
```

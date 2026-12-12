"""Single-turn scoring in the RL model's training format (experiment E1: base vs RL).

Each case gets one prompt: the RL model card's system prompt, then
"Evidence EV-0:\\n" + dossier + "\\nGive your finding. /no_think". The dossier is export_sft.dossier(), which
matches the model card's example case byte for byte. vLLM samples 4 answers at temperature 1.0 with no top-p
or top-k and at most 512 new tokens, as in the model card; the case's score is the mean p_exception of the
answers that parse. Base and RL models get exactly the same prompt and sampling.

  python3 agent/score_single_turn.py run --ledger A --model Qwen/Qwen3-30B-A3B \\
      --base-url http://127.0.0.1:8000/v1 --out runs/st/Qwen3-30B-A3B_A.jsonl [--limit 20] [--workers 32]
  python3 agent/score_single_turn.py score --out runs/st/Qwen3-30B-A3B_A.jsonl [--json reports/x.json]

A rerun resumes: entry ids already in --out are skipped. Ledger D is refused (it is held out for E7).
The vLLM server must ignore the model's generation_config.json (--generation-config vllm): its defaults
(temperature 0.6, top-k 20, top-p 0.95) are the base model's, not the model card's.
"""
import argparse
import hashlib
import json
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "agent"))
sys.path.insert(0, str(ROOT / "analysis"))

RL_REPO = "bds-2026-group12/qwen3-30b-a3b-audit-triage-rl"
SAMPLING = {"n": 4, "temperature": 1.0, "top_p": 1.0, "top_k": -1, "max_tokens": 512}
VERDICTS = {"audit_exception", "false_alarm"}
RISK_TYPES = {"unusual_user", "unusual_account", "timing", "amount", "linkage", "other", "none"}
THINK = re.compile(r"\A\s*<think>.*?</think>", re.S)


def system_prompt(path=None):
    """The model card's system_prompt.txt, from the model repo unless a local copy is given."""
    if path is None:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(RL_REPO, "system_prompt.txt")
    return Path(path).read_text().rstrip("\n")


def user_turn(dossier):
    return "Evidence EV-0:\n" + dossier + "\nGive your finding. /no_think"


def parse_answer(text, dossier):
    """One sample -> p, verdict, risk_type, claims, untraceable, error. p is None when it does not parse.

    The schema checks follow the model card's reward: the answer must be one JSON object with p_exception in
    [0, 1], a known verdict and risk_type, and 1 to 5 claims. A claim is untraceable when its value is not
    copied from EV-0.
    """
    out = {"p": None, "verdict": None, "risk_type": None, "claims": [], "untraceable": None, "error": None}
    body = THINK.sub("", text or "").strip()
    try:
        value = json.loads(body)
        p = float(value["p_exception"])
    except (ValueError, KeyError, TypeError) as err:
        out["error"] = f"parse: {type(err).__name__}"
        return out
    claims = value.get("claims")
    if not 0.0 <= p <= 1.0:
        out["error"] = "p_exception outside [0, 1]"
    elif value.get("verdict") not in VERDICTS or value.get("risk_type") not in RISK_TYPES:
        out["error"] = "verdict or risk_type not in the schema"
    elif not isinstance(claims, list) or not 1 <= len(claims) <= 5 or not all(isinstance(c, dict) for c in claims):
        out["error"] = "claims must be 1 to 5 objects"
    if out["error"]:
        return out
    out.update(p=p, verdict=value["verdict"], risk_type=value["risk_type"], claims=claims)
    out["untraceable"] = sum(not str(c.get("value", "")) or str(c.get("value", "")) not in dossier for c in claims)
    return out


def post(base_url, body):
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer none"})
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


def case_order(ledger, limit=None):
    order = pd.read_parquet(ROOT / "data" / "cases" / ledger / "sample_main.parquet").sort_values("case_order")
    ids = order["entry_id"].tolist()
    return ids[:limit] if limit else ids


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def run(args):
    if args.ledger not in ("A", "B", "C"):
        raise SystemExit(f"ledger {args.ledger} refused: D is held out for the final run (E7)")
    import export_sft
    export_sft.init(args.ledger)
    system = system_prompt(args.system_file)
    system_hash = sha(system)
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    saved = [json.loads(line) for line in out.read_text().splitlines() if line.strip()] if out.exists() else []
    for record in saved:
        if (record["ledger"] != args.ledger or record["model"] != args.model
                or record["system_sha256"] != system_hash or record["sampling"] != SAMPLING):
            raise SystemExit(f"{out} uses a different ledger, model, system prompt, or sampling settings; use a new --out")
    done = {record["entry_id"] for record in saved}
    todo = [case for case in case_order(args.ledger, args.limit) if case not in done]
    print(f"{args.model} on {args.ledger}: {len(todo)} to run, {len(done)} done", flush=True)
    lock = threading.Lock()

    def work(case):
        _, dossier = export_sft.dossier(case)
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user_turn(dossier)}]
        # A fixed seed per case makes a resumed or repeated run draw the same samples.
        seed = int(sha(case)[:8], 16)
        started = time.time()
        try:
            resp = post(args.base_url, {"model": args.model, "messages": messages, "seed": seed, **SAMPLING})
        except Exception as err:
            print(f"{case}: {err}", flush=True)
            return
        texts = [choice["message"].get("content") or "" for choice in resp["choices"]]
        samples = [{"text": text, **parse_answer(text, dossier)} for text in texts]
        ps = [sample["p"] for sample in samples if sample["p"] is not None]
        record = {"entry_id": case, "ledger": args.ledger, "model": args.model,
                  "score": sum(ps) / len(ps) if ps else None, "parsed": len(ps), "samples": samples,
                  "dossier_sha256": sha(dossier), "system_sha256": system_hash, "sampling": SAMPLING,
                  "seed": seed, "usage": resp.get("usage", {}), "latency_s": round(time.time() - started, 2)}
        with lock, out.open("a") as handle:
            handle.write(json.dumps(record) + "\n")
        print(f"{case} score={record['score']} parsed={len(ps)}/{len(texts)} {record['latency_s']}s", flush=True)

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(work, todo))
    score(args)


def score(args):
    from ranking import labels_for, pool_counts, summarize
    records = [json.loads(line) for line in (ROOT / args.out).read_text().splitlines() if line.strip()]
    if not records:
        raise SystemExit(f"{args.out} is empty")
    ledger = records[0]["entry_id"].split("-")[1]
    samples = [s for r in records for s in r["samples"]]
    parsed = [s for s in samples if s["p"] is not None]
    claims = sum(len(s["claims"]) for s in parsed)
    # A case with no parsed sample has no score; it ranks last (score 0), as an unanswered review would.
    ids = [r["entry_id"] for r in records]
    y, marking = labels_for(ledger, ids)
    s = [r["score"] if r["score"] is not None else 0.0 for r in records]
    result = summarize(y, s, marking, pool_counts(ledger))
    result.update(model=records[0]["model"], ledger=ledger,
                  sample_parse_rate=len(parsed) / len(samples),
                  cases_without_score=sum(r["score"] is None for r in records),
                  untraceable_claim_rate=(sum(s["untraceable"] for s in parsed) / claims) if claims else None,
                  completion_tokens_per_case=sum(r["usage"].get("completion_tokens", 0) for r in records) / len(records))
    print(json.dumps(result, indent=1))
    if getattr(args, "json", None):
        path = ROOT / args.json
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=1) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cmd", choices=["run", "score"])
    parser.add_argument("--ledger", default="A")
    parser.add_argument("--model", default=RL_REPO)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit", type=int, default=None, help="first N cases of case_order only (smoke tests)")
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--system-file", default=None, help="local copy of the model card's system_prompt.txt")
    parser.add_argument("--json", default=None, help="score: also write the metrics here")
    ns = parser.parse_args()
    run(ns) if ns.cmd == "run" else score(ns)

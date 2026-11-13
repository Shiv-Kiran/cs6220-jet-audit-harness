"""Run and score the presentation's fixed-dossier pilot using only Python stdlib.

Input JSONL: case_id, messages (exact original system/user messages), label
(audit_exception or false_alarm), marking (0..8), optional difficulty.
Never put labels, marking, or difficulty inside messages. Use the original
40-case Pilot v2 export; this script does not reconstruct or select cases.

Run: python3 agent/pilot_single_turn.py run --cases pilot_v2.jsonl
     --out runs/qwen3_32b/pilot_v2.jsonl --base-url URL --model MODEL
Score: python3 agent/pilot_single_turn.py score --cases pilot_v2.jsonl --out FILE
Optional --input-price and --output-price are USD per million tokens.
"""
import argparse
import hashlib
import json
import os
import time
import urllib.request
from pathlib import Path

VERDICTS = {"audit_exception", "false_alarm"}


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def cases(path):
    data = rows(path)
    if len(data) != 40 or len({r["case_id"] for r in data}) != 40:
        raise ValueError("Expected exactly 40 distinct original Pilot v2 cases")
    for r in data:
        if r["label"] not in VERDICTS or not 0 <= int(r["marking"]) <= 8:
            raise ValueError("Invalid ground truth")
        if not r["messages"] or any(m["role"] not in ("system", "user") or not isinstance(m["content"], str) for m in r["messages"]):
            raise ValueError("messages must contain the exact original system/user text")
        if (r["label"] == "false_alarm") != (int(r["marking"]) == 0):
            raise ValueError("label and marking disagree")
    if sum(r["label"] == "audit_exception" for r in data) != 20:
        raise ValueError("Expected 20 anomalies and 20 normals")
    return data


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def verdict(text):
    bare = False
    try:
        value = json.loads(text)
        bare = True
    except (ValueError, TypeError):
        # Preserve raw output and score formatting separately from classification.
        tail = text.split("</think>")[-1].strip()
        if tail.startswith("```"):
            tail = tail.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
        try:
            value = json.loads(tail)
        except (ValueError, TypeError):
            return None, False
    if not isinstance(value, dict) or value.get("verdict") not in VERDICTS:
        return None, False
    return value["verdict"], bare


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["run", "score"])
    p.add_argument("--cases", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--base-url")
    p.add_argument("--model")
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--input-price", type=float)
    p.add_argument("--output-price", type=float)
    a = p.parse_args()
    data = cases(a.cases)
    digest = fingerprint(data)
    out = Path(a.out)
    saved = rows(out) if out.exists() else []
    if any(r["cases_sha256"] != digest for r in saved):
        raise ValueError("Case export differs from existing run")
    if len({r["case_id"] for r in saved}) != len(saved):
        raise ValueError("Duplicate results")
    if a.action == "run":
        if not a.base_url or not a.model:
            p.error("run requires --base-url and --model")
        if any(r["requested_model"] != a.model or r["base_url"] != a.base_url for r in saved):
            raise ValueError("Cannot mix models or endpoints in one output")
        out.parent.mkdir(parents=True, exist_ok=True)
        done = {r["case_id"] for r in saved}
        for c in data:
            if c["case_id"] in done:
                continue
            # Explicit whitelist: no ground-truth metadata is transmitted.
            body = {"model": a.model, "messages": c["messages"], "max_tokens": a.max_tokens}
            record = {"case_id": c["case_id"], "cases_sha256": digest,
                      "requested_model": a.model, "base_url": a.base_url,
                      "max_tokens": a.max_tokens, "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            start = time.monotonic()
            try:
                req = urllib.request.Request(a.base_url.rstrip("/") + "/chat/completions",
                    json.dumps(body).encode(), {"Content-Type": "application/json",
                    "Authorization": "Bearer " + os.environ.get("LLM_API_KEY", "none")})
                with urllib.request.urlopen(req, timeout=600) as response:
                    result = json.load(response)
                record.update(raw_response=result, raw_output=result["choices"][0]["message"].get("content") or "")
            except Exception as exc:
                record.update(error=type(exc).__name__, raw_output="")
            record["latency_s"] = round(time.monotonic() - start, 3)
            with out.open("a") as f:
                f.write(json.dumps(record) + "\n")
            saved.append(record)
            print(c["case_id"], record.get("error", "completed"), flush=True)
    by_id = {r["case_id"]: r for r in saved}
    result_rows = []
    tp = tn = fp = fn = invalid = bare_count = 0
    input_tokens = output_tokens = 0
    for c in data:
        r = by_id.get(c["case_id"], {})
        pred, bare = verdict(r.get("raw_output", ""))
        truth = c["label"]
        tp += pred == truth == "audit_exception"
        tn += pred == truth == "false_alarm"
        fp += pred == "audit_exception" and truth == "false_alarm"
        fn += pred == "false_alarm" and truth == "audit_exception"
        invalid += pred is None
        bare_count += bare
        usage = r.get("raw_response", {}).get("usage", {})
        input_tokens += usage.get("prompt_tokens", 0)
        output_tokens += usage.get("completion_tokens", 0)
        result_rows.append({"case_id": c["case_id"], "marking": c["marking"],
            "difficulty": c.get("difficulty"), "label": truth, "prediction": pred,
            "correct": pred == truth, "bare_json": bare})
    metrics = {"accuracy": (tp + tn) / 40, "score": f"{tp+tn}/40", "caught": tp,
        "cleared": tn, "false_positives": fp, "false_negatives_valid": fn,
        "invalid_or_missing": invalid, "bare_json": f"{bare_count}/40",
        "anomaly_recall_all_20": tp / 20, "input_tokens": input_tokens, "output_tokens": output_tokens}
    for field in ("marking", "difficulty"):
        metrics[field] = {str(g): {"correct": sum(r["correct"] for r in result_rows if r[field] == g),
            "total": sum(r[field] == g for r in result_rows)} for g in set(r[field] for r in result_rows) if g is not None}
    metrics["estimated_cost_usd"] = None if a.input_price is None or a.output_price is None else (input_tokens*a.input_price + output_tokens*a.output_price)/1e6
    if saved:
        out.with_suffix(".summary.json").write_text(json.dumps({"metrics": metrics, "cases": result_rows}, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

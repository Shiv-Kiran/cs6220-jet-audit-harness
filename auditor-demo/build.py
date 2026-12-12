"""Bundle saved ledger B investigator runs into a self-contained HTML demo."""
import base64
import gzip
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent / "group-project"
INTRO_CASE = "JE-B-018554"
BUDGET_PER_THOUSAND = 56
QWEN = "runs/Qwen_Qwen2.5-32B-Instruct-AWQ_"
RUNS = [
    ("GPT-6.1-sol · v2 medium", "runs/B_v2_medium.jsonl"),
    ("Gemini 3.8 Flash · v2 medium", "runs/gemini/B_v2_medium.jsonl"),
    ("Qwen2.5 32B · v0", QWEN + "v0_full.jsonl"),
    ("Qwen2.5 32B · v_clear", QWEN + "v4_full.jsonl"),
    ("GPT-6.1-sol · v2 medium subset", "runs/B300_v2_medium_subset.jsonl"),
    ("GPT-6.1-sol · v2 xhigh subset", "runs/B300_v2_xhigh.jsonl"),
    ("Qwen2.5 32B · v2 slice", QWEN + "v2.jsonl"),
    ("Qwen2.5 32B · v_peer slice", QWEN + "v3.jsonl"),
    ("Qwen2.5 32B · v_clear slice", QWEN + "v4.jsonl"),
    ("GPT-6.1-sol · v2 pilot", "runs/pilot_medium.jsonl"),
    ("Gemini 3.8 Flash · v2 pilot", "runs/gemini/pilot_medium.jsonl"),
]


def read_jsonl(path):
    return [read_record(line) for line in path.read_text().splitlines() if line.strip()]


def read_record(raw):
    # Pandas can emit NaN for missing fields. Browser JSON requires null.
    return json.loads(raw, parse_constant=lambda value: None)


def pack(value):
    raw = json.dumps(value, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode()
    return base64.b64encode(gzip.compress(raw, mtime=0)).decode("ascii")


def encode_run(name, path, labels):
    run = read_jsonl(PROJECT / path)
    by_id = {record["entry_id"]: record for record in run}
    ids = [entry_id for entry_id in labels if entry_id in by_id]
    if not ids or len(by_id) != len(run) or len(ids) != len(run):
        raise ValueError(f"{path} requires exactly one trace and benchmark label per case.")

    records = {}
    for entry_id in ids:
        label = labels[entry_id]
        record = by_id[entry_id]
        finding = record["finding"]
        evidence = {key: read_record(value) for key, value in record["evidence"].items()}
        case = evidence["EV-0"]["case"]
        if case["entry_id"] != entry_id:
            raise ValueError(f"Mismatched case dossier for {entry_id}")
        confidence = finding["confidence"]
        if finding["verdict"] not in {"audit_exception", "false_alarm"}:
            raise ValueError(f"Invalid finding for {entry_id}")
        score = None
        if isinstance(confidence, (int, float)):
            if not 0 <= confidence <= 1:
                raise ValueError(f"Invalid confidence for {entry_id}")
            score = confidence if finding["verdict"] == "audit_exception" else 1 - confidence
        records[entry_id] = {
            "id": entry_id,
            "finding": finding,
            "tools": record["tool_calls"],
            "evidence": evidence,
            "clearance": record.get("clearance"),
            "score": score,
            "label": label["label"],
            "marking": label["marking"],
        }

    # Match score direction and seeded tie-breaking in analysis/louo_eval.py.
    scores = np.array([records[entry_id]["score"] if records[entry_id]["score"] is not None else -1 for entry_id in ids])
    order = np.lexsort((np.random.RandomState(0).rand(len(ids)), -scores))
    cutoff = None
    population = None
    if len(ids) == len(labels):
        if np.any(scores < 0):
            raise ValueError(f"{path} has insufficient numeric scores for a weighted cutoff.")
        weights = np.array([labels[entry_id]["weight"] for entry_id in ids])
        population = round(float(weights.sum()))
        cutoff = int(np.searchsorted(np.cumsum(weights[order]), weights.sum() * BUDGET_PER_THOUSAND / 1000) + 1)

    chronological = sorted(ids, key=lambda key: (records[key]["evidence"]["EV-0"]["case"]["entered"], key))
    ranked = [ids[i] for i in order]
    payload = {
        "cases": [records[entry_id] for entry_id in chronological],
        "ranked": ranked,
        "cutoff": cutoff,
        "budget": BUDGET_PER_THOUSAND,
        "population": population,
        "intro": INTRO_CASE if INTRO_CASE in records else ranked[0],
    }
    print(f"{name}: {len(ids)} cases, weighted cutoff {cutoff or 'unavailable'}")
    return {"name": name, "source": path, "count": len(ids), "data": pack(payload)}


def build():
    labels = {label["entry_id"]: label for label in read_jsonl(PROJECT / "sft/eval_B_labels.jsonl")}
    manifest = [encode_run(name, path, labels) for name, path in RUNS]
    template = (HERE / "template.html").read_text()
    raw = json.dumps(manifest, separators=(",", ":"), ensure_ascii=True).replace("<", r"\u003c")
    output = HERE.parent / "AUDITOR_DEMO.html"
    output.write_text(template.replace("<!-- REPLAY_DATA -->", raw, 1))
    print(f"{output.name}: {len(manifest)} runs, {output.stat().st_size / 1024**2:.1f} MiB")


if __name__ == "__main__":
    build()

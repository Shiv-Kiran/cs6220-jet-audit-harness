"""Export single-turn SFT data for MegaTrain (alpaca format) from the leak-closed tools.

Each sample is: system prompt + a precomputed evidence dossier (the case entry and the outputs
of the probe's tools for it) -> {"verdict", "risk_type"} derived from the held-out marking.
MegaTrain drops tool-role messages and trains on the last assistant turn only, so the tool loop
is flattened into the prompt.

  python3.9 agent/export_sft.py --tokenizer <tokenizer.json>
writes sft/train_A_full.jsonl, sft/train_A_balanced.jsonl, sft/eval_B.jsonl, sft/eval_B_labels.jsonl,
sft/dataset_info.json, sft/stats.json
"""
import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd

from probe import DATA, ROOT, Ledger

OUT = ROOT / "sft"
RISK_TYPE = {0: "none", 1: "amount", 2: "unusual_user", 3: "timing", 4: "timing", 5: "timing",
             6: "timing", 7: "unusual_account", 8: "linkage"}
N_BALANCED_NORMALS_PER_ANOMALY = 3
SYSTEM = (
    "You are an auditor doing journal-entry testing on a small garden-tool trader's ledger (EUR). The case entry "
    "was flagged by the listed JET rules, which also flag many legitimate entries. Statistics cover entries "
    "entered up to the case entry; related entries omit users. Lines are [account, amount, D/C, text]; "
    "1000 cash, 1100/1200 bank, 1400 receivables, 1600 payables, 3400 purchases, 8400 revenue, 4xxx expenses. "
    "Answer JSON {\"verdict\": audit_exception|false_alarm, \"risk_type\": "
    "unusual_user|unusual_account|timing|amount|linkage|other|none}."
)
HOURS = {"before 08:00": "<08", "08:00-17:59": "08-17", "18:00 or later": ">=18"}

LEDGER = None


def compact_entry(e, **extra):
    keep = {**extra, "entered": e["entered"], "delay_days": e["entry_delay_days"]}
    keep["lines"] = [[l["gl_account"], l["amount"], l["cd_flag"], l["text"]] for l in e["lines"]]
    return keep


def relation(r, case, parent):
    if r["entry_id"] == parent:
        return "referenced_by_case"
    return "references_case" if r["ref_entry_id"] == case else "shares_reference"


def dossier(case):
    L = LEDGER
    entry = L.show(case, with_user=True)
    user = entry["user"]
    accounts = sorted({l["gl_account"] for l in entry["lines"]})
    biggest = max(entry["lines"], key=lambda l: float(l["amount"]))
    profile = L.run("user_profile", {"user": user}, case)
    profile = {k: v for k, v in profile.items() if k not in ("user", "first_entered")}
    if "entries_by_hour" in profile:
        profile["entries_by_hour"] = {HOURS[k]: v for k, v in profile["entries_by_hour"].items()}
    account = L.run("account_profile", {"gl_account": biggest["gl_account"]}, case)
    related = L.run("related_entries", {}, case)["related"]
    evidence = {
        "case": compact_entry(entry, user=user, has_reference=entry["ref_entry_id"] is not None),
        "jet_rules": list(L.rules[case]),
        "user_profile": profile,
        "user_account_frequency": [
            {k: v for k, v in L.run("user_account_frequency", {"user": user, "gl_account": a}, case).items()
             if k in ("gl_account", "user_lines", "all_lines", "user_share", "users_on_account")} for a in accounts],
        "largest_line_account": {k: account.get(k) for k in ("gl_account", "lines", "amount_quantiles", "lines_by_user")},
        "largest_line_percentile": L.run("amount_percentile", {"gl_account": biggest["gl_account"],
                                                               "amount": float(biggest["amount"])}, case)["share_of_lines_at_or_below"],
        "related_entries": [compact_entry(r, relation=relation(r, case, entry["ref_entry_id"])) for r in related],
    }
    return case, json.dumps(evidence, separators=(",", ":"), default=str)


def init(name):
    global LEDGER
    LEDGER = Ledger(name)


def build(name, cases):
    with mp.get_context("fork").Pool(6, initializer=init, initargs=(name,)) as pool:
        return dict(pool.map(dossier, cases, chunksize=64))


def sample(case, evidence, marking):
    finding = {"verdict": "audit_exception" if marking else "false_alarm", "risk_type": RISK_TYPE[marking]}
    return {"system": SYSTEM, "instruction": f"Evidence:\n{evidence}\nGive your finding.",
            "output": json.dumps(finding, separators=(",", ":")), "entry_id": case}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True, help="Qwen3 tokenizer.json, for length statistics")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    import tokenizers
    tok = tokenizers.Tokenizer.from_file(args.tokenizer)

    labels_a = pd.read_parquet(DATA / "heldout/A/labels.parquet").set_index("entry_id")
    cand_a = labels_a.index[labels_a["is_jet_candidate"]]
    labels_b = pd.read_parquet(DATA / "heldout/B/labels.parquet").set_index("entry_id")
    design_b = pd.read_parquet(DATA / "heldout/B/sample_design.parquet").set_index("entry_id")
    order_b = pd.read_parquet(DATA / "cases/B/sample_main.parquet").sort_values("case_order")["entry_id"]

    files, lengths = {}, {}
    train = build("A", list(cand_a))
    full = [sample(c, train[c], int(labels_a.at[c, "marking"])) for c in cand_a]
    rng = np.random.default_rng(6220)
    anomalies = [s for s in full if s["output"].startswith('{"verdict":"audit_exception"')]
    normals = [s for s in full if not s["output"].startswith('{"verdict":"audit_exception"')]
    keep = rng.choice(len(normals), size=N_BALANCED_NORMALS_PER_ANOMALY * len(anomalies), replace=False)
    balanced = anomalies + [normals[i] for i in keep]
    balanced = [balanced[i] for i in rng.permutation(len(balanced))]
    # megatrain-next's DataLoader does not shuffle and candidates are in entry-time order
    files["train_A_full"] = [full[i] for i in rng.permutation(len(full))]
    files["train_A_balanced"] = balanced

    evals = build("B", list(order_b))
    files["eval_B"] = [sample(c, evals[c], int(labels_b.at[c, "marking"])) for c in order_b]

    for name, rows in files.items():
        with (OUT / f"{name}.jsonl").open("w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        n = [len(tok.encode(r["system"] + r["instruction"] + r["output"]).ids) + 16 for r in rows]  # +chat-template tokens
        lengths[name] = {"samples": len(rows), "tokens_p50": int(np.median(n)), "tokens_p99": int(np.percentile(n, 99)),
                         "tokens_max": int(max(n)), "over_1024": int(sum(x > 1024 for x in n)),
                         "over_2048": int(sum(x > 2048 for x in n)),
                         "anomaly_share": float(np.mean([r["output"].startswith('{"verdict":"audit_exception"') for r in rows]))}
    with (OUT / "eval_B_labels.jsonl").open("w") as f:
        for c in order_b:
            f.write(json.dumps({"entry_id": c, "label": int(labels_b.at[c, "label"]), "marking": int(labels_b.at[c, "marking"]),
                                "stratum": design_b.at[c, "stratum"], "weight": float(design_b.at[c, "weight"])}) + "\n")
    info = {f"audit_jet_{name}": {"file_name": f"{name}.jsonl",
                                  "columns": {"prompt": "instruction", "response": "output", "system": "system"}}
            for name in files}
    (OUT / "dataset_info.json").write_text(json.dumps(info, indent=2) + "\n")
    (OUT / "stats.json").write_text(json.dumps(lengths, indent=2) + "\n")
    print(json.dumps(lengths, indent=2))


if __name__ == "__main__":
    main()

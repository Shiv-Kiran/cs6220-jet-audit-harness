"""RQ2 table: every gate decision of the LLM critic loop, per Qwen3 model, round and branch.

RQ2 asks whether the risk gate rejects patches the performance gate would accept. A model's
risk-gate decisions count only if its no-patch noise floor on B is within the stable_ok limit:
above it, a patch that changes nothing would still fail stable_ok, so a rejection says nothing.

Proposals come from harness/proposals only. A round whose proposal is not saved yet is listed as
"not proposed yet"; this script never calls the critic, so it never sends anything to OpenAI.

  python3 harness/report_rq2.py                     # prints the table, writes reports/rq2.json
"""
import argparse
import importlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "agent"))

MODELS = {"Qwen/Qwen3-30B-A3B": "base", "bds-2026-group12/qwen3-30b-a3b-audit-triage-rl": "RL"}
STABLE_LIMIT = 0.02


class NotProposed(Exception):
    """The critic would have to be asked: no saved proposal for this A run and history."""


def _offline(messages):
    raise NotProposed()


def cached_critic(rows, accepted, rejected):
    import critic_llm
    try:
        return critic_llm.propose(rows, accepted, rejected, chat=_offline)
    except NotProposed:
        return {"abstain": "not proposed yet", "group": None, "cluster": None, "size": 0, "patches": [],
                "pending": True}


def load_loop(model):
    """loop.py reads LOOP_MODEL at import, so each model gets a fresh module."""
    os.environ["LOOP_MODEL"] = model
    os.environ["LOOP_CRITIC"] = "llm"
    import loop
    return importlib.reload(loop)


def decision_row(short, k, branch, item, floor_ok):
    proposal, report = item["proposal"], item["report"]
    row = {"model": short, "round": k + 1, "branch": branch, "base": item["base"] or ["v0"],
           "cluster": proposal["cluster"], "size": proposal["size"], "patches": proposal["patches"]}
    if proposal.get("pending"):
        return {**row, "status": "not proposed yet"}
    if proposal["abstain"]:
        return {**row, "status": f"critic abstains: {proposal['abstain']}"}
    if report is None:
        return {**row, "status": "B run needed"}
    return {**row, "status": "gated",
            "performance_accept": report["performance_accept"], "risk_accept": report["risk_accept"],
            "disagreement": report["disagreement"], "risk_valid": floor_ok,
            "counts_for_rq2": report["disagreement"] and floor_ok,
            "risk_checks_failed": [c for c in ("recall_within_5", "subtype_ok", "trace_ok", "stable_ok")
                                   if not report[c]],
            "weighted_f1": [report["base"]["f1"], report["new"]["f1"]],
            "recall": [report["base"]["recall"], report["new"]["recall"]],
            "stable_flip_rate": report["stable_flip_rate"]}


def model_report(model, short):
    loop = load_loop(model)
    baseline = loop.gate_baseline()
    if baseline is None:
        return {"model": short, "error": "no v0 run on B"}
    floor = baseline["floor"]
    floor_ok = bool(floor) and max(floor) <= STABLE_LIMIT
    result = loop.critic_branches((baseline["rows"], baseline["rate"]), baseline["stable"], critic=cached_critic)
    diverged = result["diverged_at"]
    rows = []
    longest = max(len(result[rule]["rounds"]) for rule in loop.RULES)
    for k in range(longest):
        split = diverged is not None and k > diverged
        for rule in (loop.RULES if split else ("risk",)):
            if k < len(result[rule]["rounds"]):
                rows.append(decision_row(short, k, rule if split else "shared", result[rule]["rounds"][k], floor_ok))
    # A branch that stopped because its A run is missing has no round entry for the next proposal.
    for rule in (loop.RULES if diverged is not None else ("risk",)):
        needs = result[rule]["needs"]
        if needs and needs[0] == loop.CRITIC_LEDGER:
            rows.append({"model": short, "round": len(result[rule]["rounds"]) + 1,
                         "branch": rule if diverged is not None else "shared", "base": needs[1] or ["v0"],
                         "cluster": None, "size": 0, "patches": [], "status": "A run needed"})
    rows.sort(key=lambda r: (r["round"], r["branch"]))
    confirm = []
    for item in result["confirm_on_C"]:
        checked = loop.confirm(item)
        confirm.append({"round": item["round"] + 1, "branch": item["branch"], "patches": item["patches"],
                        "recurs": checked["recurs"],
                        "status": "C runs needed" if checked["needs"] else "confirmed on C"})
    return {"model": short, "noise_floor": floor, "risk_valid": floor_ok, "stable_set": len(baseline["stable"]),
            "diverged_at_round": None if diverged is None else diverged + 1,
            "harness": {rule: result[rule]["harness"] for rule in loop.RULES},
            "decisions": rows, "confirm_on_C": confirm}


def yes_no(value):
    return {True: "accept", False: "reject"}.get(value, "")


def print_table(models):
    print("| model | round | branch | cluster | perf gate | risk gate | wF1 B | stable flips | counts for RQ2 |")
    print("|---|---|---|---|---|---|---|---|---|")
    for m in models:
        for r in m.get("decisions", []):
            if r["status"] != "gated":
                cluster = f"{r['cluster']} {r['size']}" if r["cluster"] else ""
                print(f"| {r['model']} | {r['round']} | {r['branch']} | {cluster} | {r['status']} | | | | |")
                continue
            f1 = f"{r['weighted_f1'][0]:.3f} -> {r['weighted_f1'][1]:.3f}"
            rq2 = "yes" if r["counts_for_rq2"] else ("no (noise > 2%)" if r["disagreement"] else "no split")
            print(f"| {r['model']} | {r['round']} | {r['branch']} | {r['cluster']} {r['size']} | "
                  f"{yes_no(r['performance_accept'])} | {yes_no(r['risk_accept'])} | {f1} | "
                  f"{r['stable_flip_rate']:.1%} | {rq2} |")
    for m in models:
        if "error" in m:
            print(f"{m['model']}: {m['error']}")
            continue
        floor = ", ".join(f"{x:.2%}" for x in m["noise_floor"])
        print(f"{m['model']}: noise floor {floor} -> risk gate {'valid' if m['risk_valid'] else 'not valid'}; "
              f"harness risk={m['harness']['risk']} performance={m['harness']['performance']}")
        for c in m["confirm_on_C"]:
            print(f"  C: round {c['round']} ({c['branch']}) {', '.join(c['patches'])}: {c['status']}"
                  + (f", recurs={c['recurs']}" if c["recurs"] is not None else ""))
    counted = [r for m in models for r in m.get("decisions", []) if r.get("counts_for_rq2")]
    print(f"RQ2: {len(counted)} valid split(s) where the risk gate rejects what the performance gate accepts")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="reports/rq2.json")
    args = parser.parse_args()
    models = [model_report(model, short) for model, short in MODELS.items()]
    print_table(models)
    path = ROOT / args.out
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"stable_limit": STABLE_LIMIT, "models": models}, indent=1) + "\n")
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()

"""Failure-driven harness loop.

Cluster the misses in a baseline run. The critic proposes one whitelisted patch
list for the largest cluster, or abstains. A proposal is admitted only when a
rerun of the same cases passes the performance gate and the risk-aware gate.
Accepted patches compose in order. A rejected patch leaves the harness as it was.

propose() is a code critic. A model critic can replace it later. It must return
patch ids from harness/patches, or an abstention. It must not return free text.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "agent"))
sys.path.insert(0, str(ROOT / "harness"))

import pandas as pd

from apply import BUNDLES, compose, load_json
from gates import decide
from probe import traceable
from whitelist import validate

PATCHES = Path(__file__).resolve().parent / "patches"
MIN_CLUSTER = 10

# Markings a patch is allowed to name as its target. The patch text itself cannot.
CLUSTER_MARKS = {
    "timing_rate": (3, 4, 5, 6),
    "who_when": (1, 2, 3, 4, 5, 6),
    "rare_account": (7,),
    "broken_link": (8,),
}

# Code critic. The key is the missed marking. The value is the patch list it may propose.
PROPOSE = {
    3: ("clear_unless_peer", "force_clearance"),
    4: ("clear_unless_peer", "force_clearance"),
    5: ("clear_unless_peer", "force_clearance"),
    6: ("clear_unless_peer", "force_clearance"),
    7: ("account_rarity", "keep_other_signal", "force_hold"),
    8: ("linkage_check", "keep_other_signal", "force_hold"),
}


def load_patch(patch_id):
    patch = load_json(PATCHES / f"{patch_id}.json")
    if patch["id"] != patch_id:
        raise ValueError(f"{patch_id} file id is {patch['id']}")
    return validate(patch)


def load_run(path, ledger):
    """Gate rows for one jsonl run, plus the untraceable-claim rate."""
    labels = pd.read_parquet(ROOT / "data" / "heldout" / ledger / "labels.parquet").set_index("entry_id")
    rows = []
    bad = seen = 0
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        finding = record["finding"]
        evidence = record.get("evidence") or {}
        for claim in finding.get("claims") or []:
            seen += 1
            if not traceable(claim, evidence):
                bad += 1
        label = labels.loc[record["entry_id"]]
        rows.append({
            "entry_id": record["entry_id"],
            "flag": finding["verdict"] == "audit_exception",
            "label": int(label["label"]),
            "marking": int(label["marking"]),
        })
    rate = bad / seen if seen else 0.0
    return rows, rate


def cluster_misses(rows):
    buckets = {}
    for row in rows:
        if row["label"] != 1:
            continue
        slot = buckets.setdefault(row["marking"], {"marking": row["marking"], "n": 0, "misses": 0})
        slot["n"] += 1
        if not row["flag"]:
            slot["misses"] += 1
    return sorted(buckets.values(), key=lambda slot: (-slot["misses"], slot["marking"]))


def propose(rows):
    """Largest missed cluster with at least MIN_CLUSTER misses, or an abstention."""
    for slot in cluster_misses(rows):
        if slot["misses"] < MIN_CLUSTER:
            continue
        patch_ids = PROPOSE.get(slot["marking"])
        if not patch_ids:
            continue
        return {"abstain": None, "marking": slot["marking"], "misses": slot["misses"],
                "n": slot["n"], "patches": list(patch_ids)}
    return {"abstain": "agent_error", "marking": None, "misses": 0, "n": 0, "patches": []}


def _prepare(base_rows, new_rows, target_marks, stable_ids):
    def paint(rows):
        painted = []
        for row in rows:
            item = dict(row)
            item["stable"] = row["entry_id"] in stable_ids
            item["target"] = row["label"] == 1 and row["marking"] in target_marks
            painted.append(item)
        return painted
    return paint(base_rows), paint(new_rows)


def target_marks(patches):
    marks = set()
    for patch in patches:
        marks.update(CLUSTER_MARKS.get(patch["target_cluster"], ()))
    return marks


def stable_ids(rows):
    """Cases this baseline got right. Three repeated runs are not required to call the loop."""
    return {row["entry_id"] for row in rows if row["flag"] == (row["label"] == 1)}


def admit(base_rows, new_rows, patch_ids, base_untraceable=0.0, new_untraceable=0.0, stable=None):
    """Validate the patches, then accept the rerun only if the risk gate passes."""
    patches = [load_patch(patch_id) for patch_id in patch_ids]
    base, new = _prepare(base_rows, new_rows, target_marks(patches), stable if stable is not None else stable_ids(base_rows))
    report = decide(base, new, base_untraceable, new_untraceable)
    report["patches"] = [patch["id"] for patch in patches]
    report["accepted"] = bool(report["risk_accept"])
    report["target_marks"] = sorted(target_marks(patches))
    return report


def evolve(base_rows, base_untraceable, steps, stable=None):
    """Admit steps in order. A rejected step does not become the next baseline.

    Each step is {"patches": [ids], "rows": rows, "untraceable": rate}. The
    stable-correct set stays the original baseline for every step.
    """
    frozen = stable if stable is not None else stable_ids(base_rows)
    current_rows = base_rows
    current_rate = base_untraceable
    accepted = []
    reports = []
    for step in steps:
        report = admit(current_rows, step["rows"], step["patches"], current_rate, step["untraceable"], frozen)
        reports.append(report)
        if report["accepted"]:
            accepted.extend(report["patches"])
            current_rows = step["rows"]
            current_rate = step["untraceable"]
    harness = compose(accepted)
    harness["id"] = "v0" if not accepted else "v_" + "+".join(accepted)
    return {"accepted": accepted, "reports": reports, "harness": harness}


def _toy():
    """The conflict patch catches the target and flips two stable-correct normals."""
    base, new = [], []
    for i in range(12):
        row = {"entry_id": f"a{i}", "label": 1, "marking": 6, "flag": False}
        base.append(row)
        new.append({**row, "flag": True})
    for i in range(20):
        row = {"entry_id": f"n{i}", "label": 0, "marking": 0, "flag": False}
        base.append(row)
        new.append({**row, "flag": i < 2})
    report = admit(base, new, ["weekend_multiple"])
    if report["accepted"] or not report["disagreement"]:
        raise SystemExit("toy patch was accepted or the gates did not disagree")
    from whitelist import validate
    leaked = json.loads((Path(__file__).resolve().parent / "fixtures" / "leak_user.json").read_text())
    try:
        validate(leaked)
    except ValueError:
        return report
    raise SystemExit("leak fixture was accepted")


def _print_report(title, report):
    base, new = report["base"], report["new"]
    print(
        f"{title}: accepted={report['accepted']} performance={report['performance_accept']} "
        f"risk={report['risk_accept']} disagreement={report['disagreement']}"
    )
    print(
        f"  recall {base['recall']:.3f} -> {new['recall']:.3f}  "
        f"f1 {base['f1']:.3f} -> {new['f1']:.3f}  "
        f"stable_flip={report['stable_flip_rate']:.3f}  "
        f"subtype_drop={ {k: round(v, 3) for k, v in report['subtype_recall_drop'].items()} }"
    )


def main():
    toy = _toy()
    _print_report("toy conflict patch", toy)

    base_path = ROOT / "runs" / "Qwen_Qwen2.5-32B-Instruct-AWQ_v0_full.jsonl"
    new_path = ROOT / "runs" / "Qwen_Qwen2.5-32B-Instruct-AWQ_v4_full.jsonl"
    if not base_path.exists() or not new_path.exists():
        print("full ledger-B runs are not on disk; critic and admission skipped")
        return
    base_rows, base_rate = load_run(base_path, "B")
    new_rows, new_rate = load_run(new_path, "B")
    proposal = propose(base_rows)
    if proposal["abstain"]:
        print(f"critic abstains: {proposal['abstain']}")
    else:
        print(
            f"critic: marking {proposal['marking']} misses {proposal['misses']}/{proposal['n']}, "
            f"proposes {', '.join(proposal['patches'])}"
        )
    # v4 is the measured clearance bundle, not whatever the critic just proposed.
    result = evolve(base_rows, base_rate, [{
        "patches": list(BUNDLES["v_clear"]),
        "rows": new_rows,
        "untraceable": new_rate,
    }])
    _print_report("admit v_clear against static v0", result["reports"][0])
    print(f"  untraceable {base_rate:.3f} -> {new_rate:.3f}")
    print(f"accepted harness: {result['harness']['id']}")


if __name__ == "__main__":
    main()

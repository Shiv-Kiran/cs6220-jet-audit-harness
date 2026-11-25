"""Failure-driven harness loop.

Cluster the misses in a baseline run. The critic proposes one whitelisted patch
list for the largest cluster, or abstains. A proposal is admitted only when a
rerun of the same cases passes the performance gate and the risk-aware gate.
Accepted patches compose in order. A rejected patch leaves the harness as it was.

The loop keeps one list, accepted. Each candidate is compose(accepted + proposal),
run with agent/probe_openai.py --patches. A run is gated only if the patch list it
recorded is exactly accepted + proposal, so a rejected patch can never come back
inside a later run, and each decision is about one proposal.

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
from probe import numbers_traceable
from whitelist import validate

PATCHES = Path(__file__).resolve().parent / "patches"
RUNS = ROOT / "runs"
TAG = "Qwen_Qwen2.5-32B-Instruct-AWQ"
# Planned proposals in order: (name, patch list, run suffix). The v_peer and v_clear
# runs are the pre-built bundles; each qualifies only while it equals accepted + proposal.
ROUNDS = [
    ("v_peer", ["peer_rate", "money_trail", "typical_peer", "force_reviewer"], "v3_full"),
    ("clearance", ["clear_unless_peer", "force_clearance"], "v4_full"),
]
# Repeated runs of the v0 baseline, same setup as v0_full. Used only for the stable set.
BASELINE_REPEATS = ["v0_full_r2", "v0_full_r3"]
MIN_CLUSTER = 10
# The gate's F1 weights normals back to the candidate pool's anomaly rate. It is
# taken from ledger A, never from the ledger being gated.
PREVALENCE_LEDGER = "A"
_prevalence = {}


def candidate_prevalence(ledger=PREVALENCE_LEDGER):
    """Anomaly rate among a ledger's JET candidates (A: 798 / 24329 = 0.0328)."""
    if ledger not in _prevalence:
        labels = pd.read_parquet(ROOT / "data" / "heldout" / ledger / "labels.parquet")
        _prevalence[ledger] = float(labels.loc[labels["is_jet_candidate"], "label"].mean())
    return _prevalence[ledger]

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


def record_patches(record):
    """The patch list a run record was made with.

    Records from probe_openai.py store it as "patches". Older records store only
    the bundle name, so the list comes from BUNDLES.
    """
    if "patches" in record:
        return list(record["patches"])
    name = record.get("harness")
    if name in BUNDLES:
        return list(BUNDLES[name])
    raise ValueError(f"{record.get('entry_id')}: no patch list and unknown harness {name!r}")


def load_run(path, ledger):
    """Gate rows for one jsonl run, the untraceable-claim rate, and the run's patch list."""
    labels = pd.read_parquet(ROOT / "data" / "heldout" / ledger / "labels.parquet").set_index("entry_id")
    rows = []
    bad = seen = 0
    patches = None
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        used = record_patches(record)
        if patches is None:
            patches = used
        elif used != patches:
            raise ValueError(f"{path}: records were made with different patch lists: {patches} and {used}")
        finding = record["finding"]
        evidence = record.get("evidence") or {}
        for claim in finding.get("claims") or []:
            seen += 1
            if not numbers_traceable(claim, evidence):
                bad += 1
        label = labels.loc[record["entry_id"]]
        rows.append({
            "entry_id": record["entry_id"],
            "flag": finding["verdict"] == "audit_exception",
            "label": int(label["label"]),
            "marking": int(label["marking"]),
        })
    rate = bad / seen if seen else 0.0
    return rows, rate, patches or []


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


def stable_ids(*runs):
    """Cases every baseline run got right.

    Pass repeated runs of the same baseline. With one run, run-to-run noise counts
    as damage done by the patch: on full B a v0 repeat flips 2.5% of a one-run set,
    above the 2% stable_ok limit. A set built from two runs leaves the third about 1%.
    """
    if not runs:
        raise ValueError("stable_ids needs at least one run")
    cases = {row["entry_id"] for row in runs[0]}
    for rows in runs[1:]:
        if {row["entry_id"] for row in rows} != cases:
            raise ValueError("baseline repeats must cover the same cases")
    right = [{row["entry_id"] for row in rows if row["flag"] == (row["label"] == 1)} for rows in runs]
    return set.intersection(*right)


def noise_floor(runs):
    """Leave-one-out stable-flip rate of a baseline against itself, one per run.

    For each run: the share of the stable set built from the other runs that this
    run gets wrong. This is what stable_ok would see from noise alone.
    """
    if len(runs) < 2:
        return []
    rates = []
    for k, held in enumerate(runs):
        stable = stable_ids(*(runs[:k] + runs[k + 1:]))
        wrong = sum(row["entry_id"] in stable and row["flag"] != (row["label"] == 1) for row in held)
        rates.append(wrong / len(stable) if stable else 0.0)
    return rates


RULES = ("risk", "performance")


def admit(base_rows, new_rows, proposal, base_untraceable=0.0, new_untraceable=0.0, stable=None, prevalence=None,
          rule="risk"):
    """Validate the proposal, then accept the rerun if the rule's gate passes.

    proposal is the one patch list this step adds. Target types come from it alone,
    not from the patches the current harness already has. prevalence defaults to
    ledger A's candidate anomaly rate. rule is "risk" (the harness we keep) or
    "performance" (the branch a performance-only gate would have built).
    """
    if rule not in RULES:
        raise ValueError(f"rule must be one of {RULES}, not {rule!r}")
    patches = [load_patch(patch_id) for patch_id in proposal]
    base, new = _prepare(base_rows, new_rows, target_marks(patches), stable if stable is not None else stable_ids(base_rows))
    if prevalence is None:
        prevalence = candidate_prevalence()
    report = decide(base, new, base_untraceable, new_untraceable, prevalence)
    report["patches"] = [patch["id"] for patch in patches]
    report["accepted"] = bool(report[f"{rule}_accept"])
    report["target_marks"] = sorted(target_marks(patches))
    return report


def run_mismatch(run_patches, accepted, proposal):
    """Why a run can't be gated as compose(accepted + proposal), or None if it can.

    run_patches is the patch list the run recorded (record_patches). accepted is
    what the loop has admitted so far, in order; proposal is what this step adds.
    Returning a reason refuses the step: it is reported, not gated, and changes
    nothing. This is what keeps a rejected patch from coming back inside a later
    pre-built bundle (v_account still contains v_clear's two patches).
    """
    if not proposal:
        return "empty proposal: an abstention has nothing to gate"
    repeated = [name for name in proposal if name in accepted]
    if repeated:
        return f"proposal repeats accepted patches {repeated}"
    expected = list(accepted) + list(proposal)
    run_patches = list(run_patches)
    if run_patches == expected:
        return None
    extra = [name for name in run_patches if name not in expected]
    missing = [name for name in expected if name not in run_patches]
    if extra or missing:
        parts = []
        if extra:
            parts.append(f"contains {extra}, which are not accepted or proposed")
        if missing:
            parts.append(f"lacks {missing}")
        return "run " + " and ".join(parts)
    # Same patches, different order: procedure lines reach the prompt in a different order.
    return f"run applies the patches in a different order: {run_patches}, expected {expected}"


def evolve(base_rows, base_untraceable, steps, stable=None, base_patches=(), rule="risk"):
    """Admit steps in order under one rule. A rejected step changes nothing.

    Each step is {"proposal": [ids], "rows": rows, "untraceable": rate,
    "run_patches": [ids]}: the one patch list the step adds, and the run of
    compose(accepted + proposal). run_patches is the list the run recorded; a step
    whose run_patches is not accepted + proposal is refused without gating.
    The stable-correct set stays the original baseline for every step.
    """
    frozen = stable if stable is not None else stable_ids(base_rows)
    current_rows = base_rows
    current_rate = base_untraceable
    accepted = list(base_patches)
    reports = []
    for step in steps:
        proposal = list(step["proposal"])
        reason = run_mismatch(step["run_patches"], accepted, proposal)
        if reason:
            reports.append({"patches": proposal, "accepted": False, "refused": reason})
            continue
        report = admit(current_rows, step["rows"], proposal, current_rate, step["untraceable"], frozen, rule=rule)
        report["refused"] = None
        report["untraceable_base"] = current_rate
        reports.append(report)
        if report["accepted"]:
            accepted.extend(proposal)
            current_rows = step["rows"]
            current_rate = step["untraceable"]
    harness = compose(accepted)
    harness["id"] = "v0" if not accepted else "v_" + "+".join(accepted)
    return {"rule": rule, "accepted": accepted, "reports": reports, "harness": harness}


def branches(base_rows, base_untraceable, steps, stable=None, base_patches=()):
    """Evolve the risk branch and the performance branch over the same steps.

    Both start from the same baseline and share every run until the gates first
    disagree. After that, each branch gates only the runs that equal its own
    accepted + proposal (run_mismatch), so no step costs a run twice; a branch
    with no matching run just waits. Returns both results, the first step where
    they diverge, and the disagreements to confirm on ledger C.
    """
    result = {rule: evolve(base_rows, base_untraceable, steps, stable, base_patches, rule) for rule in RULES}
    diverged = None
    confirm = []
    for k, (risk, perf) in enumerate(zip(result["risk"]["reports"], result["performance"]["reports"])):
        # Up to and including the divergence, both branches made the same comparison.
        shared = diverged is None
        if shared and risk["accepted"] != perf["accepted"]:
            diverged = k
        for branch, report in (("shared", risk),) if shared else (("risk", risk), ("performance", perf)):
            if report.get("disagreement") and not report.get("refused"):
                confirm.append({"step": k, "branch": branch, "patches": report["patches"]})
    result["diverged_at"] = diverged
    result["confirm_on_C"] = confirm
    return result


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
    # After weekend_multiple is rejected, a run that still contains it is refused,
    # and a run of exactly the next proposal is gated.
    result = evolve(base, 0.0, [
        {"proposal": ["weekend_multiple"], "rows": new, "untraceable": 0.0, "run_patches": ["weekend_multiple"]},
        {"proposal": ["clear_unless_peer"], "rows": base, "untraceable": 0.0,
         "run_patches": ["weekend_multiple", "clear_unless_peer"]},
        {"proposal": ["clear_unless_peer"], "rows": base, "untraceable": 0.0, "run_patches": ["clear_unless_peer"]},
    ])
    first, stale, fresh = result["reports"]
    if first["refused"] or first["accepted"]:
        raise SystemExit("the rejected toy patch was refused or accepted")
    if not stale["refused"]:
        raise SystemExit("a run containing a rejected patch was gated")
    if fresh["refused"]:
        raise SystemExit(f"a run of exactly the proposal was refused: {fresh['refused']}")
    if result["accepted"]:
        raise SystemExit(f"toy loop admitted {result['accepted']}")
    # The performance branch takes weekend_multiple, so the run that also has it is its
    # next candidate, and the run without it is refused: the mirror image of the risk branch.
    both = branches(base, 0.0, [
        {"proposal": ["weekend_multiple"], "rows": new, "untraceable": 0.0, "run_patches": ["weekend_multiple"]},
        {"proposal": ["clear_unless_peer"], "rows": new, "untraceable": 0.0,
         "run_patches": ["weekend_multiple", "clear_unless_peer"]},
        {"proposal": ["clear_unless_peer"], "rows": base, "untraceable": 0.0, "run_patches": ["clear_unless_peer"]},
    ])
    perf = both["performance"]["reports"]
    if both["diverged_at"] != 0 or both["performance"]["accepted"][:1] != ["weekend_multiple"]:
        raise SystemExit("the performance branch did not take the conflict patch at step 1")
    if perf[1].get("refused") or not perf[2].get("refused"):
        raise SystemExit("the performance branch gated the wrong run")
    if both["confirm_on_C"][:1] != [{"step": 0, "branch": "shared", "patches": ["weekend_multiple"]}]:
        raise SystemExit(f"the disagreement was not queued for C: {both['confirm_on_C']}")
    # A repeat that gets normal n0 wrong drops it from the stable set; it is noise, not damage.
    repeat = [{**row, "flag": row["entry_id"] == "n0"} for row in base]
    if stable_ids(base, repeat) != stable_ids(base) - {"n0"}:
        raise SystemExit("stable_ids did not intersect the baseline runs")
    if noise_floor([base, base]) != [0.0, 0.0]:
        raise SystemExit("identical baseline runs have a nonzero noise floor")
    from whitelist import validate
    leaked = json.loads((Path(__file__).resolve().parent / "fixtures" / "leak_user.json").read_text())
    try:
        validate(leaked)
    except ValueError:
        return report
    raise SystemExit("leak fixture was accepted")


def _print_report(title, report):
    if report.get("refused"):
        print(f"{title}: refused, not gated: {report['refused']}")
        return
    base, new = report["base"], report["new"]
    print(
        f"{title}: accepted={report['accepted']} performance={report['performance_accept']} "
        f"risk={report['risk_accept']} disagreement={report['disagreement']}"
    )
    print(
        f"  recall {base['recall']:.3f} -> {new['recall']:.3f}  "
        f"weighted f1 {base['f1']:.3f} -> {new['f1']:.3f} (prevalence {report['prevalence']:.4f}, "
        f"fp weight {base['fp_weight']:.1f})  "
        f"sample f1 {report['base_sample']['f1']:.3f} -> {report['new_sample']['f1']:.3f}  "
        f"stable_flip={report['stable_flip_rate']:.3f}  "
        f"subtype_drop={ {k: round(v, 3) for k, v in report['subtype_recall_drop'].items()} }"
    )


def main():
    toy = _toy()
    _print_report("toy conflict patch", toy)

    base_path = RUNS / f"{TAG}_v0_full.jsonl"
    if not base_path.exists():
        print("full ledger-B v0 run is not on disk; critic and admission skipped")
        return
    base_rows, base_rate, base_patches = load_run(base_path, "B")
    # Stable set from every baseline repeat on disk. The gate compares against
    # base_rows (the first run); the repeats only decide which cases count as stable.
    repeats = [base_rows]
    for suffix in BASELINE_REPEATS:
        path = RUNS / f"{TAG}_{suffix}.jsonl"
        if not path.exists():
            continue
        rows, _, patches = load_run(path, "B")
        if patches != base_patches:
            raise SystemExit(f"{path.name} applies {patches}, not the baseline's {base_patches}")
        repeats.append(rows)
    stable = stable_ids(*repeats)
    print(f"stable set: {len(stable)} cases right in all {len(repeats)} baseline runs "
          f"(first run alone: {len(stable_ids(base_rows))})")
    floor = noise_floor(repeats)
    if floor:
        print(f"  noise floor (leave-one-out stable flips): "
              f"{', '.join(f'{rate:.2%}' for rate in floor)}; stable_ok limit 2%")
    else:
        print("  one baseline run only: run-to-run noise counts as patch damage in stable_ok")
    proposal = propose(base_rows)
    if proposal["abstain"]:
        print(f"critic abstains: {proposal['abstain']}")
    else:
        print(
            f"critic: marking {proposal['marking']} misses {proposal['misses']}/{proposal['n']}, "
            f"proposes {', '.join(proposal['patches'])}"
        )
    # The planned proposals, in order, with the run that measured each candidate.
    # Each run must be compose(accepted + proposal); a pre-built bundle run only
    # qualifies while every earlier proposal was accepted.
    steps = []
    for name, step_proposal, suffix in ROUNDS:
        path = RUNS / f"{TAG}_{suffix}.jsonl"
        if not path.exists():
            print(f"{name}: {path.name} is not on disk; later rounds wait for it")
            break
        rows, rate, run_patches = load_run(path, "B")
        steps.append({"name": name, "proposal": step_proposal, "rows": rows, "untraceable": rate,
                      "run_patches": run_patches})
    result = branches(base_rows, base_rate, steps, stable=stable, base_patches=base_patches)
    diverged = result["diverged_at"]
    for k, step in enumerate(steps):
        title = f"{step['name']} ({', '.join(step['proposal'])})"
        rules = RULES if diverged is not None and k > diverged else RULES[:1]
        for rule in rules:
            report = result[rule]["reports"][k]
            label = f"[{rule} branch] {title}" if len(rules) > 1 else title
            _print_report(label, report)
            if not report.get("refused"):
                print(f"  untraceable {report['untraceable_base']:.3f} -> {step['untraceable']:.3f}")
        if k == diverged:
            print("  -> branches diverge here: the performance branch takes this proposal, the risk branch does not")
    for rule in RULES:
        print(f"{rule} branch harness: {result[rule]['harness']['id']}")
    for item in result["confirm_on_C"]:
        print(f"confirm on C: step {item['step'] + 1} ({item['branch']}) {', '.join(item['patches'])}")


if __name__ == "__main__":
    main()

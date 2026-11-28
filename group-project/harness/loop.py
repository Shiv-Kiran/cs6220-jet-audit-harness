"""Failure-driven harness loop.

Each round, the critic reads the current harness's run on ledger A, clusters its
failures, and proposes one whitelisted patch group for the largest cluster, or
abstains. The candidate, current harness + proposal, runs on ledger B, and the
gates compare it with the current harness's B run. The critic never sees B.
Accepted patches compose in order. A rejected patch leaves the harness as it was.
critic_branches() runs this for the risk branch and the performance branch;
evolve() and branches() gate a hand-made list of steps instead. confirm() reruns
a B disagreement on ledger C and reports whether it recurs; C never decides.

The loop keeps one list, accepted. Each candidate is compose(accepted + proposal),
run with agent/probe_openai.py --patches. A run is gated only if the patch list it
recorded is exactly accepted + proposal, so a rejected patch can never come back
inside a later run, and each decision is about one proposal.

propose() is a code critic. harness/critic_llm.py is the model critic: it writes
typed patches into harness/patches and returns their ids, or an abstention. Either
must return patch ids from harness/patches, never free text.

Which model's runs and which critic come from the environment:
  LOOP_MODEL   a key of SETUPS (default Qwen/Qwen2.5-32B-Instruct-AWQ)
  LOOP_CRITIC  table (propose(), default) or llm (harness/critic_llm.py)
"""
import hashlib
import json
import os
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
# Per model: the B baseline run and its repeats (file names after the tag), the
# WORKERS its runs use, the GPU they must run on, and how many ledger-A cases
# (a prefix of case_order) the critic reads. None means all of A.
SETUPS = {
    "Qwen/Qwen2.5-32B-Instruct-AWQ": {
        "baseline": "v0_full", "repeats": ["v0_full_r2", "v0_full_r3"],
        "workers": 4, "gpu": "l40s", "critic_sample": None},
    "Qwen/Qwen3-30B-A3B": {
        "baseline": "B_v0_full_w16", "repeats": ["B_v0_full_r2_w16", "B_v0_full_r3_w16"],
        "workers": 16, "gpu": "h200", "critic_sample": 400},
    "bds-2026-group12/qwen3-30b-a3b-audit-triage-rl": {
        "baseline": "B_v0_full_w16", "repeats": ["B_v0_full_r2_w16", "B_v0_full_r3_w16"],
        "workers": 16, "gpu": "h200", "critic_sample": 400},
}
MODEL = os.environ.get("LOOP_MODEL", "Qwen/Qwen2.5-32B-Instruct-AWQ")
if MODEL not in SETUPS:
    raise SystemExit(f"LOOP_MODEL {MODEL!r} is not in SETUPS: {sorted(SETUPS)}")
SETUP = SETUPS[MODEL]
TAG = MODEL.replace("/", "_")
CRITIC = os.environ.get("LOOP_CRITIC", "table")
if CRITIC not in ("table", "llm"):
    raise SystemExit(f"LOOP_CRITIC must be table or llm, not {CRITIC!r}")
# The critic reads failures on this ledger only; the gates decide on GATE_LEDGER.
CRITIC_LEDGER = "A"
GATE_LEDGER = "B"
# A B disagreement is rerun here to see if it recurs. C never decides.
CONFIRM_LEDGER = "C"
MAX_ROUNDS = 5
# Repeated runs of the v0 baseline, same setup as the baseline. Used only for the stable set.
BASELINE_REPEATS = SETUP["repeats"]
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

TIMING_RULES = {"J3_delayed_10_29d", "J3_very_delayed_gt29d", "J4_non_working_hours", "J4_weekend"}

# Code critic. Each group is one proposal: the failure cluster it was written for
# (see each patch's "evidence" field) and the groups that must already be accepted,
# because its text or middleware relies on them. clear_unless_peer reads peer_rate's
# ratio; keep_other_signal limits what a timing clearance clears.
GROUPS = {
    "peer": {"patches": ["peer_rate", "money_trail", "typical_peer", "force_reviewer"],
             "cluster": "miss", "marks": (1, 2, 3, 4, 5, 6), "after": []},
    "clearance": {"patches": ["clear_unless_peer", "force_clearance"],
                  "cluster": "timing_false_alarm", "marks": (), "after": ["peer"]},
    "account": {"patches": ["account_rarity", "linkage_check", "keep_other_signal", "force_hold"],
                "cluster": "miss", "marks": (7, 8), "after": ["clearance"]},
}


PROPOSALS = Path(__file__).resolve().parent / "proposals"


def group_spec(name):
    """A critic group: one of GROUPS, or a group the LLM critic wrote to harness/proposals."""
    if name in GROUPS:
        return GROUPS[name]
    path = PROPOSALS / f"{name}.json"
    if not path.exists():
        raise ValueError(f"unknown critic group {name!r}")
    spec = load_json(path)
    return {"patches": spec["patches"], "cluster": spec["cluster"], "marks": tuple(spec["marks"]), "after": []}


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
    candidates = pd.read_parquet(ROOT / "data" / "cases" / ledger / "candidates.parquet")
    rules = dict(zip(candidates["entry_id"], candidates["jet_rules"]))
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
            "timing": bool(set(rules.get(record["entry_id"], ())) & TIMING_RULES),
        })
    rate = bad / seen if seen else 0.0
    return rows, rate, patches or []


def cluster_size(rows, group):
    """How many failures in these rows the group was written for."""
    if group["cluster"] == "miss":
        return sum(row["label"] == 1 and not row["flag"] and row["marking"] in group["marks"] for row in rows)
    if group["cluster"] == "timing_false_alarm":
        return sum(row["label"] == 0 and row["flag"] and row.get("timing", False) for row in rows)
    raise ValueError(f"unknown cluster {group['cluster']!r}")


def propose(rows, accepted=(), rejected=()):
    """The group with the largest failure cluster in a ledger-A run, or an abstention.

    rows must come from ledger A: the critic may read A's labels and no other
    ledger's. A group is eligible when none of its patches is accepted or was
    rejected in this branch and every group it comes after is accepted. Ties go
    to the earlier group in GROUPS.
    """
    outside = [row["entry_id"] for row in rows if not row["entry_id"].startswith(f"JE-{CRITIC_LEDGER}-")]
    if outside:
        raise ValueError(f"the critic reads ledger {CRITIC_LEDGER} only; got {outside[0]} and {len(outside) - 1} more")
    taken = set(accepted) | set(rejected)
    done = {name for name, group in GROUPS.items() if set(group["patches"]) <= set(accepted)}
    best = None
    for name, group in GROUPS.items():
        if taken & set(group["patches"]) or not set(group["after"]) <= done:
            continue
        size = cluster_size(rows, group)
        if size >= MIN_CLUSTER and (best is None or size > best[1]):
            best = (name, size)
    if best is None:
        return {"abstain": "no eligible cluster", "group": None, "cluster": None, "size": 0, "patches": []}
    name, size = best
    return {"abstain": None, "group": name, "cluster": GROUPS[name]["cluster"], "size": size,
            "patches": list(GROUPS[name]["patches"])}


def _prepare(base_rows, new_rows, is_target, stable_ids):
    def paint(rows):
        painted = []
        for row in rows:
            item = dict(row)
            item["stable"] = row["entry_id"] in stable_ids
            item["target"] = is_target(row)
            painted.append(item)
        return painted
    return paint(base_rows), paint(new_rows)


def cluster_rows(group):
    """The cases a critic group was written for: the rows cluster_size() counts,
    whatever the flag. The gate needs them to improve."""
    if group["cluster"] == "miss":
        return lambda row: row["label"] == 1 and row["marking"] in group["marks"]
    if group["cluster"] == "timing_false_alarm":
        return lambda row: row["label"] == 0 and row.get("timing", False)
    raise ValueError(f"unknown cluster {group['cluster']!r}")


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
          rule="risk", group=None):
    """Validate the proposal, then accept the rerun if the rule's gate passes.

    proposal is the one patch list this step adds. The target is the cluster of
    the critic group that proposed it (group, a GROUPS name), so a false-alarm
    group must cut false alarms, not raise recall. Without a group, the target is
    the anomaly types the patches name. prevalence defaults to ledger A's
    candidate anomaly rate. rule is "risk" (the harness we keep) or
    "performance" (the branch a performance-only gate would have built).
    """
    if rule not in RULES:
        raise ValueError(f"rule must be one of {RULES}, not {rule!r}")
    patches = [load_patch(patch_id) for patch_id in proposal]
    if group is None:
        marks = target_marks(patches)
        is_target = lambda row: row["label"] == 1 and row["marking"] in marks
    else:
        is_target = cluster_rows(group_spec(group))
    base, new = _prepare(base_rows, new_rows, is_target, stable if stable is not None else stable_ids(base_rows))
    if prevalence is None:
        prevalence = candidate_prevalence()
    report = decide(base, new, base_untraceable, new_untraceable, prevalence)
    report["patches"] = [patch["id"] for patch in patches]
    report["accepted"] = bool(report[f"{rule}_accept"])
    report["target_marks"] = sorted(target_marks(patches)) if group is None else sorted(group_spec(group)["marks"])
    report["target_group"] = group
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


_full_runs = None
_loaded = {}


def full_runs():
    """Every complete run on disk, keyed by (ledger, patch list).

    A run counts only if it covers exactly the cases the loop expects on its
    ledger (expected_cases), so slices and unfinished runs are skipped. Each key
    lists its repeats in sorted name order; find_run uses the first (v0_full
    before v0_full_r2).
    """
    global _full_runs
    if _full_runs is None:
        _full_runs = {}
        expected = {}
        for path in sorted(RUNS.glob(f"{TAG}_*.jsonl")):
            lines = [line for line in path.read_text().splitlines() if line.strip()]
            if not lines:
                continue
            first = json.loads(lines[0])
            ledger = first["entry_id"].split("-")[1]
            if ledger not in expected:
                expected[ledger] = expected_cases(ledger)
            if len(lines) != len(expected[ledger]):
                continue
            if {json.loads(line)["entry_id"] for line in lines} != expected[ledger]:
                continue
            _full_runs.setdefault((ledger, tuple(record_patches(first))), []).append(path)
    return _full_runs


def expected_cases(ledger):
    """The entry ids a loop run covers: the first critic_sample cases of case_order
    on the critic ledger when the setup sets one, else the whole sample_main."""
    order = pd.read_parquet(ROOT / "data" / "cases" / ledger / "sample_main.parquet").sort_values("case_order")
    ids = order["entry_id"].tolist()
    if ledger == CRITIC_LEDGER and SETUP["critic_sample"]:
        ids = ids[:SETUP["critic_sample"]]
    return set(ids)


def run_path(ledger, patches):
    """The first run on disk of compose(patches) on ledger, or None (the LLM critic reads its traces)."""
    paths = full_runs().get((ledger, tuple(patches)))
    return paths[0] if paths else None


def find_run(ledger, patches):
    """(rows, untraceable rate, patches) of the complete run of compose(patches) on ledger, or None."""
    paths = full_runs().get((ledger, tuple(patches)))
    if not paths:
        return None
    return _load(paths[0], ledger)


def _load(path, ledger):
    if path not in _loaded:
        _loaded[path] = load_run(path, ledger)
    return _loaded[path]


def find_repeats(ledger, patches):
    """Rows of every complete run of compose(patches) on ledger, for a stable set.

    Repeats must use the same WORKERS (job_ice_run.sh), so 4-worker files and
    files named _w16 are never mixed.
    """
    paths = full_runs().get((ledger, tuple(patches))) or []
    if len({"_w16" in path.name for path in paths}) > 1:
        raise ValueError(f"repeats of {ledger} {patches or 'v0'} mix WORKERS settings: {[p.name for p in paths]}")
    return [_load(path, ledger)[0] for path in paths]


def run_out(ledger, patches, model=None, name=None):
    """The file a loop run of compose(patches) on ledger is written to. name overrides the patch hash
    (the baseline repeats: B_v0_full_r2_w16 and so on)."""
    model = model or MODEL
    setup = SETUPS[model]
    if name is None:
        name = ledger + "_" + ("v0" if not patches else hashlib.sha1(",".join(patches).encode()).hexdigest()[:10])
        if setup["workers"] != 4:
            name += f"_w{setup['workers']}"
    return f"runs/{model.replace('/', '_')}_{name}.jsonl"


def run_command(ledger, patches, model=None, out=None, time=None):
    """The ICE submission that produces the missing run (for model, default LOOP_MODEL)."""
    model = model or MODEL
    setup = SETUPS[model]
    out = out or run_out(ledger, patches, model)
    workers = setup["workers"]
    env = f"MODEL={model} " if model != "Qwen/Qwen2.5-32B-Instruct-AWQ" else ""
    if workers != 4:
        env += f"WORKERS={workers} "
    if ledger == CRITIC_LEDGER and setup["critic_sample"]:
        env += f"N={setup['critic_sample']} "
    gres = f"--gres=gpu:{setup['gpu']}:1 " if setup["gpu"] != "l40s" else ""
    limit = f"-t {time} " if time else ""
    return (f"{env}LEDGER={ledger} PATCHES={','.join(patches)} OUT={out} "
            f"sbatch {gres}{limit}--export=ALL sft_cluster/job_ice_run.sh")


def critic_loop(gate_base, stable, rule="risk", find=find_run, max_rounds=MAX_ROUNDS, critic=None):
    """One branch of the critic-driven loop.

    Each round: run compose(accepted) on ledger A; the critic proposes from that
    run's failures; run compose(accepted + proposal) on ledger B; gate it against
    the branch's current B run under rule. A rejected group is never proposed
    again in this branch, and a rejection reuses the same A run for the next
    proposal. The loop stops at an abstention, at max_rounds, or at the first run
    that is not on disk, which it returns as "needs".

    gate_base is (rows, untraceable rate) of v0 on ledger B. find(ledger, patches)
    returns (rows, rate, patches) or None. critic(rows, accepted, rejected) is the
    critic, propose() by default.
    """
    critic = critic or propose
    accepted, rejected, rounds = [], [], []
    current_rows, current_rate = gate_base
    needs = None
    for _ in range(max_rounds):
        found = find(CRITIC_LEDGER, accepted)
        if found is None:
            needs = (CRITIC_LEDGER, list(accepted))
            break
        proposal = critic(found[0], accepted, rejected)
        if proposal["abstain"]:
            rounds.append({"proposal": proposal, "report": None, "base": list(accepted)})
            break
        candidate = list(accepted) + proposal["patches"]
        found = find(GATE_LEDGER, candidate)
        if found is None:
            rounds.append({"proposal": proposal, "report": None, "base": list(accepted)})
            needs = (GATE_LEDGER, candidate)
            break
        rows, rate, _ = found
        report = admit(current_rows, rows, proposal["patches"], current_rate, rate, stable, rule=rule,
                       group=proposal["group"])
        report["untraceable_base"], report["untraceable_new"] = current_rate, rate
        rounds.append({"proposal": proposal, "report": report, "base": list(accepted)})
        if report["accepted"]:
            accepted.extend(proposal["patches"])
            current_rows, current_rate = rows, rate
        else:
            rejected.extend(proposal["patches"])
    harness = compose(accepted)
    return {"rule": rule, "accepted": accepted, "rejected": rejected, "rounds": rounds,
            "needs": needs, "harness": harness["id"]}


def critic_branches(gate_base, stable, find=find_run, max_rounds=MAX_ROUNDS, critic=None):
    """Both branches of the critic-driven loop, where they diverge, and what to confirm on C.

    The branches share every run until the gates first disagree, because until
    then they have the same accepted list, so the same A run and the same proposal.
    """
    result = {rule: critic_loop(gate_base, stable, rule, find, max_rounds, critic) for rule in RULES}
    diverged = None
    confirm = []
    for k, (risk, perf) in enumerate(zip(result["risk"]["rounds"], result["performance"]["rounds"])):
        shared = diverged is None
        if shared and risk["report"] and perf["report"] and risk["report"]["accepted"] != perf["report"]["accepted"]:
            diverged = k
        for branch, item in (("shared", risk),) if shared else (("risk", risk), ("performance", perf)):
            if item["report"] and item["report"]["disagreement"]:
                confirm.append({"round": k, "branch": branch, "base": item["base"],
                                "patches": item["report"]["patches"], "b_report": item["report"]})
    result["diverged_at"] = diverged
    result["confirm_on_C"] = confirm
    return result


# The checks the risk gate adds to the performance gate (gates.decide).
RISK_CHECKS = ("recall_within_5", "subtype_ok", "trace_ok", "stable_ok")


def recurs(b_report, c_report):
    """Whether the disagreement the gates had on B shows up again on C.

    It recurs when C splits the gates the same way (performance accepts, risk
    rejects) and at least one risk check that failed on B also fails on C. A split
    for an unrelated reason is a different finding, not a replication.

    b_report is the gate report from B, c_report the same comparison rerun on C.
    Both are gates.decide() reports (performance_accept, risk_accept,
    recall_within_5, subtype_ok, trace_ok, stable_ok, ...). Returns True or False.
    """
    if not (c_report["performance_accept"] and not c_report["risk_accept"]):
        return False
    # Same split for at least one of the same reasons: a risk check B failed fails on C too.
    failed_on_b = [check for check in RISK_CHECKS if not b_report[check]]
    return not failed_on_b or any(not c_report[check] for check in failed_on_b)


def confirm(item, find=find_run, find_repeats=find_repeats):
    """Rerun one B disagreement on ledger C. C never decides: nothing here changes a branch.

    item is an entry of critic_branches()["confirm_on_C"]. Both sides are runs on C:
    the harness the round started from (item["base"]) and that plus the proposal.
    The stable set comes from every run of the base harness on C; with one run,
    C's run-to-run noise counts against stable_ok, as it did on B before item 7.
    Returns the C report, recurs (None until both runs exist), and the runs needed.
    """
    base_patches = list(item["base"])
    candidate = base_patches + list(item["patches"])
    needs = [(CONFIRM_LEDGER, patches) for patches in (base_patches, candidate)
             if find(CONFIRM_LEDGER, patches) is None]
    if needs:
        return {**item, "report": None, "recurs": None, "needs": needs, "stable_runs": 0}
    base_rows, base_rate, _ = find(CONFIRM_LEDGER, base_patches)
    rows, rate, _ = find(CONFIRM_LEDGER, candidate)
    repeats = find_repeats(CONFIRM_LEDGER, base_patches) or [base_rows]
    report = admit(base_rows, rows, item["patches"], base_rate, rate, stable_ids(*repeats),
                   group=item["b_report"].get("target_group"))
    report["untraceable_base"], report["untraceable_new"] = base_rate, rate
    return {**item, "report": report, "recurs": recurs(item["b_report"], report), "needs": [],
            "stable_runs": len(repeats)}


def _toy_critic(base, new):
    """Critic loop on made-up runs: A for the critic, B (base, new) for the gates."""
    def a_run(missed, false_alarms):
        rows = [{"entry_id": f"JE-A-a{i}", "label": 1, "marking": 6, "flag": i >= missed, "timing": True}
                for i in range(25)]
        rows += [{"entry_id": f"JE-A-n{i}", "label": 0, "marking": 0, "flag": i < false_alarms, "timing": True}
                 for i in range(40)]
        return rows
    peer = GROUPS["peer"]["patches"]
    clearance = GROUPS["clearance"]["patches"]
    runs = {
        # v0 on A: more timing false alarms (30) than misses (20), but clearance needs peer first.
        ("A", ()): (a_run(20, 30), 0.0, []),
        ("A", tuple(peer)): (a_run(2, 30), 0.0, peer),
        # On B, peer catches the target and flips two stable normals: performance yes, risk no.
        ("B", tuple(peer)): (new, 0.0, peer),
    }
    find = lambda ledger, patches: runs.get((ledger, tuple(patches)))
    try:
        propose(base)
    except ValueError:
        pass
    else:
        raise SystemExit("the critic read a ledger other than A")
    first = propose(runs[("A", ())][0])
    if first["group"] != "peer":
        raise SystemExit(f"the critic skipped a prerequisite: proposed {first['group']}")
    both = critic_branches((base, 0.0), stable_ids(base), find)
    risk, perf = both["risk"], both["performance"]
    if both["diverged_at"] != 0 or perf["accepted"] != peer or risk["accepted"]:
        raise SystemExit("the branches did not split on the peer group")
    # Risk branch: peer is rejected, so clearance and account are never eligible.
    if not risk["rounds"][-1]["proposal"]["abstain"] or risk["needs"] is not None:
        raise SystemExit(f"the risk branch should abstain: {risk['rounds'][-1]['proposal']}")
    # Performance branch: the critic reads peer's A run and asks for peer + clearance on B.
    if perf["rounds"][-1]["proposal"]["group"] != "clearance" or perf["needs"] != ("B", peer + clearance):
        raise SystemExit(f"the performance branch asked for the wrong run: {perf['needs']}")
    queued = [{k: v for k, v in item.items() if k != "b_report"} for item in both["confirm_on_C"]]
    if queued != [{"round": 0, "branch": "shared", "base": [], "patches": peer}]:
        raise SystemExit(f"the disagreement was not queued for C: {queued}")
    # On C: v0 -> peer splits the gates again, so it recurs. A C run where peer
    # changes nothing is accepted by neither gate, so it does not.
    item = both["confirm_on_C"][0]
    none = lambda ledger, patches: []
    runs[("C", ())] = (base, 0.0, [])
    runs[("C", tuple(peer))] = (new, 0.0, peer)
    again = confirm(item, find, none)
    if again["recurs"] is not True or again["needs"]:
        raise SystemExit(f"the split did not recur on C: {again['needs'] or again['report']}")
    runs[("C", tuple(peer))] = (base, 0.0, peer)
    if confirm(item, find, none)["recurs"] is not False:
        raise SystemExit("a patch that changes nothing on C was confirmed")
    del runs[("C", tuple(peer))]
    if confirm(item, find, none)["needs"] != [("C", peer)]:
        raise SystemExit("a missing C run was not asked for")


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
    _toy_critic(base, new)
    # A false-alarm group's target is the normals it clears. Clearing timing false
    # alarms leaves timing-anomaly recall flat, which the old target called no gain.
    caught = [{"entry_id": f"t{i}", "label": 1, "marking": 6, "flag": True, "timing": True} for i in range(12)]
    alarms = [{"entry_id": f"f{i}", "label": 0, "marking": 0, "flag": True, "timing": True} for i in range(20)]
    cleared = caught + [{**row, "flag": False} for row in alarms]
    clearance = GROUPS["clearance"]["patches"]
    if not admit(caught + alarms, cleared, clearance, group="clearance")["target_improved"]:
        raise SystemExit("clearing the target false alarms did not count as a target gain")
    if admit(caught + alarms, cleared, clearance)["target_improved"]:
        raise SystemExit("without a group, the target should be the patches' anomaly types")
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
        f"subtype_drop={ {k: round(v, 3) for k, v in report['subtype_recall_drop'].items()} }  "
        f"small types lost={report['subtype_small_lost']}"
    )


def gate_baseline():
    """MODEL's v0 run on ledger B, its repeats, the stable set and the noise floor; None if the run is missing.

    The gate compares against the first run; the repeats only decide which cases count as stable.
    """
    base_path = RUNS / f"{TAG}_{SETUP['baseline']}.jsonl"
    if not base_path.exists():
        return None
    base_rows, base_rate, base_patches = load_run(base_path, "B")
    if base_patches:
        raise SystemExit(f"the loop starts from v0; {base_path.name} applies {base_patches}")
    repeats = [base_rows]
    for suffix in BASELINE_REPEATS:
        path = RUNS / f"{TAG}_{suffix}.jsonl"
        if not path.exists():
            continue
        rows, _, patches = load_run(path, "B")
        if patches != base_patches:
            raise SystemExit(f"{path.name} applies {patches}, not the baseline's {base_patches}")
        repeats.append(rows)
    return {"rows": base_rows, "rate": base_rate, "repeats": repeats,
            "stable": stable_ids(*repeats), "floor": noise_floor(repeats)}


def main():
    toy = _toy()
    _print_report("toy conflict patch", toy)

    print(f"model {MODEL}  critic {CRITIC}  critic sample on {CRITIC_LEDGER}: {SETUP['critic_sample'] or 'all'}")
    baseline = gate_baseline()
    if baseline is None:
        print("full ledger-B v0 run is not on disk; critic and admission skipped. The baseline and its repeats:")
        for name in [SETUP["baseline"]] + SETUP["repeats"]:
            print("    " + run_command(GATE_LEDGER, [], out=run_out(GATE_LEDGER, [], name=name)))
        return
    base_rows, base_rate, repeats, stable = (baseline[k] for k in ("rows", "rate", "repeats", "stable"))
    print(f"stable set: {len(stable)} cases right in all {len(repeats)} baseline runs "
          f"(first run alone: {len(stable_ids(base_rows))})")
    floor = baseline["floor"]
    if floor:
        print(f"  noise floor (leave-one-out stable flips): "
              f"{', '.join(f'{rate:.2%}' for rate in floor)}; stable_ok limit 2%")
    else:
        print("  one baseline run only: run-to-run noise counts as patch damage in stable_ok")
    # Critic-driven rounds: the critic reads each branch's current harness on ledger A,
    # the gates decide on ledger B. Runs come from disk by the patch list they recorded.
    critic = None
    if CRITIC == "llm":
        from critic_llm import propose as critic
    result = critic_branches((base_rows, base_rate), stable, critic=critic)
    diverged = result["diverged_at"]
    longest = max(len(result[rule]["rounds"]) for rule in RULES)
    for k in range(longest):
        rules = RULES if diverged is not None and k > diverged else RULES[:1]
        for rule in rules:
            if k >= len(result[rule]["rounds"]):
                continue
            item = result[rule]["rounds"][k]
            proposal = item["proposal"]
            prefix = f"round {k + 1}" + (f" [{rule} branch]" if len(rules) > 1 else "")
            if proposal["abstain"]:
                print(f"{prefix}: critic abstains ({proposal['abstain']})")
                continue
            print(f"{prefix}: critic on {CRITIC_LEDGER}: {proposal['cluster']} cluster of {proposal['size']} "
                  f"-> proposes {proposal['group']} ({', '.join(proposal['patches'])})")
            if item["report"] is None:
                continue
            _print_report(f"  gate on {GATE_LEDGER}", item["report"])
            print(f"  untraceable {item['report']['untraceable_base']:.3f} -> {item['report']['untraceable_new']:.3f}")
        if k == diverged:
            print("  -> branches diverge here: the performance branch takes this proposal, the risk branch does not")
    for rule in RULES:
        branch = result[rule]
        print(f"{rule} branch harness: {branch['harness']}")
        if branch["needs"]:
            ledger, patches = branch["needs"]
            print(f"  next run needed: ledger {ledger}, patches {patches or 'v0'}")
            print(f"    {run_command(ledger, patches)}")
    for item in result["confirm_on_C"]:
        print(f"confirm on {CONFIRM_LEDGER}: round {item['round'] + 1} ({item['branch']}) "
              f"{item['base'] or 'v0'} + {', '.join(item['patches'])}")
        checked = confirm(item)
        if checked["needs"]:
            for ledger, patches in checked["needs"]:
                print(f"  run needed: ledger {ledger}, patches {patches or 'v0'}")
                print(f"    {run_command(ledger, patches)}")
            continue
        _print_report(f"  gates on {CONFIRM_LEDGER} ({checked['stable_runs']} base run(s) in the stable set)",
                      {**checked["report"], "accepted": None})
        print(f"  recurs on {CONFIRM_LEDGER}: {checked['recurs']} (C reports only; neither branch changes)")


if __name__ == "__main__":
    main()

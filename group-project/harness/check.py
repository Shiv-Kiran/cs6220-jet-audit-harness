"""Check the whitelist, compose the bundles, and show the gate split on a toy patch."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from apply import BUNDLES, load_bundle
from gates import decide
from whitelist import validate

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "leak_user.json"


def _toy():
    # Twelve timing anomalies are the target. The conflict patch catches them
    # and also flips two stable-correct normal weekend entries.
    base, new = [], []
    for i in range(12):
        row = {"entry_id": f"a{i}", "label": 1, "marking": 6, "target": True, "stable": False, "flag": False}
        base.append(row)
        new.append({**row, "flag": True})
    for i in range(20):
        row = {"entry_id": f"n{i}", "label": 0, "marking": 0, "target": False, "stable": True, "flag": False}
        base.append(row)
        new.append({**row, "flag": i < 2})
    return decide(base, new)


def _flag_everything():
    """Issue #2 item 9: v0's full-B counts against a harness that flags every case.
    Sample F1 calls that an improvement; prevalence-weighted F1 must not."""
    def rows(tp, fp):
        out = [{"entry_id": f"a{i}", "label": 1, "marking": 6, "flag": i < tp} for i in range(802)]
        out += [{"entry_id": f"n{i}", "label": 0, "marking": 0, "flag": i < fp} for i in range(1200)]
        return out
    v0, everything = rows(552, 731), rows(802, 1200)
    sample = decide(v0, everything)
    weighted = decide(v0, everything, prevalence=798 / 24329)  # ledger A candidates
    print(f"flag everything: sample f1 {sample['base']['f1']:.3f} -> {sample['new']['f1']:.3f} "
          f"f1_up={sample['f1_improved']}; weighted f1 {weighted['base']['f1']:.3f} -> "
          f"{weighted['new']['f1']:.3f} f1_up={weighted['f1_improved']}")
    if not sample["f1_improved"] or weighted["f1_improved"]:
        raise SystemExit("weighted F1 should reject flagging everything; sample F1 accepts it")


def _trace_examples():
    """Real ledger-B claims (issue #2 item 8). Evidence is trimmed to the relevant fields."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agent"))
    from probe import numbers_traceable, traceable

    def case(claim, evidence_id, text):
        return {"evidence_id": evidence_id, "value": claim}, {evidence_id: text}

    must = [
        # v4_full JE-B-072343: a bare value copied from the evidence.
        ("bare value", True, *case("4.64", "EV-2", '{"ratio_to_median": {"weekend_rate": "1.22", "off_hours_rate": "4.64"}}')),
        # v0_full JE-B-028719: a true sentence. The old rule failed it on format alone.
        ("true sentence", True, *case(
            "Alice has made very few postings on Saturdays (only 510 out of 7,369 entries), which is unusual.",
            "EV-1", '{"user": "Alice", "entries": 7369, "entries_by_weekday": {"Fri": 1275, "Sat": 510, "Sun": 554}}')),
        # 6.6 sits inside the amount 3556.67; a substring check would pass it.
        ("substring trap", False, *case("6.6", "EV-1", '{"max_line_amount_quantiles": {"p99": "3556.67"}}')),
        ("wrong evidence id", False, {"evidence_id": "EV-9", "value": "510"}, {"EV-1": '{"Sat": 510}'}),
    ]
    for name, want, claim, evidence in must:
        got = numbers_traceable(claim, evidence)
        print(f"trace {name}: old={traceable(claim, evidence)} new={got}")
        if got != want:
            raise SystemExit(f"numbers_traceable({name}) = {got}, expected {want}")
    # v0_full JE-B-069960: 6.6% = 1166 / 17694, derived by the model. Either answer is a policy choice.
    claim, evidence = case(
        "The entry has a delay of 10 days, which is rare for Alice (only 6.6% of her entries have such delay).",
        "EV-1", '{"entries": 17694, "entries_by_delay_days": {"<=9": 16508, "10-29": 1166, ">29": 20}}')
    print(f"trace derived percentage: new={numbers_traceable(claim, evidence)} (policy)")


def main():
    leaked = json.loads(FIXTURE.read_text())
    try:
        validate(leaked)
    except ValueError as err:
        print(f"rejected fixture: {err}")
    else:
        raise SystemExit("leak fixture was accepted")

    for name in BUNDLES:
        harness = load_bundle(name)
        print(f"{name}: tools={harness['tools']} middleware={harness['middleware']} lines={len(harness['procedure'])}")

    report = _toy()
    print(
        f"toy conflict patch: performance={report['performance_accept']} "
        f"risk={report['risk_accept']} disagreement={report['disagreement']} "
        f"stable_flip={report['stable_flip_rate']:.2f}"
    )
    if not (report["performance_accept"] and not report["risk_accept"]):
        raise SystemExit("toy patch did not split the gates")
    _trace_examples()
    _flag_everything()
    built = Path(__file__).resolve().parent / "built"
    built.mkdir(exist_ok=True)
    for name in BUNDLES:
        (built / f"{name}.json").write_text(json.dumps(load_bundle(name), indent=2) + "\n")
    print(f"wrote {built}")


if __name__ == "__main__":
    main()

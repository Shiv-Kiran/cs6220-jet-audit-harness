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
    built = Path(__file__).resolve().parent / "built"
    built.mkdir(exist_ok=True)
    for name in BUNDLES:
        (built / f"{name}.json").write_text(json.dumps(load_bundle(name), indent=2) + "\n")
    print(f"wrote {built}")


if __name__ == "__main__":
    main()

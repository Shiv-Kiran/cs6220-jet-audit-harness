"""Compose a harness from the base and a list of whitelisted patches."""
import copy
import json
from pathlib import Path

from whitelist import validate

ROOT = Path(__file__).resolve().parent
PATCHES = ROOT / "patches"

# Bundles the experiment actually runs. weekend_multiple is the conflict patch.
BUNDLES = {
    "v0": [],
    "v_peer": ["peer_rate", "money_trail", "typical_peer", "force_reviewer"],
    "v_share": ["peer_rate", "money_trail", "typical_peer", "force_reviewer", "conditional_share"],
    "v_conflict": ["peer_rate", "money_trail", "typical_peer", "force_reviewer", "weekend_multiple"],
    "v_clear": ["peer_rate", "money_trail", "typical_peer", "force_reviewer", "clear_unless_peer", "force_clearance"],
    # E4/E6: the static Investigator/Reviewer system. Not a critic proposal.
    "v_reviewer": ["reviewer"],
    "v_account": ["peer_rate", "money_trail", "typical_peer", "force_reviewer", "clear_unless_peer", "force_clearance",
                  "account_rarity", "linkage_check", "keep_other_signal", "force_hold"],
}


def load_json(path):
    return json.loads(Path(path).read_text())


def apply_patch(harness, patch):
    validate(patch)
    updated = copy.deepcopy(harness)
    op = patch["op"]
    if op == "add_procedure":
        if patch["text"] not in updated["procedure"]:
            updated["procedure"].append(patch["text"])
    elif op == "add_tool":
        if patch["tool"] not in updated["tools"]:
            updated["tools"].append(patch["tool"])
        if patch.get("enrich_user_profile"):
            updated["enrich_user_profile"] = True
    elif op == "set_middleware":
        updated["middleware"].update(patch["middleware"])
    if patch["id"] not in updated["applied"]:
        updated["applied"].append(patch["id"])
    return updated


def compose(patch_ids):
    harness = load_json(ROOT / "base.json")
    by_id = {load_json(path)["id"]: load_json(path) for path in sorted(PATCHES.glob("*.json"))}
    unknown = [name for name in patch_ids if name not in by_id]
    if unknown:
        raise ValueError(f"unknown patches {unknown}")
    for name in patch_ids:
        harness = apply_patch(harness, by_id[name])
    harness["id"] = "v0" if not patch_ids else "v_" + "+".join(patch_ids)
    return harness


def load_bundle(name):
    if name not in BUNDLES:
        raise ValueError(f"unknown bundle {name}; choose {sorted(BUNDLES)}")
    harness = compose(BUNDLES[name])
    harness["id"] = name
    return harness

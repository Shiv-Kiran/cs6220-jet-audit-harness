"""Run the Gronewald generator with randomized identities for leak-free RL training ledgers.

In the stock generator every unusual-user anomaly (M1-M6) is injected under one fixed user
(Max, Fred, or David) and M7 always uses account 1200, so training on stock labels teaches
user/account identities rather than auditing. This script executes the same notebook cells as
generate_ledger.py with per-seed randomization:

- users: the six original users keep their scenario roles; 0-3 extra users join random scenario
  user lists; at export every user is renamed from NAME_POOL (excluding the six original names),
  in both `user` and `text`
- anomaly users: each of M1-M6 is injected under a random user; M2's two source users are random
- injection counts: each of M1-M8 is scaled by a random factor in [0.4, 2.0]
- decoy: with probability 0.6, one clean user gets 15-50% of entries shifted to 18:00-21:59
  (normal labels), so high off-hours activity alone does not mark an anomalous user
- shadow bank account (M7): renumbered from 1200 to a random code in SHADOW_ACCOUNTS

The configuration (role map, scales, names) is drawn from an independent RNG stream and saved
next to the CSV; it reveals the labels and belongs in heldout/.

Usage:
    python data/generate_random_ledger.py SEED OUT_DIR [--notebook PATH]

Writes OUT_DIR/journal_entries_random_<SEED>.csv and OUT_DIR/config_<SEED>.json.
"""
import argparse
import contextlib
import io
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent
DEFAULT_NOTEBOOK = DATA_DIR / "raw" / "synthetic_data_4203.ipynb"
LAST_GENERATION_CELL = 87

BASE_USERS = ["Alice", "Bob", "Charlie", "David", "Fred", "Max"]
SCENARIOS = {
    "S1": '    users = ["Alice", "Bob", "David", "Max"]\n    frames["df1_1"]',
    "S4": '    users = ["Alice", "Bob", "David"]\n    frames["df4_1"]',
    "S5": '    users = ["Alice", "Bob"]\n    frames["df5_1"]',
    "S6": '    users = ["Bob", "Charlie", "Fred"]\n    frames["df6_1"]',
    "FU": 'FOLLOW_UP_USERS = ["Alice", "Bob", "David", "Max"]',
}
BASE_COUNTS = {"M1": 60, "M2a": 12, "M2b": 18, "M3": 60, "M4": 60, "M5": 50, "M6": 125, "M7": 30, "M8": 20}
SHADOW_ACCOUNTS = ["1110", "1120", "1150", "1210", "1220", "1250", "1290"]
MONTHS = {
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
}
NAME_POOL = sorted(set("""
Aaron Abby Adam Adrian Agnes Aiden Alan Albert Alex Alfred Amanda Amber Amelia Amy Andrea Andrew Angela Anita Anna
Anne Anthony Arthur Audrey Ava Barbara Beatrice Ben Benjamin Bernard Beth Bianca Brenda Brian Bruce Caleb Carl Carla
Carmen Carol Caroline Catherine Cecilia Chloe Chris Christina Clara Claudia Colin Connor Craig Cynthia Daisy Damian
Daniel Daniela Dennis Derek Diana Diane Dominic Donna Dora Dylan Edgar Edith Edward Eileen Elena Eli Elias Elisa
Ella Emil Emily Emma Eric Erica Erik Esther Ethan Eva Evelyn Felix Fiona Florian Frances Frank Gabriel Gavin Georg
George Gerald Gina Gloria Grace Greta Gustav Hannah Harold Harry Hazel Helen Henry Hugo Ian Ida Ingrid Irene Isaac
Isabel Ivan Jack Jacob Jake James Jane Janet Jasper Jean Jenna Jeremy Jessica Joan Joel Johanna John Jonas Joseph
Josephine Joyce Judith Julian Karen Karl Kate Kathy Keith Kevin Klara Kurt Laura Lena Leo Leon Leonie Lewis Linda
Lisa Liam Lorenz Louis Lucas Lucy Luis Luke Lydia Magnus Malte Marco Margaret Maria Marie Mark Marta Martin Mary
Mason Matthew Megan Melanie Mia Michael Mila Milo Miriam Monica Nadia Nancy Natalie Neil Nina Noah Nora Oliver
Olivia Oscar Owen Pamela Patrick Paul Paula Peter Philip Rachel Ralph Rebecca Rita Robert Robin Roger Rosa Ruby
Ruth Ryan Sabine Samuel Sandra Sara Scott Sean Sebastian Simon Sophia Stella Stefan Susan Sven Sylvia Tanja Teresa
Theo Thomas Tim Tobias Tom Tina Ulrich Ursula Valerie Vera Victor Viktor Vincent Walter Wendy William Xenia Yara
Yusuf Zoe
""".split()) - set(BASE_USERS) - MONTHS)
assert len(NAME_POOL) >= 100


def draw_config(seed):
    rng = np.random.default_rng(seed + 7_777_777)
    extras = [f"Extra{i}" for i in range(1, int(rng.integers(0, 4)) + 1)]
    users = BASE_USERS + extras
    scenarios = {k: [] for k in SCENARIOS}
    for u in extras:
        for k in rng.choice(list(SCENARIOS), size=int(rng.integers(1, 4)), replace=False):
            scenarios[k].append(u)
    roles = {f"M{m}": str(rng.choice(users)) for m in range(1, 7)}
    cash_users = ["Bob", "Charlie", "Fred"] + scenarios["S6"]
    m2_sources = [str(u) for u in rng.choice([u for u in cash_users if u != roles["M2"]], size=2, replace=False)]
    scale = {m: float(rng.uniform(0.4, 2.0)) for m in ["M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8"]}
    counts = {k: max(1, int(round(v * scale[k[:2]]))) for k, v in BASE_COUNTS.items()}
    free = [u for u in users if u not in roles.values()]
    decoy = None
    if free and rng.random() < 0.6:
        decoy = {"user": str(rng.choice(free)), "share": float(rng.uniform(0.15, 0.5))}
    names = [str(n) for n in rng.choice(NAME_POOL, size=len(users), replace=False)]
    return {
        "seed": seed,
        "users": users,
        "extra_users_in": scenarios,
        "anomaly_user": roles,
        "m2_source_users": m2_sources,
        "count_scale": scale,
        "per_year_counts": counts,
        "decoy": decoy,
        "shadow_account": str(rng.choice(SHADOW_ACCOUNTS)),
        "rename": dict(zip(users, names)),
        "entry_id_letter": str(rng.choice(list("EFGHJKLMNPQRSTUVWXYZ"))),
    }


def replace_once(source, old, new):
    assert source.count(old) == 1, f"expected exactly one occurrence of {old!r}, found {source.count(old)}"
    return source.replace(old, new)


def patch(source, cfg):
    source, n = re.subn(r"^SEED = 42$", f"SEED = {cfg['seed']}", source, flags=re.M)
    assert n == 1
    source = replace_once(
        source,
        '"bank2": {"account": "1200", "name": "Bank"}',
        f'"bank2": {{"account": "{cfg["shadow_account"]}", "name": "Bank"}}',
    )
    for key, old in SCENARIOS.items():
        head, tail = old.split("]", 1)
        source = replace_once(source, old, head + "".join(f', "{u}"' for u in cfg["extra_users_in"][key]) + "]" + tail)

    assign = re.compile(r'(journal_year\.loc\[journal_year\["posting_id"\] == posting_id, "user"\] = )"(\w+)"')
    found = [m.group(2) for m in assign.finditer(source)]
    assert found == ["Max", "Fred", "Fred", "David", "Max", "Fred"], found
    roles = iter(cfg["anomaly_user"][f"M{m}"] for m in range(1, 7))
    source = assign.sub(lambda m: f'{m.group(1)}"{next(roles)}"', source)

    c, (src_a, src_b) = cfg["per_year_counts"], cfg["m2_source_users"]
    for old, new in [
        ("_sample_list(ln1000, 60, rng)", f"_sample_list(ln1000, {c['M1']}, rng)"),
        (
            'jet_filter10["user"] == "Bob", "posting_id"].unique(), 12, rng)',
            f'jet_filter10["user"] == "{src_a}", "posting_id"].unique(), {c["M2a"]}, rng)',
        ),
        (
            'jet_filter10["user"] == "Charlie", "posting_id"].unique(), 18, rng)',
            f'jet_filter10["user"] == "{src_b}", "posting_id"].unique(), {c["M2b"]}, rng)',
        ),
        ("_sample_list(jet17_2_ids, 60, rng)", f"_sample_list(jet17_2_ids, {c['M3']}, rng)"),
        ("_sample_list(jet17_3_ids, 60, rng)", f"_sample_list(jet17_3_ids, {c['M4']}, rng)"),
        (
            '_sample_list(jet18nwh["posting_id"].unique().tolist(), 50, rng)',
            f'_sample_list(jet18nwh["posting_id"].unique().tolist(), {c["M5"]}, rng)',
        ),
        (
            '_sample_list(jet18_n1000["posting_id"].unique().tolist(), 125, rng)',
            f'_sample_list(jet18_n1000["posting_id"].unique().tolist(), {c["M6"]}, rng)',
        ),
        ("_sample_list(bank2_pool, 30, rng)", f"_sample_list(bank2_pool, {c['M7']}, rng)"),
        ("    n_postings=20,        # number of affected", f"    n_postings={c['M8']},        # number of affected"),
    ]:
        source = replace_once(source, old, new)

    if cfg["decoy"]:
        decoy = (
            "\n_decoy_rng = np.random.default_rng(SEED + 9_999)\n"
            f"_decoy_ids = journal_entries.loc[journal_entries['user'] == {cfg['decoy']['user']!r}, 'posting_id'].unique()\n"
            f"_decoy_ids = _decoy_rng.choice(_decoy_ids, size=int(len(_decoy_ids) * {cfg['decoy']['share']}), replace=False)\n"
            "_decoy_hour = pd.Series(_decoy_rng.integers(18, 22, size=len(_decoy_ids)), index=_decoy_ids)\n"
            "_decoy_rows = journal_entries['posting_id'].isin(_decoy_ids)\n"
            "_t = journal_entries.loc[_decoy_rows, 'entered_date']\n"
            "journal_entries.loc[_decoy_rows, 'entered_date'] = _t.dt.normalize() + pd.to_timedelta("
            "journal_entries.loc[_decoy_rows, 'posting_id'].map(_decoy_hour).to_numpy(), unit='h') + "
            "pd.to_timedelta(_t.dt.minute * 60 + _t.dt.second, unit='s')\n"
        )
        source = replace_once(source, "# timely recording preprocessing\n", decoy + "# timely recording preprocessing\n")
    return "from __future__ import annotations\n" + source


def rename(csv_path, cfg):
    df = pd.read_csv(csv_path, sep=";", dtype=str, keep_default_na=False)
    mapping = cfg["rename"]
    assert set(df["user"]) <= set(mapping), set(df["user"]) - set(mapping)
    df["user"] = df["user"].map(mapping)
    pattern = re.compile(r"\b(" + "|".join(map(re.escape, mapping)) + r")\b")
    df["text"] = df["text"].str.replace(pattern, lambda m: mapping[m.group(1)], regex=True)
    left = [u for u in BASE_USERS if df["text"].str.contains(rf"\b{u}\b").any()]
    assert not left, f"original names remain in text: {left}"
    df.to_csv(csv_path, sep=";", index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("seed", type=int)
    ap.add_argument("out_dir")
    ap.add_argument("--notebook", default=str(DEFAULT_NOTEBOOK))
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    notebook = Path(args.notebook).resolve()
    if not notebook.exists():
        raise SystemExit(
            f"Generator notebook not found: {notebook}\n"
            "Download synthetic_data_4203.ipynb from https://doi.org/10.5281/zenodo.22014653"
        )

    cfg = draw_config(args.seed)
    cells = json.loads(notebook.read_text())["cells"][: LAST_GENERATION_CELL + 1]
    source = patch("\n\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code"), cfg)
    os.chdir(out_dir)
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(source, str(notebook), "exec"), {"__name__": "__generator__"})
    export = out_dir / f"journal_entries_final_2026_scope_{args.seed}.csv"
    target = out_dir / f"journal_entries_random_{args.seed}.csv"
    export.rename(target)
    rename(target, cfg)
    (out_dir / f"config_{args.seed}.json").write_text(json.dumps(cfg, indent=2) + "\n")
    print(f"seed {args.seed}: wrote {target}")


if __name__ == "__main__":
    main()

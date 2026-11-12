"""Run the published Gronewald generator notebook headlessly with a chosen seed.

The notebook (data/raw/synthetic_data_4203.ipynb, Zenodo 10.5281/zenodo.22014653)
is executed unmodified except for the SEED constant. Only the generation cells
(sections 0-8) run; the PCA plot and multi-seed comparison cells are skipped.

Usage: python3.9 scripts/generate_ledger.py SEED OUT_DIR
Writes OUT_DIR/journal_entries_final_2026_scope_<SEED>.csv (the notebook's own export).
"""
import contextlib
import io
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "data/raw/synthetic_data_4203.ipynb"
LAST_GENERATION_CELL = 87  # cell 88 starts "9 PCA and visualization"

seed, out_dir = int(sys.argv[1]), Path(sys.argv[2]).resolve()
out_dir.mkdir(parents=True, exist_ok=True)

cells = json.loads(NOTEBOOK.read_text())["cells"][: LAST_GENERATION_CELL + 1]
source = "\n\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
source, n = re.subn(r"^SEED = 42$", f"SEED = {seed}", source, flags=re.M)
assert n == 1, "seed constant not found exactly once"
# The notebook targets Python 3.10 (PEP 604 `str | None` annotations); deferring
# annotation evaluation lets the identical code run on Python 3.9.
source = "from __future__ import annotations\n" + source

os.chdir(out_dir)
log = io.StringIO()
with contextlib.redirect_stdout(log):
    exec(compile(source, str(NOTEBOOK), "exec"), {"__name__": "__generator__"})
(out_dir / f"generator_stdout_{seed}.txt").write_text(log.getvalue())
print(f"seed {seed}: wrote {out_dir / f'journal_entries_final_2026_scope_{seed}.csv'}")

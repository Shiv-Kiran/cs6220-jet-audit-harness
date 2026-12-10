"""Run the published Gronewald DIB General Ledger generator notebook headlessly with a chosen seed.

The notebook (data/raw/synthetic_data_4203.ipynb, Zenodo 10.5281/zenodo.22014653) is executed
unmodified except for the SEED constant. Only the generation cells (sections 0-8) run; the PCA
plot and multi-seed comparison cells are skipped.

Usage:
    python data/generate_ledger.py SEED OUT_DIR [--notebook PATH]

Writes OUT_DIR/journal_entries_final_2026_scope_<SEED>.csv.
"""
import argparse
import contextlib
import io
import json
import os
import re
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent
DEFAULT_NOTEBOOK = DATA_DIR / "raw" / "synthetic_data_4203.ipynb"
LAST_GENERATION_CELL = 87  # cell 88 starts "9 PCA and visualization"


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

    cells = json.loads(notebook.read_text())["cells"][: LAST_GENERATION_CELL + 1]
    source = "\n\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
    source, n = re.subn(r"^SEED = 42$", f"SEED = {args.seed}", source, flags=re.M)
    assert n == 1, "SEED constant not found exactly once"
    # Allow PEP 604 `str | None` annotations on Python 3.9 as well as 3.10+.
    source = "from __future__ import annotations\n" + source

    os.chdir(out_dir)
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        exec(compile(source, str(notebook), "exec"), {"__name__": "__generator__"})
    (out_dir / f"generator_stdout_{args.seed}.txt").write_text(log.getvalue())
    print(f"seed {args.seed}: wrote {out_dir / f'journal_entries_final_2026_scope_{args.seed}.csv'}")


if __name__ == "__main__":
    main()

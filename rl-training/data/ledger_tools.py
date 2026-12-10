"""Leak-closed as-of-date ledger feature extractor and single-turn EV-0 dossier builder.

Data invariants:
- Reads only runtime/<ledger>/ledger.parquet and cases/<ledger>/candidates.parquet (never labels).
- Every historical statistic is strictly as-of the case entry's `entered_date`.
- `related_entries` omits `user` on all linked entries to prevent cross-entry user leakage.

Pin pandas < 3.0 for deterministic JSON serialization and value_counts tie ordering.
"""
import json
from pathlib import Path

import pandas as pd

WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
HOURS = {"before 08:00": "<08", "08:00-17:59": "08-17", "18:00 or later": ">=18"}


def hour_bucket(hours):
    return pd.cut(hours, [-1, 7, 17, 24], labels=["before 08:00", "08:00-17:59", "18:00 or later"])


class Ledger:
    """In-memory read-only ledger for as-of-date audit queries."""

    def __init__(self, name, root):
        root = Path(root)
        lines = pd.read_parquet(root / "runtime" / name / "ledger.parquet")
        lines["amount"] = lines["amount"].astype(float)
        lines["document_date"] = pd.to_datetime(lines["document_date"])
        lines["delay_days"] = (lines["entered_date"] - lines["document_date"]).dt.days
        self.lines = lines
        self.entries = lines.groupby("entry_id").agg(
            user=("user", "first"),
            entered=("entered_date", "first"),
            ref=("ref_entry_id", "first"),
            delay=("delay_days", "first"),
            max_amount=("amount", "max"),
        )
        self.children = lines.dropna(subset=["ref_entry_id"]).groupby("ref_entry_id")["entry_id"].unique()
        assert lines["entered_date"].is_monotonic_increasing and self.entries["entered"].is_monotonic_increasing
        cand = pd.read_parquet(root / "cases" / name / "candidates.parquet")
        self.rules = dict(zip(cand["entry_id"], cand["jet_rules"]))

    def show(self, entry_id, with_user):
        ids = self.lines["entry_id"]
        rows = self.lines.iloc[ids.searchsorted(entry_id, "left") : ids.searchsorted(entry_id, "right")]
        cols = ["line_no", "gl_account", "gl_account_name", "amount", "cd_flag", "tax_rate", "text"]
        first = rows.iloc[0]
        head = {
            "entry_id": entry_id,
            "document_date": f"{first.document_date:%Y-%m-%d}",
            "posting_date": str(first.posting_date),
            "entered": f"{first.entered_date:%Y-%m-%d %H:%M:%S} ({WEEKDAYS[first.entered_date.weekday()]})",
            "entry_delay_days": int(first.delay_days),
            "ref_entry_id": first.ref_entry_id,
        }
        if with_user:
            head["user"] = first.user
        head["lines"] = [
            {c: (f"{v:.2f}" if c == "amount" else v) for c, v in r.items()}
            for r in rows[cols].to_dict("records")
        ]
        return head

    def _as_of(self, case):
        t = self.entries.at[case, "entered"]
        hist = self.lines.iloc[: self.lines["entered_date"].searchsorted(t, side="right")]
        ent = self.entries.iloc[: self.entries["entered"].searchsorted(t, side="right")]
        return hist, ent

    def user_profile(self, user, case):
        hist, ent = self._as_of(case)
        mine, e = hist[hist["user"] == user], ent[ent["user"] == user]
        if e.empty:
            return {"user": user, "entries": 0}
        return {
            "user": user,
            "entries": len(e),
            "first_entered": f"{e['entered'].min():%Y-%m-%d}",
            "lines_by_account": mine["gl_account"].value_counts().head(12).to_dict(),
            "entries_by_weekday": {
                WEEKDAYS[k]: int(v) for k, v in e["entered"].dt.weekday.value_counts().sort_index().items()
            },
            "entries_by_hour": hour_bucket(e["entered"].dt.hour).value_counts().to_dict(),
            "entries_by_delay_days": pd.cut(
                e["delay"], [-999, 9, 29, 9999], labels=["<=9", "10-29", ">29"]
            ).value_counts().to_dict(),
            "max_line_amount_quantiles": {
                q: f"{e['max_amount'].quantile(p):.2f}"
                for q, p in [("p50", 0.5), ("p90", 0.9), ("p99", 0.99), ("max", 1)]
            },
        }

    def account_profile(self, gl_account, case):
        hist, _ = self._as_of(case)
        acc = hist[hist["gl_account"] == gl_account]
        if acc.empty:
            return {"gl_account": gl_account, "lines": 0}
        return {
            "gl_account": gl_account,
            "name": acc["gl_account_name"].iloc[0],
            "lines": len(acc),
            "amount_quantiles": {
                q: f"{acc['amount'].quantile(p):.2f}"
                for q, p in [("p50", 0.5), ("p90", 0.9), ("p99", 0.99), ("max", 1)]
            },
            "lines_by_cd_flag": acc["cd_flag"].value_counts().to_dict(),
            "lines_by_user": acc["user"].value_counts().to_dict(),
            "lines_by_weekday": {
                WEEKDAYS[k]: int(v) for k, v in acc["entered_date"].dt.weekday.value_counts().sort_index().items()
            },
            "lines_by_hour": hour_bucket(acc["entered_date"].dt.hour).value_counts().to_dict(),
        }

    def user_account_frequency(self, user, gl_account, case):
        hist, _ = self._as_of(case)
        acc = hist[hist["gl_account"] == gl_account]
        mine = acc[acc["user"] == user]
        return {
            "user": user,
            "gl_account": gl_account,
            "user_lines": len(mine),
            "user_lines_by_cd_flag": mine["cd_flag"].value_counts().to_dict(),
            "all_lines": len(acc),
            "user_share": f"{len(mine) / max(len(acc), 1):.4f}",
            "users_on_account": int(acc["user"].nunique()),
        }

    def amount_percentile(self, gl_account, amount, case):
        hist, _ = self._as_of(case)
        acc = hist[hist["gl_account"] == gl_account]["amount"]
        return {
            "gl_account": gl_account,
            "amount": f"{amount:.2f}",
            "lines": len(acc),
            "share_of_lines_at_or_below": f"{(acc <= amount).mean():.4f}" if len(acc) else None,
            "lines_at_or_above": int((acc >= amount).sum()),
        }

    def related_entries(self, case):
        parent = self.entries.at[case, "ref"]
        ids = set(self.children.get(case, []))
        if isinstance(parent, str):
            ids |= {parent, *self.children.get(parent, [])}
        ids.discard(case)
        return [self.show(i, with_user=False) for i in sorted(ids)]


def compact_entry(entry, **extra):
    keep = {**extra, "entered": entry["entered"], "delay_days": entry["entry_delay_days"]}
    keep["lines"] = [[l["gl_account"], l["amount"], l["cd_flag"], l["text"]] for l in entry["lines"]]
    return keep


def relation(rec, case, parent):
    if rec["entry_id"] == parent:
        return "referenced_by_case"
    return "references_case" if rec["ref_entry_id"] == case else "shares_reference"


def build_dossier(ledger, case):
    """Build the compact single-turn JSON evidence dossier (EV-0) for one candidate entry."""
    entry = ledger.show(case, with_user=True)
    user = entry["user"]
    accounts = sorted({l["gl_account"] for l in entry["lines"]})
    biggest = max(entry["lines"], key=lambda l: float(l["amount"]))
    profile = ledger.user_profile(user, case)
    profile = {k: v for k, v in profile.items() if k not in ("user", "first_entered")}
    if "entries_by_hour" in profile:
        profile["entries_by_hour"] = {HOURS[k]: v for k, v in profile["entries_by_hour"].items()}
    account = ledger.account_profile(biggest["gl_account"], case)
    related = ledger.related_entries(case)
    evidence = {
        "case": compact_entry(entry, user=user, has_reference=entry["ref_entry_id"] is not None),
        "jet_rules": list(ledger.rules[case]),
        "user_profile": profile,
        "user_account_frequency": [
            {
                k: v
                for k, v in ledger.user_account_frequency(user, a, case).items()
                if k in ("gl_account", "user_lines", "all_lines", "user_share", "users_on_account")
            }
            for a in accounts
        ],
        "largest_line_account": {
            k: account.get(k) for k in ("gl_account", "lines", "amount_quantiles", "lines_by_user")
        },
        "largest_line_percentile": ledger.amount_percentile(
            biggest["gl_account"], float(biggest["amount"]), case
        )["share_of_lines_at_or_below"],
        "related_entries": [compact_entry(r, relation=relation(r, case, entry["ref_entry_id"])) for r in related],
    }
    return json.dumps(evidence, separators=(",", ":"), default=str)

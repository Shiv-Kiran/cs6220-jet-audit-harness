"""Extra tool bodies. They read the same as-of ledger as the five base tools and never return another entry's user."""


def _as_of(ledger, case):
    t = ledger.entries.at[case, "entered"]
    hist = ledger.lines.iloc[: ledger.lines["entered_date"].searchsorted(t, side="right")]
    ent = ledger.entries.iloc[: ledger.entries["entered"].searchsorted(t, side="right")]
    return hist, ent


def _rate_frame(frame):
    n = len(frame)
    if n == 0:
        return None
    weekday = frame["entered"].dt.weekday
    hour = frame["entered"].dt.hour
    delay = frame["delay"]
    return {
        "entries": int(n),
        "weekend_rate": f"{(weekday >= 5).mean():.4f}",
        "off_hours_rate": f"{((hour < 8) | (hour > 17)).mean():.4f}",
        "delay_10_29_rate": f"{((delay >= 10) & (delay <= 29)).mean():.4f}",
        "delay_gt29_rate": f"{(delay > 29).mean():.4f}",
    }


def peer_rate(ledger, case, user):
    _, ent = _as_of(ledger, case)
    mine = _rate_frame(ent[ent["user"] == user]) or {"entries": 0}
    others = []
    for other, group in ent.groupby("user"):
        if other != user and len(group) >= 30:
            others.append(_rate_frame(group))
    summary = {"user": user, "self": mine, "peers_counted": len(others),
               "peer_median": {}, "peer_max": {}, "ratio_to_median": {}}
    if not others or "weekend_rate" not in mine:
        return summary
    for key in ("weekend_rate", "off_hours_rate", "delay_10_29_rate", "delay_gt29_rate"):
        vals = sorted(float(row[key]) for row in others)
        median = vals[len(vals) // 2]
        summary["peer_median"][key] = f"{median:.4f}"
        summary["peer_max"][key] = f"{vals[-1]:.4f}"
        if median > 0:
            summary["ratio_to_median"][key] = f"{float(mine[key]) / median:.2f}"
    return summary


def _mask(ent, slice_name):
    weekday = ent["entered"].dt.weekday
    hour = ent["entered"].dt.hour
    delay = ent["delay"]
    if slice_name == "weekend":
        return weekday >= 5
    if slice_name == "off_hours":
        return (hour < 8) | (hour > 17)
    if slice_name == "delay_10_29":
        return (delay >= 10) & (delay <= 29)
    if slice_name == "delay_gt29":
        return delay > 29
    return None


def conditional_share(ledger, case, user, slice_name):
    _, ent = _as_of(ledger, case)
    mask = _mask(ent, slice_name)
    if mask is None:
        return {"error": f"unknown slice {slice_name}"}
    sliced = ent[mask]
    total = len(ent)
    slice_n = len(sliced)

    def ratio(frame_all, frame_slice):
        if len(frame_all) == 0 or total == 0 or slice_n == 0:
            return None
        share_all = len(frame_all) / total
        share_slice = len(frame_slice) / slice_n
        if share_all == 0:
            return None
        return share_slice / share_all

    mine = ratio(ent[ent["user"] == user], sliced[sliced["user"] == user])
    peers = []
    for other, group in ent.groupby("user"):
        if other == user or len(group) < 30:
            continue
        value = ratio(group, sliced[sliced["user"] == other])
        if value is not None:
            peers.append(value)
    peers.sort()
    median = peers[len(peers) // 2] if peers else None
    return {
        "user": user, "slice": slice_name,
        "concentration": None if mine is None else f"{mine:.2f}",
        "peer_median_concentration": None if median is None else f"{median:.2f}",
        "ratio_to_median": None if not mine or not median else f"{mine / median:.2f}",
        "peers_counted": len(peers),
    }


def linkage_check(ledger, case):
    case_view = ledger.show(case, with_user=True)
    related = ledger.run("related_entries", {}, case)["related"]
    case_amount = sum(float(line["amount"]) for line in case_view["lines"])
    case_accounts = sorted({line["gl_account"] for line in case_view["lines"]})
    comparisons = []
    for other in related:
        other_amount = sum(float(line["amount"]) for line in other["lines"])
        other_accounts = sorted({line["gl_account"] for line in other["lines"]})
        comparisons.append({
            "entry_id": other["entry_id"],
            "amount_gap": f"{abs(case_amount - other_amount):.2f}",
            "shared_accounts": sorted(set(case_accounts) & set(other_accounts)),
            "document_date": other["document_date"],
            "case_document_date": case_view["document_date"],
        })
    return {"case_entry_id": case, "related_count": len(comparisons), "comparisons": comparisons}


def account_rarity(ledger, case, gl_account):
    hist, _ = _as_of(ledger, case)
    counts = hist.groupby("gl_account").size().sort_values(ascending=False)
    if gl_account not in counts.index:
        return {"gl_account": gl_account, "lines": 0, "rank": None, "accounts": int(len(counts))}
    rank = int(counts.index.get_loc(gl_account)) + 1
    return {"gl_account": gl_account, "lines": int(counts[gl_account]), "rank": rank, "accounts": int(len(counts))}


def call(ledger, name, args, case):
    if name == "peer_rate":
        return peer_rate(ledger, case, args["user"])
    if name == "conditional_share":
        return conditional_share(ledger, case, args["user"], args["slice"])
    if name == "linkage_check":
        return linkage_check(ledger, case)
    if name == "account_rarity":
        return account_rarity(ledger, case, args["gl_account"])
    return None

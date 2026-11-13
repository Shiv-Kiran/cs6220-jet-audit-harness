"""Can a supervised model learn anything that transfers to an unseen user? Leave-one-user-out GBM diagnostic.

Same entry features as analysis/ml_ceiling.py. Identity is replaced by the user's own rates: the lowest share the
user has on any of the entry's accounts, and the user's weekend / off-hours / long-delay / entry-count profile.
Train on ledger A candidates of the other users, test on ledger B candidates of the held-out user (all of them,
so AP is at natural prevalence). "with identity" keeps ml_ceiling's user one-hots (all zero for the unseen user).
  python3.9 analysis/louo_gbm.py
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

import ml_ceiling as mc  # noqa: E402  (runs its own A->B report on import)


def relative(ledger):
    X, _, L = mc.features(ledger)
    lines = pd.read_parquet(mc.DATA / "runtime" / ledger / "ledger.parquet")
    users = lines.groupby("entry_id")["user"].first()
    ua = lines.groupby(["user", "gl_account"]).size()
    acc = lines.groupby("gl_account").size()
    share = ua / acc.reindex(ua.index.get_level_values(1)).to_numpy()
    lines["share"] = share.reindex(pd.MultiIndex.from_frame(lines[["user", "gl_account"]])).to_numpy()
    X["min_user_account_share"] = lines.groupby("entry_id")["share"].min().reindex(X.index)
    e = lines.groupby("entry_id").agg(user=("user", "first"), entered=("entered_date", "first"), doc=("document_date", "first"))
    e["weekend"] = e["entered"].dt.weekday >= 5
    e["offhours"] = ~e["entered"].dt.hour.between(8, 17)
    e["longdelay"] = (e["entered"] - pd.to_datetime(e["doc"])).dt.days > 29
    prof = e.groupby("user").agg(u_weekend=("weekend", "mean"), u_offhours=("offhours", "mean"),
                                 u_longdelay=("longdelay", "mean"), u_entries=("weekend", "size"))
    for c in prof.columns:
        X[c] = prof[c].reindex(users.reindex(X.index)).to_numpy()
    return X, L, users.reindex(X.index)


Xa, La, Ua = relative("A")
Xb, Lb, Ub = relative("B")
ident = [c for c in Xa.columns if c.startswith("user_") and c[5:] in ("Alice", "Bob", "Charlie", "David", "Fred", "Max")]
print("\nleave-one-user-out (train A other users -> test B held-out user, all its candidates)")
for u in ("Fred", "Max", "David"):
    tr, te = Ua != u, Ub == u
    for name, cols in (("with identity", list(Xa.columns)), ("no identity", [c for c in Xa.columns if c not in ident])):
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0)
        m.fit(Xa.loc[tr, cols], La.label[tr])
        p = m.predict_proba(Xb.loc[te, cols])[:, 1]
        y, mk = Lb.label[te].to_numpy(), Lb.marking[te].to_numpy()
        per = {f"M{k}": round(float((p[(y == 1) & (mk == k)] >= 0.5).mean()), 2) for k in sorted(set(mk[y == 1]))}
        print(f"  {u:5s} {name:13s} n={te.sum():5d} anomalies={y.sum():3d} prevalence={y.mean():.3f}  "
              f"ROC={roc_auc_score(y, p):.3f}  AP={average_precision_score(y, p):.3f}  recall@0.5 by marking {per}")

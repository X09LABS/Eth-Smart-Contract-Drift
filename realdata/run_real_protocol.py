"""Chronological evaluation (V-3 Algorithm 1) on real, timestamped X-SPIDE contracts.

Inputs
  --features  CSV with columns: address, target, and feature columns (X-SPIDE layout:
              23 account features followed by 76 opcode COUNT columns, as in
              DS_deployed_bytecode.csv). Opcode counts are converted to the weighted
              frequencies of V-3 Eq. (1).
  --times     CSV with columns: address, creation_time (ISO timestamp or unix seconds),
              e.g. the output of fetch_creation_times.sql or fetch_creation_times_etherscan.py.
Options
  --period    Q (quarters, default) or 2Q, M, ... (pandas period alias).
  --delay     label delay d in periods (default 1; run 0, 1, 2 for the sensitivity analysis).
  --init      number of initial training periods (default 3).
  --opcode-only  use only the 76 opcode features. Recommended as the primary analysis:
              X-SPIDE account features were computed over each contract's whole history,
              which a deployed detector could not have seen (look-ahead leakage).
  --boot      bootstrap resamples for confidence intervals (default 1000).
Outputs (in --out): per_period.csv, summary.csv, shap_rankings.csv
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)

N_ACCT = 23


def load(features, times, period, opcode_only):
    ds = pd.read_csv(features)
    ds["address"] = ds["address"].str.lower()
    feat_cols = [c for c in ds.columns if c not in ("address", "target")]
    acct, ops = feat_cols[:N_ACCT], feat_cols[N_ACCT:]
    cnt = ds[ops].astype(float)
    W = 100 * cnt.div(cnt.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    X = W if opcode_only else pd.concat([ds[acct].astype(float), W], axis=1)
    tm = pd.read_csv(times)
    tm["address"] = tm["address"].str.lower()
    col = "creation_time" if "creation_time" in tm else "timestamp"
    t = tm[col]
    t = pd.to_datetime(t, unit="s", utc=True) if pd.api.types.is_numeric_dtype(t) else pd.to_datetime(t, utc=True)
    tm = tm.assign(t=t)[["address", "t"]].dropna().drop_duplicates("address")
    df = X.assign(address=ds["address"], target=ds["target"].astype(int)).merge(tm, on="address", how="inner")
    df["period"] = df["t"].dt.tz_localize(None).dt.to_period(period)
    periods = sorted(df["period"].unique())
    df["pidx"] = df["period"].map({p: i for i, p in enumerate(periods)})
    print(f"{len(df)} of {len(ds)} contracts have a creation time; {len(periods)} periods "
          f"from {periods[0]} to {periods[-1]}")
    return df, [c for c in X.columns], periods


def train(X, y, w=None, seed=0):
    n = len(y)
    cw = np.where(y == 1, n / (2 * max(y.sum(), 1)), n / (2 * max(n - y.sum(), 1)))
    sw = cw if w is None else cw * w
    m = HistGradientBoostingClassifier(max_iter=40, learning_rate=0.2, max_leaf_nodes=15, max_bins=32,
                                       l2_regularization=1.0, early_stopping=False, random_state=seed)
    return m.fit(X, y, sample_weight=sw)


def f1_threshold(y, p):
    if y.sum() == 0:
        return 0.5
    pr, rc, th = precision_recall_curve(y, p)
    f = 2 * pr * rc / np.clip(pr + rc, 1e-12, None)
    return float(th[np.nanargmax(f[:-1])])


def run(df, cols, delay, init, W=3, h=2.0, tau=0.10, seed=0):
    X, y, P = df[cols].values, df["target"].values, df["pidx"].values
    T = P.max() + 1
    init_mask = P < init
    base = train(X[init_mask], y[init_mask], seed=seed)
    pols = ["static", "static_recalibrated", "cumulative", "window", "recency", "triggered", "triggered_recency"]
    state = {k: dict(model=base, thr=0.5, refits=0) for k in pols}

    def ref_recall(m, mask):
        """Reference recall for Eq. (15), estimated out-of-fold (5-fold, stratified) on the
        training data, so that it is not inflated by contracts the model has already seen."""
        from sklearn.model_selection import StratifiedKFold
        idx = np.where(mask)[0]
        yy = y[idx]
        oof = np.zeros(len(idx))
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        for a, b in skf.split(idx, yy):
            oof[b] = train(X[idx[a]], yy[a], seed=seed).predict_proba(X[idx[b]])[:, 1]
        return recall_score(yy, (oof >= 0.5).astype(int), zero_division=0)

    for k in ("triggered", "triggered_recency"):
        state[k]["ref"] = ref_recall(base, init_mask)
    rows = []
    for t in range(init, T):
        lab = P <= t - delay                      # Eq. (3)
        win = (P <= t - delay) & (P >= t - delay - W + 1)
        last = P == t - delay
        if lab.sum() and y[lab].sum():
            state["cumulative"].update(model=train(X[lab], y[lab], seed=seed)); state["cumulative"]["refits"] += 1
            if y[win].sum():
                state["window"].update(model=train(X[win], y[win], seed=seed)); state["window"]["refits"] += 1
            wts = 2.0 ** (-(t - delay - P[lab]) / h)       # Eq. (14)
            state["recency"].update(model=train(X[lab], y[lab], wts, seed=seed)); state["recency"]["refits"] += 1
            if last.sum() and y[last].sum():
                pl = state["static_recalibrated"]["model"].predict_proba(X[last])[:, 1]
                state["static_recalibrated"]["thr"] = f1_threshold(y[last], pl)
                for k, mask_fn in (("triggered", lambda: win), ("triggered_recency", lambda: lab)):
                    m = state[k]["model"]
                    r_last = recall_score(y[last], (m.predict_proba(X[last])[:, 1] >= 0.5).astype(int), zero_division=0)
                    if state[k]["ref"] - r_last > tau:              # Eq. (15)
                        msk = mask_fn()
                        w_ = 2.0 ** (-(t - delay - P[msk]) / h) if k == "triggered_recency" else None
                        state[k]["model"] = train(X[msk], y[msk], w_, seed=seed)
                        state[k]["ref"] = ref_recall(state[k]["model"], msk)
                        state[k]["refits"] += 1
        te = P == t
        if te.sum() == 0:
            continue
        for k in pols:
            p = state[k]["model"].predict_proba(X[te])[:, 1]
            yh = (p >= state[k]["thr"]).astype(int)
            yt = y[te]
            rows.append(dict(period_index=t, policy=k, n=int(te.sum()), n_scam=int(yt.sum()),
                             recall=recall_score(yt, yh, zero_division=np.nan) if yt.sum() else np.nan,
                             precision=precision_score(yt, yh, zero_division=0),
                             f1=f1_score(yt, yh, zero_division=0),
                             roc_auc=roc_auc_score(yt, p) if 0 < yt.sum() < len(yt) else np.nan,
                             pr_auc=average_precision_score(yt, p) if yt.sum() else np.nan,
                             refits_so_far=state[k]["refits"]))
    return pd.DataFrame(rows), state


def bootstrap_mean_recall(per, B=1000, seed=0):
    """Resample test periods with replacement (period-level bootstrap) for each policy."""
    rng = np.random.default_rng(seed)
    out = {}
    piv = per.pivot(index="period_index", columns="policy", values="recall").dropna()
    for k in piv.columns:
        v = piv[k].values
        bs = [rng.choice(v, len(v)).mean() for _ in range(B)]
        out[k] = (v.mean(), *np.percentile(bs, [2.5, 97.5]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--times", required=True)
    ap.add_argument("--out", default="real_protocol_out")
    ap.add_argument("--period", default="Q")
    ap.add_argument("--delay", type=int, default=1)
    ap.add_argument("--init", type=int, default=3)
    ap.add_argument("--opcode-only", action="store_true")
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df, cols, periods = load(a.features, a.times, a.period, a.opcode_only)
    print(df.groupby("period")["target"].agg(["size", "sum"]).to_string())
    per, state = run(df, cols, a.delay, a.init)
    per["period"] = per["period_index"].map(dict(enumerate(map(str, periods))))
    per.to_csv(os.path.join(a.out, "per_period.csv"), index=False)
    ci = bootstrap_mean_recall(per, a.boot)
    summ = per.groupby("policy")[["recall", "precision", "f1", "roc_auc", "pr_auc"]].mean()
    summ["recall_ci_lo"] = [ci.get(k, (np.nan,) * 3)[1] for k in summ.index]
    summ["recall_ci_hi"] = [ci.get(k, (np.nan,) * 3)[2] for k in summ.index]
    summ["refits"] = [state[k]["refits"] for k in summ.index]
    summ["gain_vs_static"] = summ["recall"] - summ.loc["static", "recall"]
    summ["gain_per_refit"] = summ["gain_vs_static"] / summ["refits"].replace(0, np.nan)
    summ.round(4).to_csv(os.path.join(a.out, "summary.csv"))
    print(summ.round(3).to_string())


if __name__ == "__main__":
    main()

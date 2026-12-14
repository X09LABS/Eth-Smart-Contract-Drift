"""Chronological simulation (Algorithm 1) on the semi-synthetic generator.

For each scenario and seed:
  * generate 12 quarters from the real X-SPIDE contracts (src/generator.py);
  * train the initial detector on quarters 1-3, score quarters 4-12;
  * labels of quarter s become available at quarter s + DELAY (Eq. 3);
  * seven maintenance policies:
      static               never retrains (Eq. 11)
      static_recalibrated  never retrains; threshold re-tuned each quarter to the F1-optimal
                           value on the most recent labelled quarter
      cumulative           retrains every quarter on all labelled data (Eq. 12)
      window               retrains every quarter on the last W labelled quarters (Eq. 13)
      recency              retrains every quarter on all labelled data, weights 2^(-(t-d-s)/h) (Eq. 14)
      triggered            retrains on the window when recall on the latest labelled quarter
                           falls more than TAU below its reference (Eq. 15)
      triggered_recency    same trigger, retrains on recency-weighted history
    Trigger reference recall is estimated out-of-fold (5-fold) on the model's training data.
  * explanation drift: mean |SHAP| of the initial model and of the cumulative model at the
    last quarter; KS statistic of scam contracts, quarters 1-3 vs each test quarter.

Outputs (results/simulation/):
  per_quarter.csv   one row per scenario x seed x policy x quarter
  refits.csv        number of retraining events per scenario x seed x policy
  shap_ranks.csv    mean |SHAP| per feature: initial model and final cumulative model
  ks_scams.csv      KS of scam contracts vs quarters 1-3, per feature x quarter

Usage:  python simulation.py --seeds 10 --jobs 2
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import generator as G  # noqa: E402

DELAY, INIT, W, H, TAU, THETA = 1, 3, 3, 2.0, 0.10, 0.5
POLICIES = ["static", "static_recalibrated", "cumulative", "window", "recency",
            "triggered", "triggered_recency"]


def train(X, y, w=None, seed=0):
    n = len(y)
    cw = np.where(y == 1, n / (2 * y.sum()), n / (2 * (n - y.sum())))
    m = HistGradientBoostingClassifier(max_iter=40, learning_rate=0.2, max_leaf_nodes=15,
                                       max_bins=32, l2_regularization=1.0,
                                       early_stopping=False, random_state=seed)
    return m.fit(X, y, sample_weight=cw if w is None else cw * w)


def oof_recall(X, y, w=None, seed=0):
    p = np.zeros(len(y))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        p[b] = train(X[a], y[a], None if w is None else w[a], seed).predict_proba(X[b])[:, 1]
    return recall_score(y, (p >= THETA).astype(int))


def f1_threshold(y, p):
    pr, rc, th = precision_recall_curve(y, p)
    f = 2 * pr * rc / np.clip(pr + rc, 1e-12, None)
    return float(th[np.nanargmax(f[:-1])])


def mean_abs_shap(model, X, rng, n=800):
    import shap
    idx = rng.choice(len(X), min(n, len(X)), replace=False)
    sv = shap.TreeExplainer(model).shap_values(X[idx])
    sv = sv[1] if isinstance(sv, list) else sv
    return np.abs(sv).mean(0)


def run_one(X0, y0, axis, scenario, seed, names):
    X, y, q, _ = G.generate(X0, y0, scenario, seed, axis=axis)
    rng = np.random.default_rng(1000 + seed)
    init = q <= INIT
    base = train(X[init], y[init], seed=seed)
    st = {k: dict(model=base, thr=THETA, refits=0) for k in POLICIES}
    ref0 = oof_recall(X[init], y[init], seed=seed)
    for k in ("triggered", "triggered_recency"):
        st[k]["ref"] = ref0
    rows = []
    for t in range(INIT + 1, G.Q + 1):
        lab = q <= t - DELAY
        win = lab & (q >= t - DELAY - W + 1)
        last = q == t - DELAY
        wts = 2.0 ** (-(t - DELAY - q[lab]) / H)
        st["cumulative"].update(model=train(X[lab], y[lab], seed=seed)); st["cumulative"]["refits"] += 1
        st["window"].update(model=train(X[win], y[win], seed=seed)); st["window"]["refits"] += 1
        st["recency"].update(model=train(X[lab], y[lab], wts, seed=seed)); st["recency"]["refits"] += 1
        st["static_recalibrated"]["thr"] = f1_threshold(y[last], base.predict_proba(X[last])[:, 1])
        for k, use_recency in (("triggered", False), ("triggered_recency", True)):
            m = st[k]["model"]
            r_last = recall_score(y[last], (m.predict_proba(X[last])[:, 1] >= THETA).astype(int))
            if st[k]["ref"] - r_last > TAU:
                if use_recency:
                    st[k]["model"] = train(X[lab], y[lab], wts, seed=seed)
                    st[k]["ref"] = oof_recall(X[lab], y[lab], wts, seed=seed)
                else:
                    st[k]["model"] = train(X[win], y[win], seed=seed)
                    st[k]["ref"] = oof_recall(X[win], y[win], seed=seed)
                st[k]["refits"] += 1
        te = q == t
        for k in POLICIES:
            p = st[k]["model"].predict_proba(X[te])[:, 1]
            yh = (p >= st[k]["thr"]).astype(int)
            rows.append(dict(scenario=scenario, seed=seed, policy=k, quarter=t,
                             recall=recall_score(y[te], yh), precision=precision_score(y[te], yh, zero_division=0),
                             f1=f1_score(y[te], yh, zero_division=0), roc_auc=roc_auc_score(y[te], p),
                             pr_auc=average_precision_score(y[te], p), threshold=st[k]["thr"]))
    refits = [dict(scenario=scenario, seed=seed, policy=k, refits=st[k]["refits"]) for k in POLICIES]
    s_init = mean_abs_shap(base, X[init], rng)
    s_final = mean_abs_shap(st["cumulative"]["model"], X[q <= G.Q - DELAY], rng)
    shap_rows = [dict(scenario=scenario, seed=seed, feature=f, shap_initial=a, shap_final_cumulative=b)
                 for f, a, b in zip(names, s_init, s_final)]
    sc0 = X[(y == 1) & init]
    ks_rows = []
    for t in range(INIT + 1, G.Q + 1):
        sct = X[(y == 1) & (q == t)]
        for j, f in enumerate(names):
            ks_rows.append(dict(scenario=scenario, seed=seed, quarter=t, feature=f,
                                ks=stats.ks_2samp(sc0[:, j], sct[:, j]).statistic))
    return rows, refits, shap_rows, ks_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(os.path.dirname(__file__), "..", "data", "raw", "xspide",
                                                   "DS_deployed_bytecode.csv"))
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "results", "simulation"))
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--scenarios", default=",".join(G.SCENARIOS))
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    X0, y0, acct, ops, _ = G.load_real(a.data)
    names = acct + ops
    axis = G.scam_axis(X0, y0)
    tasks = [(sc, s) for sc in a.scenarios.split(",") for s in range(a.seeds)]
    t0 = time.time()
    res = Parallel(n_jobs=a.jobs, verbose=5)(delayed(run_one)(X0, y0, axis, sc, s, names) for sc, s in tasks)
    for i, name in enumerate(["per_quarter", "refits", "shap_ranks", "ks_scams"]):
        pd.DataFrame([r for out in res for r in out[i]]).to_csv(os.path.join(a.out, f"{name}.csv"), index=False)
    print(f"done: {len(tasks)} runs in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

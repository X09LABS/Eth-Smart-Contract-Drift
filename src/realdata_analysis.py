"""Real-data analyses on the released X-SPIDE contracts (no timestamps needed).

Contracts are ordered by the compiler metadata at the end of their deployed bytecode
(Solidity changelog: solc 0.4.7, 15 Dec 2016, added a Swarm metadata hash; solc 0.5.9,
28 May 2019, added the compiler version):
  E1  no metadata hash        (compilers before 0.4.7, or other languages)
  E2  hash, no version tag    (solc 0.4.7-0.5.8, deployed on/after 15 Dec 2016)
  E3  version tag present     (solc >= 0.5.9, deployed on/after 28 May 2019)

Analyses (all with the detector of src/simulation.py):
  A. v3_generator_fidelity.csv  real scam/benign ratios for the four opcodes the V-3 generator
                                 multiplied, plus sparsity statistics (why the generator was rebuilt)
  B. era_counts.csv             contracts and scams per era; chi-square, Cramer's V
  C. era_forward.csv            random 70/30 split vs forward era splits vs random counterparts of
                                 equal size and class counts; all 99 features and opcode-only
  D. era_recalibration.csv      after E1->E2: static, recalibrated threshold, cumulative retraining,
                                 retraining on new labels only; 10 splits; Wilcoxon summaries in
                                 era_recalibration_tests.csv
  E. era_explanations.csv       Shapley ranking agreement (E1 model vs E2 model) and its null
                                 distribution from random splits; Spearman of E1 importance with
                                 the EXCESS KS shift of scams (era shift minus random-split shift)
Usage: python realdata_analysis.py
"""
import os
import sys

import numpy as np
import pandas as pd
import zipfile
import io
from scipy import stats
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import generator as G  # noqa: E402
from simulation import train, f1_threshold  # noqa: E402

ROOT = os.path.join(HERE, "..")
OUT = os.path.join(ROOT, "results", "realdata")
os.makedirs(OUT, exist_ok=True)
THETA = 0.5


def eras(addresses, zip_path):
    with zipfile.ZipFile(zip_path) as z:
        bc = pd.read_csv(io.BytesIO(z.read(z.namelist()[0])))
    m = dict(zip(bc.address.str.lower(), bc.depl_bytecode.str.lower()))
    out = []
    for a in addresses:
        h = m.get(a, "")
        if "64736f6c6343" in h:                                   # 'solc' version tag
            out.append("E3")
        elif "65627a7a7230" in h or "65627a7a7231" in h or "6970667358" in h:   # bzzr0/bzzr1/ipfs
            out.append("E2")
        else:
            out.append("E1")
    return np.array(out)


def scores(yt, p, thr=THETA):
    yh = (p >= thr).astype(int)
    return dict(recall=recall_score(yt, yh), precision=precision_score(yt, yh, zero_division=0),
                f1=f1_score(yt, yh, zero_division=0), roc_auc=roc_auc_score(yt, p),
                pr_auc=average_precision_score(yt, p), n=len(yt), n_scam=int(yt.sum()))


def boot_ci(yt, p, fn, B=2000, seed=1):
    rng = np.random.default_rng(seed)
    i1, i0 = np.where(yt == 1)[0], np.where(yt == 0)[0]
    v = [fn(yt[idx], p[idx]) for idx in
         (np.r_[rng.choice(i1, len(i1)), rng.choice(i0, len(i0))] for _ in range(B))]
    return np.percentile(v, [2.5, 97.5])


def rank_biserial(d):
    d = np.asarray(d); d = d[d != 0]
    r = stats.rankdata(np.abs(d))
    return (r[d > 0].sum() - r[d < 0].sum()) / r.sum() if len(d) else 0.0


def mean_abs_shap(model, X, rng, n=2000):
    import shap
    idx = rng.choice(len(X), min(n, len(X)), replace=False)
    sv = shap.TreeExplainer(model).shap_values(X[idx])
    sv = sv[1] if isinstance(sv, list) else sv
    return np.abs(sv).mean(0)


def main():
    data = os.path.join(ROOT, "data", "raw", "xspide")
    X, y, acct, ops, addr = G.load_real(os.path.join(data, "DS_deployed_bytecode.csv"))
    names = acct + ops
    era = eras(addr, os.path.join(data, "depl_bytecode_list.zip"))
    rec = lambda a, b: recall_score(a, (b >= THETA).astype(int))

    # A. fidelity of the V-3 generator's signature
    W = X[:, G.N_ACCT:]
    rows = []
    for k, mult in {"CALLDATALOAD": 1.8, "SGT": 3.0, "MULMOD": 3.0, "GASLIMIT": 0.5}.items():
        j = ops.index(k); s, b = W[y == 1, j], W[y == 0, j]
        rows.append(dict(opcode=k, v3_generator_multiplier=mult, real_ratio_of_means=s.mean() / b.mean(),
                         pct_scams_with_opcode=100 * (s > 0).mean(), pct_benign_with_opcode=100 * (b > 0).mean(),
                         ks_scam_vs_benign=stats.ks_2samp(s, b).statistic))
    fid = pd.DataFrame(rows)
    fid.attrs = {}
    fid.to_csv(os.path.join(OUT, "v3_generator_fidelity.csv"), index=False)
    with open(os.path.join(OUT, "sparsity.txt"), "w") as f:
        f.write(f"share of opcode values exactly zero: {100 * (W == 0).mean():.1f}%\n"
                f"opcodes absent from >50% of contracts: {int(((W == 0).mean(0) > 0.5).sum())} of 76\n")

    # B. eras
    ct = pd.crosstab(era, y)
    chi = stats.chi2_contingency(ct)
    ec = pd.DataFrame({"era": ct.index, "contracts": ct.sum(1).values, "scams": ct[1].values,
                       "scam_share": (ct[1] / ct.sum(1)).values})
    ec.to_csv(os.path.join(OUT, "era_counts.csv"), index=False)
    score = pd.Series(era).map(ct[1] / ct.sum(1)).values
    with open(os.path.join(OUT, "era_counts.txt"), "w") as f:
        f.write(f"chi2={chi.statistic:.1f} dof={chi.dof} p={chi.pvalue:.3g} "
                f"cramers_V={np.sqrt(chi.statistic / (len(y) * (min(ct.shape) - 1))):.3f} "
                f"AUC_of_era_alone={roc_auc_score(y, score):.3f}\n")

    # C. snapshot vs forward vs counterpart
    rows = []
    for fs, cols in {"all99": slice(None), "opcode76": slice(G.N_ACCT, None)}.items():
        Xf = X[:, cols]
        for s in range(10):
            tr, te = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=s)
            p = train(Xf[tr], y[tr], seed=s).predict_proba(Xf[te])[:, 1]
            rows.append(dict(features=fs, design="random 70/30", seed=s, **scores(y[te], p)))
        for name, trE, teE in [("E1->E2", ["E1"], ["E2"]), ("E1+E2->E3", ["E1", "E2"], ["E3"])]:
            trm, tem = np.isin(era, trE), np.isin(era, teE)
            p = train(Xf[trm], y[trm], seed=0).predict_proba(Xf[tem])[:, 1]
            lo, hi = boot_ci(y[tem], p, rec); alo, ahi = boot_ci(y[tem], p, roc_auc_score)
            rows.append(dict(features=fs, design="forward " + name, seed=0, recall_lo=lo, recall_hi=hi,
                             auc_lo=alo, auc_hi=ahi, **scores(y[tem], p)))
            pool = np.where(trm | tem)[0]; n1 = int(y[trm].sum()); n0 = int(trm.sum()) - n1
            for s in range(10):
                rng = np.random.default_rng(100 + s)
                tr = np.r_[rng.choice(pool[y[pool] == 1], n1, replace=False),
                           rng.choice(pool[y[pool] == 0], n0, replace=False)]
                te = np.setdiff1d(pool, tr)
                p = train(Xf[tr], y[tr], seed=s).predict_proba(Xf[te])[:, 1]
                rows.append(dict(features=fs, design="counterpart " + name, seed=s, **scores(y[te], p)))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "era_forward.csv"), index=False)

    # D. recalibration vs retraining after E1 -> E2
    rows, tests = [], []
    for fs, cols in {"all99": slice(None), "opcode76": slice(G.N_ACCT, None)}.items():
        Xf = X[:, cols]; e1 = np.where(era == "E1")[0]; e2 = np.where(era == "E2")[0]
        base = train(Xf[e1], y[e1], seed=0)
        for s in range(10):
            cal, ev = train_test_split(e2, test_size=0.8, stratify=y[e2], random_state=s)
            pe = base.predict_proba(Xf[ev])[:, 1]
            thr = f1_threshold(y[cal], base.predict_proba(Xf[cal])[:, 1])
            res = {"static": (pe, THETA), "static_recalibrated": (pe, thr),
                   "cumulative": (train(Xf[np.r_[e1, cal]], y[np.r_[e1, cal]], seed=s).predict_proba(Xf[ev])[:, 1], THETA),
                   "new_labels_only": (train(Xf[cal], y[cal], seed=s).predict_proba(Xf[ev])[:, 1], THETA)}
            for k, (p, t) in res.items():
                rows.append(dict(features=fs, policy=k, seed=s, threshold=t, **scores(y[ev], p, t)))
    R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, "era_recalibration.csv"), index=False)
    for fs in R.features.unique():
        S = R[R.features == fs]
        for a, b in [("static_recalibrated", "static"), ("cumulative", "static_recalibrated"),
                     ("new_labels_only", "cumulative")]:
            for met in ("recall", "precision", "f1"):
                P = S.pivot(index="seed", columns="policy", values=met); d = P[a] - P[b]
                ci = stats.t.interval(0.95, len(d) - 1, loc=d.mean(), scale=stats.sem(d))
                tests.append(dict(features=fs, compare=f"{a} - {b}", metric=met, mean_diff=d.mean(),
                                  ci_lo=ci[0], ci_hi=ci[1], p=stats.wilcoxon(P[a], P[b]).pvalue,
                                  r_rb=rank_biserial(d)))
    pd.DataFrame(tests).to_csv(os.path.join(OUT, "era_recalibration_tests.csv"), index=False)

    # E. explanation drift with random-split baselines
    rng = np.random.default_rng(7)
    e1, e2 = era == "E1", era == "E2"
    s1 = mean_abs_shap(train(X[e1], y[e1], seed=0), X[e1], rng)
    s2 = mean_abs_shap(train(X[e2], y[e2], seed=0), X[e2], rng)
    tau_era = stats.kendalltau(s1, s2).statistic
    pool = np.where(e1 | e2)[0]
    taus_null, ks_null = [], []
    sc_pool = pool[y[pool] == 1]
    n1s = int((e1 & (y == 1)).sum())
    for r in range(20):
        rr = np.random.default_rng(200 + r)
        a = rr.choice(pool, e1.sum(), replace=False); b = np.setdiff1d(pool, a)
        sa = mean_abs_shap(train(X[a], y[a], seed=r), X[a], rr)
        sb = mean_abs_shap(train(X[b], y[b], seed=r), X[b], rr)
        taus_null.append(stats.kendalltau(sa, sb).statistic)
        sa_ = rr.choice(sc_pool, n1s, replace=False); sb_ = np.setdiff1d(sc_pool, sa_)
        ks_null.append([stats.ks_2samp(X[sa_, j], X[sb_, j]).statistic for j in range(X.shape[1])])
    ks_era = np.array([stats.ks_2samp(X[e1 & (y == 1), j], X[e2 & (y == 1), j]).statistic for j in range(X.shape[1])])
    excess = ks_era - np.mean(ks_null, 0)
    top = np.argsort(-s1)[:10]; rest = np.setdiff1d(np.arange(len(s1)), top)
    sp_raw = stats.spearmanr(s1, ks_era); sp_ex = stats.spearmanr(s1, excess)
    summary = dict(kendall_tau_E1_vs_E2=tau_era, kendall_tau_null_mean=np.mean(taus_null),
                   kendall_tau_null_min=np.min(taus_null), kendall_tau_null_max=np.max(taus_null),
                   top10_overlap=len(set(np.argsort(-s1)[:10]) & set(np.argsort(-s2)[:10])),
                   spearman_importance_vs_raw_ks=sp_raw.statistic, p_raw=sp_raw.pvalue,
                   spearman_importance_vs_excess_ks=sp_ex.statistic, p_excess=sp_ex.pvalue,
                   median_excess_ks_top10=np.median(excess[top]), median_excess_ks_rest=np.median(excess[rest]))
    pd.DataFrame([summary]).to_csv(os.path.join(OUT, "era_explanations.csv"), index=False)
    pd.DataFrame({"feature": names, "shap_E1": s1, "shap_E2": s2, "ks_scams_E1_vs_E2": ks_era,
                  "ks_null_mean": np.mean(ks_null, 0), "excess_ks": excess}).to_csv(
        os.path.join(OUT, "era_explanations_features.csv"), index=False)
    print("done; outputs in", os.path.abspath(OUT))


if __name__ == "__main__":
    main()

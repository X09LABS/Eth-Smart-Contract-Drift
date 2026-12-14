"""Tables and statistics from results/simulation/*.csv (written by simulation.py).

Writes to results/simulation/tables/:
  table_recall.csv        mean recall over test quarters, mean and SD across seeds (paper Table 4)
  table_gains.csv         gain over static, refits, gain per refit, Wilcoxon vs static with Holm
                          correction and matched-pairs rank-biserial r (paper Table 5)
  table_friedman.csv      Friedman test across retraining policies per scenario, Kendall's W
  table_pairwise.csv      Holm-corrected Wilcoxon tests for every pair of retraining policies
  table_secondary.csv     precision, F1, ROC AUC, PR AUC per scenario x policy
  table_rho.csv           relative recall loss of the static model vs the stationary control
  table_ks.csv            KS of scam contracts vs quarters 1-3 for the 8 features ranked highest
                          by the initial model's mean |SHAP| (paper Table 6)
  table_explanations.csv  per scenario: Kendall tau between initial and final SHAP rankings,
                          Spearman between initial SHAP importance and KS at quarter 12
"""
import itertools
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "results", "simulation")
OUT = os.path.join(D, "tables")
os.makedirs(OUT, exist_ok=True)
pq = pd.read_csv(os.path.join(D, "per_quarter.csv"))
rf = pd.read_csv(os.path.join(D, "refits.csv"))
sh = pd.read_csv(os.path.join(D, "shap_ranks.csv"))
ks = pd.read_csv(os.path.join(D, "ks_scams.csv"))
RETRAIN = ["static_recalibrated", "cumulative", "window", "recency", "triggered", "triggered_recency"]
ORDER = ["static"] + RETRAIN
SCEN = ["stationary", "gradual", "abrupt", "combined"]


def holm(p):
    p = np.asarray(p, float); m = len(p); o = np.argsort(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def rank_biserial(d):
    d = np.asarray(d); d = d[d != 0]
    if len(d) == 0:
        return 0.0
    r = stats.rankdata(np.abs(d))
    return (r[d > 0].sum() - r[d < 0].sum()) / r.sum()


seedmean = pq.groupby(["scenario", "seed", "policy"])[["recall", "precision", "f1", "roc_auc", "pr_auc"]].mean().reset_index()

# Table: recall
t = seedmean.groupby(["scenario", "policy"]).recall.agg(["mean", "std"]).reset_index()
t["cell"] = t["mean"].map("{:.3f}".format) + " ± " + t["std"].map("{:.3f}".format)
t.pivot(index="scenario", columns="policy", values="cell").reindex(index=SCEN, columns=ORDER).to_csv(os.path.join(OUT, "table_recall.csv"))

# Table: secondary measures
seedmean.groupby(["scenario", "policy"])[["precision", "f1", "roc_auc", "pr_auc"]].mean().round(3) \
    .reindex(pd.MultiIndex.from_product([SCEN, ORDER])).to_csv(os.path.join(OUT, "table_secondary.csv"))

# Table: gains vs static
R = seedmean.pivot_table(index=["scenario", "seed"], columns="policy", values="recall")
N = rf.groupby(["scenario", "policy"]).refits.mean()
rows = []
for sc in SCEN:
    Rs = R.loc[sc]
    for p in RETRAIN:
        d = Rs[p] - Rs["static"]
        pv = stats.wilcoxon(Rs[p], Rs["static"]).pvalue if np.any(d != 0) else 1.0
        n = N.loc[(sc, p)]
        rows.append(dict(scenario=sc, policy=p, gain=d.mean(), gain_sd=d.std(), refits=n,
                         gain_per_refit=d.mean() / n if n > 0 else np.nan, p_raw=pv, r_rb=rank_biserial(d)))
g = pd.DataFrame(rows)
g["p_holm"] = np.concatenate([holm(g.loc[g.scenario == sc, "p_raw"]) for sc in SCEN])
g.round(4).to_csv(os.path.join(OUT, "table_gains.csv"), index=False)

# Friedman + pairwise among retraining policies
fr, pw = [], []
for sc in SCEN:
    Rs = R.loc[sc][RETRAIN]
    s = stats.friedmanchisquare(*[Rs[c] for c in RETRAIN])
    n, k = Rs.shape
    fr.append(dict(scenario=sc, chi2=s.statistic, p=s.pvalue, kendalls_W=s.statistic / (n * (k - 1))))
    pairs = list(itertools.combinations(RETRAIN, 2)); ps, rr, md = [], [], []
    for a, b in pairs:
        d = Rs[a] - Rs[b]
        ps.append(stats.wilcoxon(Rs[a], Rs[b]).pvalue if np.any(d != 0) else 1.0)
        rr.append(rank_biserial(d)); md.append(d.mean())
    for (a, b), p, r, m in zip(pairs, holm(ps), rr, md):
        pw.append(dict(scenario=sc, policy_a=a, policy_b=b, mean_diff=m, r_rb=r, p_holm=p))
pd.DataFrame(fr).round(5).to_csv(os.path.join(OUT, "table_friedman.csv"), index=False)
pd.DataFrame(pw).round(4).to_csv(os.path.join(OUT, "table_pairwise.csv"), index=False)

# rho: relative loss of static vs stationary control
stat = R.loc["stationary"]["static"].mean()
pd.DataFrame([dict(scenario=sc, static_recall=R.loc[sc]["static"].mean(),
                   rho=1 - R.loc[sc]["static"].mean() / stat) for sc in SCEN]).round(4) \
    .to_csv(os.path.join(OUT, "table_rho.csv"), index=False)

# Explanation drift
shm = sh.groupby(["scenario", "feature"])[["shap_initial", "shap_final_cumulative"]].mean().reset_index()
ksm = ks.groupby(["scenario", "feature", "quarter"]).ks.mean().reset_index()
krows, erows = [], []
for sc in SCEN:
    s = shm[shm.scenario == sc].set_index("feature")
    top = s.shap_initial.sort_values(ascending=False).index[:8]
    k = ksm[ksm.scenario == sc].pivot(index="feature", columns="quarter", values="ks")
    for f in top:
        krows.append(dict(scenario=sc, feature=f, shap_rank=int(s.shap_initial.rank(ascending=False)[f]),
                          **{f"Q{qq}": round(k.loc[f, qq], 3) for qq in (4, 7, 9, 12)}))
    taus = []
    for seed, grp in sh[sh.scenario == sc].groupby("seed"):
        taus.append(stats.kendalltau(grp.shap_initial, grp.shap_final_cumulative).statistic)
    sp = stats.spearmanr(s.shap_initial, k.loc[s.index, 12])
    erows.append(dict(scenario=sc, kendall_tau_mean=np.mean(taus), kendall_tau_sd=np.std(taus, ddof=1),
                      top10_overlap=len(set(s.shap_initial.nlargest(10).index) & set(s.shap_final_cumulative.nlargest(10).index)),
                      spearman_shap_vs_ks_q12=sp.statistic, spearman_p=sp.pvalue))
pd.DataFrame(krows).to_csv(os.path.join(OUT, "table_ks.csv"), index=False)
pd.DataFrame(erows).round(4).to_csv(os.path.join(OUT, "table_explanations.csv"), index=False)
print("tables written to", OUT)

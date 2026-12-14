"""Figures for the paper, drawn only from files in results/.

  fig_recall.png        mean recall per seed, by policy and scenario (simulation)
  fig_trajectories.png  recall per test quarter, mean and SD over seeds (simulation)
  fig_cost.png          recall gain against retraining events, and gain per event (simulation)
  fig_explanations.png  Shapley-ranking agreement and excess feature shift (simulation and real data)
  fig_realdata.png      random split vs forward compiler-era evaluation (real data)
Usage: python make_figures.py   (writes to paper/figs/)
"""
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SIM, REAL = ROOT / "results" / "simulation", ROOT / "results" / "realdata"
OUT = ROOT / "paper" / "figs"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "xtick.direction": "out", "ytick.direction": "out",
                     "legend.frameon": False, "axes.titlelocation": "left", "savefig.dpi": 400,
                     "savefig.bbox": "tight", "pdf.fonttype": 42, "font.family": "DejaVu Sans"})

POL = ["static", "static_recalibrated", "cumulative", "window", "recency", "triggered", "triggered_recency"]
LAB = {"static": "Static", "static_recalibrated": "Static + recalibration", "cumulative": "Cumulative",
       "window": "Window (3 quarters)", "recency": "Recency-weighted", "triggered": "Triggered (window)",
       "triggered_recency": "Triggered (recency)"}
COL = {"static": "#6B6B6B", "static_recalibrated": "#CC79A7", "cumulative": "#0072B2", "window": "#E69F00",
       "recency": "#009E73", "triggered": "#56B4E9", "triggered_recency": "#8C564B"}
MRK = {"static": "o", "static_recalibrated": "D", "cumulative": "s", "window": "^", "recency": "o",
       "triggered": "v", "triggered_recency": "P"}
SCEN = ["stationary", "gradual", "abrupt", "combined"]
STITLE = {"stationary": "Stationary", "gradual": "Gradual", "abrupt": "Abrupt camouflage", "combined": "Combined"}


def letter(ax, s):
    ax.text(-0.02, 1.06, s, transform=ax.transAxes, fontweight="bold", fontsize=10, ha="right", va="bottom")


def fig_recall():
    pq = pd.read_csv(SIM / "per_quarter.csv")
    sm = pq.groupby(["scenario", "seed", "policy"]).recall.mean().reset_index()
    fig, axs = plt.subplots(1, 4, figsize=(5.4, 2.5), sharey=True, gridspec_kw={"wspace": 0.08})
    ypos = {p: len(POL) - 1 - i for i, p in enumerate(POL)}
    rng = np.random.default_rng(0)
    for ax, sc in zip(axs, SCEN):
        for p in POL:
            v = sm[(sm.scenario == sc) & (sm.policy == p)].recall.values
            ax.scatter(v, ypos[p] + rng.uniform(-0.15, 0.15, len(v)), s=5, color=COL[p], alpha=0.45, lw=0)
            ax.plot([v.mean()] * 2, [ypos[p] - 0.32, ypos[p] + 0.32], color=COL[p], lw=1.8)
        ax.set_title(STITLE[sc].replace(" camouflage", ""))
        ax.set_xlim(0.15, 0.92); ax.set_xticks([0.2, 0.5, 0.8])
        ax.axvline(sm[(sm.scenario == "stationary") & (sm.policy == "static")].recall.mean(),
                   color="#6B6B6B", lw=0.6, ls=":", zorder=0)
    axs[0].set_yticks(list(ypos.values())); axs[0].set_yticklabels([LAB[p] for p in POL])
    for i in range(1, 4):
        axs[i].tick_params(axis="y", length=0)
    fig.supxlabel("Mean recall, test quarters 4–12", fontsize=9, y=-0.04)
    return fig, "fig_recall.png"


def fig_trajectories():
    pq = pd.read_csv(SIM / "per_quarter.csv")
    show = ["static", "static_recalibrated", "window", "recency", "triggered_recency"]
    fig, axs = plt.subplots(2, 2, figsize=(5.4, 3.7), sharex=True, sharey=True,
                            gridspec_kw={"hspace": 0.32, "wspace": 0.08})
    for ax, sc in zip(axs.flat, SCEN):
        for p in show:
            g = pq[(pq.scenario == sc) & (pq.policy == p)].groupby("quarter").recall
            m, s = g.mean(), g.std()
            ax.fill_between(m.index, m - s, m + s, color=COL[p], alpha=0.15, lw=0)
            ax.plot(m.index, m.values, color=COL[p], marker=MRK[p], ms=3, lw=1.2, label=LAB[p])
        if sc in ("abrupt", "combined"):
            ax.axvline(7, color="#6B6B6B", lw=0.6, ls="--")
        ax.set_title(STITLE[sc]); ax.set_ylim(-0.04, 1.05); ax.set_xticks(range(4, 13))
    for ax in axs[1]:
        ax.set_xlabel("Test quarter")
    for ax in axs[:, 0]:
        ax.set_ylabel("Recall")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.13), handlelength=1.6, columnspacing=1.0)
    return fig, "fig_trajectories.png"


def fig_cost():
    g = pd.read_csv(SIM / "tables" / "table_gains.csv")
    g = g[g.scenario != "stationary"]
    shp = {"gradual": "o", "abrupt": "s", "combined": "^"}
    pols = [p for p in POL if p not in ("static", "static_recalibrated")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.4, 2.5), gridspec_kw={"wspace": 0.35, "width_ratios": [1.1, 1]})
    for _, r in g[g.policy.isin(pols)].iterrows():
        a.scatter(r.refits, r.gain, marker=shp[r.scenario], s=28, color=COL[r.policy], edgecolor="white", lw=0.4)
    a.set_xlabel("Retraining events (mean)"); a.set_ylabel("Recall gain over static")
    a.set_xlim(0, 9.8); a.set_ylim(0.2, 0.56)
    from matplotlib.lines import Line2D
    a.legend([Line2D([], [], marker=shp[s], ls="", color="#6B6B6B") for s in shp],
             [STITLE[s] for s in shp], loc="lower center", handletextpad=0.2)
    xs = np.arange(len(pols))
    off = {"gradual": -0.22, "abrupt": 0.0, "combined": 0.22}
    for sc in shp:
        sub = g[(g.scenario == sc) & g.policy.isin(pols)].set_index("policy").reindex(pols)
        b.scatter(xs + off[sc], sub.gain_per_refit, marker=shp[sc], s=24,
                  color=[COL[p] for p in pols], edgecolor="white", lw=0.4)
    b.set_yscale("log"); b.set_yticks([0.03, 0.1, 0.3]); b.set_yticklabels(["0.03", "0.1", "0.3"])
    b.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    SHORT = {"cumulative": "Cumul.", "window": "Window", "recency": "Recency", "triggered": "Trig. (win.)", "triggered_recency": "Trig. (rec.)"}
    b.set_xticks(xs); b.set_xticklabels([SHORT[p] for p in pols], fontsize=7, rotation=35, ha="right")
    b.set_ylabel("Gain per retraining event")
    letter(a, "a"); letter(b, "b")
    return fig, "fig_cost.png"


def fig_explanations():
    ex = pd.read_csv(SIM / "tables" / "table_explanations.csv").set_index("scenario")
    xs_ = pd.read_csv(SIM / "tables" / "table_explanations_excess.csv").set_index("scenario")
    real = pd.read_csv(REAL / "era_explanations.csv").iloc[0]
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.4, 2.4), gridspec_kw={"wspace": 0.38})
    labels = ["Stat.", "Grad.", "Abrupt", "Comb.", "Real\nE1/E2"]
    for i, sc in enumerate(SCEN):
        a.errorbar(i, ex.loc[sc, "kendall_tau_mean"], yerr=ex.loc[sc, "kendall_tau_sd"], fmt="o",
                   color="#0072B2", ms=4, capsize=2, lw=1)
    a.plot([4 - 0.25, 4 + 0.25], [real.kendall_tau_null_mean] * 2, color="#6B6B6B", lw=1.5)
    a.vlines(4, real.kendall_tau_null_min, real.kendall_tau_null_max, color="#6B6B6B", lw=1)
    a.scatter(4, real.kendall_tau_E1_vs_E2, color="#D55E00", s=22, zorder=3)
    a.set_xticks(range(5)); a.set_xticklabels(labels); a.set_xlim(-0.5, 4.5)
    a.set_ylabel("Kendall τ between\nShapley rankings"); a.set_ylim(0.3, 0.75)
    a.set_title("Rankings agree less as drift grows")
    cats = ["Gradual", "Abrupt", "Combined", "Real\nE1/E2"]
    top = [xs_.loc[s.lower(), "median_excess_top10"] for s in cats[:3]] + [real.median_excess_ks_top10]
    rest = [xs_.loc[s.lower(), "median_excess_rest"] for s in cats[:3]] + [real.median_excess_ks_rest]
    x = np.arange(4)
    b.scatter(x - 0.12, top, color="#D55E00", marker="o", s=24, label="10 most important features")
    b.scatter(x + 0.12, rest, color="#6B6B6B", marker="s", s=20, label="other features")
    b.set_xticks(x); b.set_xticklabels(cats); b.set_ylim(0, 0.7)
    b.set_ylabel("Median excess KS shift\nof scam contracts")
    b.text(0.05, top[0], "10 most important", fontsize=7, color="#D55E00", va="center")
    b.text(0.25, rest[0] - 0.05, "others", fontsize=7, color="#6B6B6B", va="center")
    b.set_title("Important features shift most")
    letter(a, "a"); letter(b, "b")
    return fig, "fig_explanations.png"


def fig_realdata():
    F = pd.read_csv(REAL / "era_forward.csv")
    rows = [("E1→E2", "all99", "all"), ("E1→E2", "opcode76", "opcodes"),
            ("E1+E2→E3", "all99", "all"), ("E1+E2→E3", "opcode76", "opcodes")]
    fig, axs = plt.subplots(1, 2, figsize=(5.4, 2.4), sharey=False, gridspec_kw={"wspace": 0.3})
    for ax, met, lo, hi, ttl in [(axs[0], "recall", "recall_lo", "recall_hi", "Recall falls on E1→E2"),
                                 (axs[1], "roc_auc", "auc_lo", "auc_hi", "AUC falls far less")]:
        for i, (tr, fs, _) in enumerate(rows):
            key = tr.replace("→", "->")
            c = F[(F.features == fs) & (F.design == "counterpart " + key)][met]
            f = F[(F.features == fs) & (F.design == "forward " + key)].iloc[0]
            ax.errorbar(i - 0.12, c.mean(), yerr=c.std(), fmt="s", color="#6B6B6B", ms=4, capsize=2, lw=1,
                        label="random split, same size" if i == 0 else None)
            ax.errorbar(i + 0.12, f[met], yerr=[[f[met] - f[lo]], [f[hi] - f[met]]], fmt="o", color="#D55E00",
                        ms=4, capsize=2, lw=1, label="forward in time" if i == 0 else None)
        ax.set_xticks(range(4)); ax.set_xticklabels([f"{r[0].replace('E1+E2', '')}\n{r[2]}" for r in rows])
        ax.set_title(ttl); ax.set_xlim(-0.5, 3.5)
    axs[0].set_ylabel("Recall"); axs[0].set_ylim(0, 1.02)
    axs[1].set_ylabel("ROC AUC"); axs[1].set_ylim(0.75, 1.0)
    axs[0].legend(loc="center left", bbox_to_anchor=(0.0, 0.45), handletextpad=0.2)
    letter(axs[0], "a"); letter(axs[1], "b")
    return fig, "fig_realdata.png"


FIGS = [fig_recall, fig_trajectories, fig_cost, fig_explanations, fig_realdata]

if __name__ == "__main__":
    for make in FIGS:
        fig, name = make()
        fig.savefig(OUT / name)
        plt.close(fig)
        print("saved", OUT / name)

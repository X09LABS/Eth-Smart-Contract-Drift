"""Semi-synthetic drift generator built from the real X-SPIDE contracts.

Every run partitions the 7,446 real contracts (880 scams) into Q = 12 quarters,
WITHOUT replacement, so no contract appears twice and no training contract can
reappear in a test quarter. Real feature vectors are kept, so sparsity, feature
dependence and the real scam signature are preserved. Drift is then injected:

  stationary : contracts assigned to quarters uniformly at random.
  gradual    : scam contracts are ordered along their main axis of variation
               (first principal component of scam opcode profiles) with noise,
               so early quarters hold one end of the scam population and late
               quarters the other (Spearman(axis, quarter) ~ gamma). From quarter
               LOOKALIKE_START a growing share of benign contracts (up to
               LOOKALIKE_MAX) copies LOOKALIKE_MIX of a scam's opcode profile.
  abrupt     : from quarter CAMO_START every scam is camouflaged: its features
               become a convex mix kappa * scam + (1 - kappa) * benign donor
               (opcode frequencies directly; account features on log1p scale).
  combined   : gradual and abrupt together.

Features: 23 account features + 76 opcode weighted frequencies (Eq. 1, sum 100).
Convex mixes of weighted-frequency vectors still sum to 100.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

Q = 12
N_ACCT = 23
GAMMA = 0.9            # gradual: Spearman correlation between scam axis and quarter
LOOKALIKE_START = 4    # gradual: first quarter with benign look-alikes
LOOKALIKE_MAX = 0.25   # gradual: share of benign look-alikes reached at quarter Q
LOOKALIKE_MIX = 0.60   # gradual: share of the scam opcode profile copied
CAMO_START = 7         # abrupt: first camouflaged quarter
KAPPA = 0.45           # abrupt: share of the scam's own signal kept
SCENARIOS = ("stationary", "gradual", "abrupt", "combined")


def load_real(path: str):
    """Load DS_deployed_bytecode.csv; return features (99 columns), labels, names."""
    ds = pd.read_csv(path)
    cols = list(ds.columns)
    acct = cols[1:1 + N_ACCT]
    ops = cols[1 + N_ACCT:1 + N_ACCT + 76]
    cnt = ds[ops].astype(float)
    W = 100.0 * cnt.div(cnt.sum(axis=1), axis=0)          # Eq. (1)
    X = pd.concat([ds[acct].astype(float), W], axis=1)
    y = ds["target"].astype(int).to_numpy()
    return X.to_numpy(), y, acct, ops, ds["address"].str.lower().to_numpy()


def scam_axis(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Score of each scam contract on the first principal component of scam opcode profiles."""
    S = X[y == 1, N_ACCT:]
    Z = (S - S.mean(0)) / (S.std(0) + 1e-9)
    _, _, vt = np.linalg.svd(Z, full_matrices=False)
    score = np.full(len(y), np.nan)
    score[y == 1] = Z @ vt[0]
    return score


def _split_sizes(n: int, q: int, rng) -> np.ndarray:
    base = np.full(q, n // q)
    base[rng.choice(q, n % q, replace=False)] += 1
    return base


def _assign_quarters(idx: np.ndarray, key: np.ndarray, rng) -> dict:
    """Sort idx by key and cut into Q consecutive blocks of near-equal size.
    Returns {contract index: quarter}."""
    order = idx[np.argsort(key, kind="stable")]
    sizes = _split_sizes(len(idx), Q, rng)
    quarter = np.repeat(np.arange(1, Q + 1), sizes)
    return dict(zip(order.tolist(), quarter.tolist()))


def _mix(a: np.ndarray, b: np.ndarray, w: float) -> np.ndarray:
    """w * a + (1 - w) * b; account part on log1p scale, opcode part directly."""
    out = np.empty_like(a)
    out[..., :N_ACCT] = np.expm1(w * np.log1p(np.clip(a[..., :N_ACCT], 0, None))
                                 + (1 - w) * np.log1p(np.clip(b[..., :N_ACCT], 0, None)))
    out[..., N_ACCT:] = w * a[..., N_ACCT:] + (1 - w) * b[..., N_ACCT:]
    return out


def generate(X: np.ndarray, y: np.ndarray, scenario: str, seed: int, axis: np.ndarray | None = None):
    """Return (features, labels, quarters, info) for one run."""
    if scenario not in SCENARIOS:
        raise ValueError(scenario)
    rng = np.random.default_rng(seed)
    gradual = scenario in ("gradual", "combined")
    abrupt = scenario in ("abrupt", "combined")
    scam = np.where(y == 1)[0]
    ben = np.where(y == 0)[0]

    # quarter assignment (each real contract exactly once)
    if gradual:
        if axis is None:
            axis = scam_axis(X, y)
        z = (axis[scam] - axis[scam].mean()) / axis[scam].std()
        key = GAMMA * z + np.sqrt(1 - GAMMA ** 2) * rng.standard_normal(len(scam))
    else:
        key = rng.random(len(scam))
    qmap = _assign_quarters(scam, key, rng)
    qmap.update(_assign_quarters(ben, rng.random(len(ben)), rng))
    order = rng.permutation(len(y))
    quarter = np.array([qmap[i] for i in order])
    Xo, yo = X[order].copy(), y[order].copy()
    lookalike = np.zeros(len(yo), bool)
    camouflaged = np.zeros(len(yo), bool)

    # benign look-alikes (gradual): copy LOOKALIKE_MIX of an early-quarter scam's opcodes
    if gradual:
        early_scams = Xo[(yo == 1) & (quarter <= 3)]
        for q in range(LOOKALIKE_START, Q + 1):
            share = LOOKALIKE_MAX * (q - LOOKALIKE_START + 1) / (Q - LOOKALIKE_START + 1)
            bq = np.where((yo == 0) & (quarter == q))[0]
            pick = rng.choice(bq, int(round(share * len(bq))), replace=False)
            donors = early_scams[rng.integers(0, len(early_scams), len(pick))]
            Xo[pick, N_ACCT:] = (LOOKALIKE_MIX * donors[:, N_ACCT:]
                                 + (1 - LOOKALIKE_MIX) * Xo[pick, N_ACCT:])
            lookalike[pick] = True

    # abrupt camouflage: mix each late scam with a benign donor from the same quarter
    if abrupt:
        for q in range(CAMO_START, Q + 1):
            sq = np.where((yo == 1) & (quarter == q))[0]
            bq = np.where((yo == 0) & (quarter == q) & ~lookalike)[0]
            donors = Xo[rng.choice(bq, len(sq), replace=True)]
            Xo[sq] = _mix(Xo[sq], donors, KAPPA)
            camouflaged[sq] = True

    info = dict(lookalike=lookalike, camouflaged=camouflaged, source_index=order)
    return Xo, yo, quarter, info

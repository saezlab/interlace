"""Clone-set permutation test for programme x IGH-module spatial association (sparse-data-safe null).

Null: for each IGH module, its clone weights (columns of the column-normalised soft assignment Q) are permuted among
clones with similar detection counts (strata of log1p total detections). The fake module score is then computed exactly
as INTERLACE computes module_ovr (Xsp @ Q_norm -> column z-score -> minus mean of the other modules -> z-score; the
"other modules" are the real ones). Every fake module is therefore built from real, sparse clone detection maps
(zero fraction, long tail and each clone's own spatial clustering are kept), and has the same size and detection-count
profile as the real module. The test asks whether the clones INTERLACE grouped into a module co-localise with a
programme more than random clone sets of matched detection frequency.

Statistics (both abundance-weighted with sqrt(abundance_programme * abundance_IGH), as in the HH test):
  lag: symmetric weighted spatial-lag correlation (whole association)
  hh : symmetric co-high statistic C_HH (positive parts only), identical to the notebook's _calculate_hh_matrix"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp


def _zcol(M):
    return (M - M.mean(0)) / np.maximum(M.std(0), 1e-8)


def module_ovr(Xsp, Q):
    """INTERLACE module_ovr (global z-scores, as computed with spot_section_ids=None)."""
    Qn = Q / np.maximum(Q.sum(0, keepdims=True), 1e-8)
    Z = _zcol(np.asarray(Xsp @ Qn))
    K = Q.shape[1]
    return _zcol(Z - (Z.sum(1, keepdims=True) - Z) / (K - 1)), Z, Qn


def _wz(M, wn):
    mu = (wn[:, None] * M).sum(0)
    sd = np.sqrt((wn[:, None] * (M - mu) ** 2).sum(0))
    return (M - mu) / np.maximum(sd, np.sqrt(1e-12))


def pair_stats(X, Y, WX, WY, w):
    """Returns array (2, n_programmes, n_igh): [lag correlation, C_HH]."""
    wn = np.asarray(w, float) / np.sum(w)
    zX, zY, zWX, zWY = _wz(X, wn), _wz(Y, wn), _wz(WX, wn), _wz(WY, wn)
    lag = 0.5 * ((wn[:, None] * zX).T @ zWY + (wn[:, None] * zWX).T @ zY)
    hh = 0.5 * (np.clip(zX, 0, None).T @ (wn[:, None] * np.clip(zWY, 0, None))
                + (np.clip(zY, 0, None).T @ (wn[:, None] * np.clip(zWX, 0, None))).T)
    return np.stack([lag, hh])


def detection_strata(detections_per_clone, n_bins=10):
    """Strata of clones with similar total detection counts (quantiles of log1p counts; ties kept together)."""
    c = np.log1p(np.asarray(detections_per_clone, float))
    return pd.qcut(c, q=n_bins, labels=False, duplicates="drop").astype(int)


def clone_set_test(Xsp, Q, programmes, igh_abundance, W, strata, n_perm=3000, seed=0, verbose=True):
    """programmes: {layer: (X spots x modules, abundance per spot)}. W: row-normalised spatial graph (spots x spots).

    Returns {layer: dict(obs, p, null_mean, null_sd, z)}, each array (2, n_modules_layer, K) for [lag, hh].
    """
    Xs = sp.csr_matrix(Xsp)
    O, Z, Qn = module_ovr(Xs, Q)
    K = Q.shape[1]
    rest = (Z.sum(1, keepdims=True) - Z) / (K - 1)
    WO = W @ O
    res = {}
    for layer, (X, ab) in programmes.items():
        w = np.sqrt(np.clip(ab, 0, None) * np.clip(igh_abundance, 0, None)) + 1e-12
        WX = W @ X
        obs = pair_stats(X, O, WX, WO, w)
        res[layer] = dict(X=X, WX=WX, w=w, obs=obs, exceed=np.zeros_like(obs), s1=np.zeros_like(obs),
                          s2=np.zeros_like(obs))
    rng = np.random.default_rng(seed)
    groups = [np.where(strata == s)[0] for s in np.unique(strata)]
    for b in range(n_perm):
        Qf = Qn.copy()
        for idx in groups:
            # independent within-stratum permutation of every module's weight column
            order = np.argsort(rng.random((len(idx), K)), axis=0)
            Qf[idx] = np.take_along_axis(Qn[idx], order, axis=0)
        Of = _zcol(_zcol(np.asarray(Xs @ Qf)) - rest)
        WOf = W @ Of
        for r in res.values():
            null = pair_stats(r["X"], Of, r["WX"], WOf, r["w"])
            r["exceed"] += null >= r["obs"]
            r["s1"] += null
            r["s2"] += null ** 2
        if verbose and (b + 1) % 500 == 0:
            print(f"  {b + 1}/{n_perm} permutations")
    out = {}
    for layer, r in res.items():
        mean = r["s1"] / n_perm
        sd = np.sqrt(np.maximum(r["s2"] / n_perm - mean ** 2, 0))
        out[layer] = dict(obs=r["obs"], p=(r["exceed"] + 1) / (n_perm + 1), null_mean=mean, null_sd=sd,
                          z=(r["obs"] - mean) / np.maximum(sd, 1e-12))
    return out


__all__ = [
    "clone_set_test",
    "detection_strata",
    "module_ovr",
    "pair_stats",
]

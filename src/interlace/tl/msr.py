"""Moran spectral randomization (MSR) null for cross-layer spatial association.

Wagner & Dray (2015, Methods Ecol Evol 6:1169) "singleton" MSR: a variable is expanded on the Moran eigenvector maps
(MEMs; eigenvectors of the doubly-centred spatial weight matrix H W H of each section) and surrogates are built by
flipping the sign of every MEM coefficient at random. Each surrogate keeps the mean, variance, Moran's I and the whole
spatial power spectrum of the original variable; only the spatial phase is randomised. All modules of one layer get the
same signs in a surrogate, so their mutual correlation is kept (as in the block permutation of the HH test)."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def mem_bases(W, sections):
    """Per section: (spot indices, MEM matrix U with orthonormal columns spanning the centred space)."""
    W = sp.csr_matrix(W)
    sections = np.asarray(sections).astype(str)
    bases = []
    for s in np.unique(sections):
        idx = np.where(sections == s)[0]
        Ws = W[idx][:, idx].toarray().astype(np.float64)
        Ws = 0.5 * (Ws + Ws.T)
        n = len(idx)
        H = np.eye(n) - 1.0 / n
        evals, U = np.linalg.eigh(H @ Ws @ H)
        # drop the eigenvector of the constant vector (orthogonal complement of the centred space)
        const = np.abs(U.T @ np.ones(n) / np.sqrt(n))
        U = U[:, const < 0.5]
        bases.append((idx, U))
    return bases


def msr_surrogate(Y, bases, rng):
    """One MSR surrogate of the spots x variables matrix Y (same random signs for all columns)."""
    Y = np.asarray(Y, np.float64)
    out = Y.copy()
    for idx, U in bases:
        Ys = Y[idx]
        mu = Ys.mean(0, keepdims=True)
        C = U.T @ (Ys - mu)
        signs = rng.choice([-1.0, 1.0], size=(U.shape[1], 1))
        out[idx] = mu + U @ (signs * C)
    return out


def msr_test(stat_fn, X, Y, W_lag, bases, n_surrogates=999, seed=42):
    """Generic MSR test. stat_fn(X, Y, WX, WY) -> matrix; Y is randomised, X fixed.

    Returns observed, one-sided p (surrogate >= observed), null mean, null sd, z.
    """
    rng = np.random.default_rng(seed)
    WX, WY = W_lag @ X, W_lag @ Y
    obs = stat_fn(X, Y, WX, WY)
    exceed = np.zeros_like(obs)
    s1 = np.zeros_like(obs)
    s2 = np.zeros_like(obs)
    for _ in range(n_surrogates):
        Yp = msr_surrogate(Y, bases, rng)
        null = stat_fn(X, Yp, WX, W_lag @ Yp)
        exceed += null >= obs
        s1 += null
        s2 += null ** 2
    mean = s1 / n_surrogates
    sd = np.sqrt(np.maximum(s2 / n_surrogates - mean ** 2, 0))
    p = (exceed + 1) / (n_surrogates + 1)
    z = np.where(sd > 1e-12, (obs - mean) / np.maximum(sd, 1e-12), np.nan)
    return obs, p, mean, sd, z


def _row_normalize(W, eps=1e-12):
    W = sp.csr_matrix(W, dtype=np.float64)
    W.setdiag(0)
    W.eliminate_zeros()
    s = np.asarray(W.sum(axis=1)).ravel()
    inv = np.zeros_like(s)
    inv[s > eps] = 1.0 / s[s > eps]
    return sp.diags(inv) @ W


def _spatial_affinity(X, Y, W):
    """Unweighted module affinity as in the model: 0.5 * (corr(X, W Y) + corr(Y, W X)^T)."""
    def z(A):
        return (A - A.mean(0)) / np.maximum(A.std(0), 1e-8)
    n = X.shape[0]
    return 0.5 * (z(X).T @ z(W @ Y) / n + (z(Y).T @ z(W @ X) / n).T)


def _scipy_graph(W):
    if hasattr(W, "detach"):
        W = W.detach().cpu()
        W = W.coalesce() if W.is_sparse else W.to_sparse().coalesce()
        idx = W.indices().numpy()
        return sp.csr_matrix((W.values().numpy(), (idx[0], idx[1])), shape=tuple(W.shape))
    return sp.csr_matrix(W)


def module_affinity_test(inputs, result, pairs=None, *, keep_q=0.5, scope="section", n_surrogates=999,
                         seed=42, fdr_method="fdr_bh"):
    """Significance of the learned module affinities against a Moran spectral randomisation (MSR) null.

    For every layer pair (i, j) the affinity of the model (``affinity_mode="high_abundance"``) is
    recomputed from the module OVR profiles (symmetric spatial cross-correlation, unweighted) on the
    spots in the top ``1 - keep_q`` of both
    layers' abundance weight (quantiles per section with ``scope="section"``, as
    ``abundance_quantile_scope="section"``; over all spots with ``"pooled"``) and the spot graph
    restricted to them. MSR surrogates of layer j's profiles keep each profile's spatial
    autocorrelation and, because all modules of the layer share the random signs, their mutual
    correlation; layer i stays fixed. Two-sided p = (2 * min(#null >= obs, #null <= obs) + 1) / (n + 1),
    corrected over all module pairs of all layer pairs (``fdr_method``, statsmodels).

    Parameters
    ----------
    inputs : InterlaceInputs used for ``predict``.
    result : InterlaceResult of ``model.predict(inputs)``.
    pairs : list of (i, j) layer indices or names; layer j is randomised. Default: every pair with a
        learned affinity, i < j.

    Returns
    -------
    table : one row per module pair (layers, modules, affinity, null mean / sd, z, p, fdr).
    fdr : {(i, j): K_i x K_j FDR matrix}.
    """
    import pandas as pd
    from statsmodels.stats.multitest import multipletests

    names = list(result.group_names or inputs.group_names)
    index = {name: k for k, name in enumerate(names)}
    if pairs is None:
        pairs = [(i, j) for i in range(len(names)) for j in range(i + 1, len(names))
                 if result.cross_affinity[i][j] is not None]
    pairs = [(index.get(i, i), index.get(j, j)) for i, j in pairs]
    W = _scipy_graph(inputs.spot_W)
    sections = (np.zeros(W.shape[0], dtype=int) if inputs.spot_section_ids is None
                else np.asarray(inputs.spot_section_ids[0]).reshape(-1))
    if scope not in {"section", "pooled"}:
        raise ValueError("scope must be 'section' or 'pooled'")
    groups = sections if scope == "section" else np.zeros_like(sections)
    bases = mem_bases(W, sections)
    weights = [np.ones(W.shape[0]) if inputs.Xsp_weights is None else
               np.clip(np.asarray(w, dtype=float).reshape(-1), 0, None) for w in
               (inputs.Xsp_weights or [None] * len(names))]

    setups = {}
    for i, j in pairs:
        keep = np.ones(W.shape[0], dtype=bool)
        for w in (weights[i], weights[j]):
            for g in np.unique(groups):
                rows = groups == g
                keep[rows] &= w[rows] >= np.quantile(w[rows], keep_q)
        Wk = _row_normalize(W[keep][:, keep])
        X = np.asarray(result.module_ovr[i], dtype=np.float64)[keep]
        observed = _spatial_affinity(X, np.asarray(result.module_ovr[j], dtype=np.float64)[keep], Wk)
        stored = result.cross_affinity[i][j]
        if stored is not None and result.cross_affinity[j][i] is not None:
            stored = 0.5 * (np.asarray(stored) + np.asarray(result.cross_affinity[j][i]).T)
            diff = float(np.nanmax(np.abs(observed - stored)))
            if diff > 1e-3:
                raise ValueError(f"layers {names[i]}-{names[j]}: recomputed affinity differs from the model's by "
                                 f"{diff:.2e}; check keep_q / scope against the model settings")
        setups[(i, j)] = dict(keep=keep, W=Wk, X=X, obs=observed, ge=np.zeros_like(observed),
                              le=np.zeros_like(observed), s1=np.zeros_like(observed), s2=np.zeros_like(observed))

    rng = np.random.default_rng(seed)
    randomised = sorted({j for _, j in pairs})
    for _ in range(int(n_surrogates)):
        nulls = {j: msr_surrogate(np.asarray(result.module_ovr[j], dtype=np.float64), bases, rng) for j in randomised}
        for (i, j), d in setups.items():
            null = _spatial_affinity(d["X"], nulls[j][d["keep"]], d["W"])
            d["ge"] += null >= d["obs"]
            d["le"] += null <= d["obs"]
            d["s1"] += null
            d["s2"] += null ** 2

    tables = []
    for (i, j), d in setups.items():
        mean = d["s1"] / n_surrogates
        sd = np.sqrt(np.maximum(d["s2"] / n_surrogates - mean ** 2, 0))
        z = np.where(sd > 1e-12, (d["obs"] - mean) / np.maximum(sd, 1e-12), np.nan)
        p = np.minimum(1.0, 2 * (np.minimum(d["ge"], d["le"]) + 1) / (n_surrogates + 1))
        a, b = np.meshgrid(np.arange(p.shape[0]), np.arange(p.shape[1]), indexing="ij")
        tables.append(pd.DataFrame({"layer_i": names[i], "module_i": a.ravel(), "layer_j": names[j],
                                    "module_j": b.ravel(), "affinity": d["obs"].ravel(), "null_mean": mean.ravel(),
                                    "null_sd": sd.ravel(), "z": z.ravel(), "p": p.ravel(),
                                    "n_spots": int(d["keep"].sum())}))
    table = pd.concat(tables, ignore_index=True)
    table["fdr"] = multipletests(table["p"], method=fdr_method)[1]
    fdr = {}
    for (i, j) in setups:
        sub = table[(table["layer_i"] == names[i]) & (table["layer_j"] == names[j])]
        fdr[(i, j)] = sub.pivot(index="module_i", columns="module_j", values="fdr").to_numpy()
    return table, fdr


__all__ = [
    "mem_bases",
    "module_affinity_test",
    "msr_surrogate",
    "msr_test",
]

"""Module cohesion that can be compared across layers.

Layers differ in the number of modules, in module sizes, in how dense their feature graphs are (the
``k`` of the graph) and in the scale of their associations (correlation, Tanimoto, ...). Raw
within-module density or retained edge mass depend on all of these. ``module_cohesion`` reports
measures that do not:

- ``auc``: probability that a within-module feature pair has a higher association than a pair with one
  feature in and one outside the module (``varp["association"]``; ranks only, so independent of the
  association's scale and of the graph's ``k``; 0.5 = random, 1 = perfectly separated);
- ``lift``: share of the module's graph edge mass that stays inside the module, divided by its
  expectation when edges are placed at random with the same feature degrees (= module volume / layer
  volume); 1 = random. ``lift_z``, ``lift_p``: against label permutations within the layer that keep
  every module's size;
- ``morans_i``: spatial autocorrelation of the module score (Moran's I on the spot graph, within
  sections). All layers share the spots and the spot graph, so it compares directly across layers.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import rankdata

from interlace._utils import to_numpy


def _csr(matrix):
    if hasattr(matrix, "detach"):
        matrix = matrix.detach().cpu()
        if matrix.layout != __import__("torch").strided:
            matrix = matrix.to_sparse_coo().coalesce()
            idx = matrix.indices().numpy()
            return sp.csr_matrix((matrix.values().numpy().astype(float), (idx[0], idx[1])), shape=tuple(matrix.shape))
        matrix = matrix.numpy()
    return sp.csr_matrix(matrix, dtype=float)


def _positive_graph(adjacency):
    A = _csr(adjacency)
    A.setdiag(0.0)
    A.data[~np.isfinite(A.data) | (A.data < 0)] = 0.0
    A.eliminate_zeros()
    return A


def within_between_auc(S, labels, module):
    """AUC of within-module association vs association of the module's features to the other features."""
    S = np.asarray(S, dtype=np.float64)
    members = np.flatnonzero(labels == module)
    others = np.flatnonzero(labels != module)
    if members.size < 2 or others.size < 1:
        return np.nan
    iu = np.triu_indices(members.size, k=1)
    within = S[np.ix_(members, members)][iu]
    between = S[np.ix_(members, others)].ravel()
    within, between = within[np.isfinite(within)], between[np.isfinite(between)]
    if within.size == 0 or between.size == 0:
        return np.nan
    ranks = rankdata(np.concatenate([within, between]))
    u = ranks[: within.size].sum() - within.size * (within.size + 1) / 2
    return float(u / (within.size * between.size))


def _retained(A, labels, n_modules):
    """Edge mass kept inside each module and each module's volume (hard labels)."""
    Y = sp.csr_matrix((np.ones(len(labels)), (np.arange(len(labels)), labels)), shape=(len(labels), n_modules))
    inside = np.asarray((Y.T @ A @ Y).diagonal()).ravel()
    volume = np.asarray(Y.T @ np.asarray(A.sum(axis=1)).ravel()).ravel()
    return inside, volume


def _module_scores(Xsp, Q, sections, eps=1e-8):
    """Module score as in the model: Xsp @ column-normalised Q, z-scored within each section."""
    X = Xsp.toarray() if sp.issparse(Xsp) else np.asarray(to_numpy(Xsp), dtype=np.float64)
    Q = np.asarray(Q, dtype=np.float64)
    raw = X @ (Q / np.maximum(Q.sum(axis=0, keepdims=True), eps))
    out = np.empty_like(raw)
    for s in np.unique(sections):
        rows = sections == s
        block = raw[rows]
        out[rows] = (block - block.mean(0)) / np.maximum(block.std(0), eps)
    return out


def morans_i(values, W, sections):
    """Moran's I of every column (values centred within each section; W row-normalised, block-diagonal)."""
    Z = np.asarray(values, dtype=np.float64).copy()
    for s in np.unique(sections):
        rows = sections == s
        Z[rows] -= Z[rows].mean(0)
    W = sp.csr_matrix(W, dtype=float)
    n, s0 = W.shape[0], W.sum()
    num = np.einsum("ij,ij->j", Z, W @ Z)
    den = np.einsum("ij,ij->j", Z, Z)
    return (n / s0) * num / np.maximum(den, 1e-12)


def module_cohesion(inputs, result, associations=None, *, association_key="association", n_perm=999, seed=0,
                    min_size=2):
    """Per-module cohesion measures that compare across layers (see the module docstring).

    Parameters
    ----------
    inputs : InterlaceInputs the model was trained / evaluated on (feature graphs, spatial features,
        spot graph, sections).
    result : InterlaceResult of ``model.predict(inputs)`` (hard labels and soft assignments).
    associations : the MuData the inputs were built from (``varp[association_key]`` of every layer), or
        {layer: features x features matrix / DataFrame}. Without it, ``auc`` is not computed.
    n_perm : label permutations for ``lift_z`` / ``lift_p`` (0 to skip).
    min_size : modules with fewer features are skipped.

    Returns
    -------
    DataFrame with one row per used module: layer, module, n_features, auc, lift, lift_z, lift_p,
    morans_i.
    """
    names = list(result.group_names or inputs.group_names)
    rng = np.random.default_rng(seed)
    sections = (np.zeros(inputs.Xsp[0].shape[0], dtype=int) if inputs.spot_section_ids is None
                else np.asarray(to_numpy(inputs.spot_section_ids[0])).reshape(-1))
    W = _csr(inputs.spot_W)
    rows = []
    for k, layer in enumerate(names):
        labels = np.asarray(result.labels[k], dtype=int)
        n_modules = int(np.asarray(result.q[k]).shape[1])
        A = _positive_graph(inputs.adjs[k])
        inside, volume = _retained(A, labels, n_modules)
        total = volume.sum()
        expected = volume / max(total, 1e-12)
        lift = np.where(volume > 0, inside / np.maximum(volume, 1e-12), np.nan) / np.maximum(expected, 1e-12)
        if n_perm:
            null = np.empty((int(n_perm), n_modules))
            for b in range(int(n_perm)):
                perm_inside, perm_volume = _retained(A, rng.permutation(labels), n_modules)
                null[b] = (perm_inside / np.maximum(perm_volume, 1e-12)) / np.maximum(perm_volume / total, 1e-12)
            mu, sd = null.mean(0), null.std(0)
            lift_z = np.where(sd > 0, (lift - mu) / np.maximum(sd, 1e-12), np.nan)
            lift_p = ((null >= lift[None, :]).sum(0) + 1) / (int(n_perm) + 1)
        else:
            lift_z = lift_p = np.full(n_modules, np.nan)

        S = None
        if associations is not None:
            if hasattr(associations, "mod"):
                S = associations[layer].varp[association_key]
                S = S.toarray() if sp.issparse(S) else np.asarray(S)
            elif layer in associations:
                S = associations[layer]
                if isinstance(S, pd.DataFrame) and inputs.feature_names is not None:
                    order = [str(f) for f in inputs.feature_names[k]]
                    S = S.loc[order, order]
                S = np.asarray(S)
            if S is not None and S.shape != (len(labels), len(labels)):
                raise ValueError(f"{layer}: association is {S.shape}, the layer has {len(labels)} features")

        moran = morans_i(_module_scores(inputs.Xsp[k], result.q[k], sections), W, sections)
        for m in np.unique(labels):
            size = int((labels == m).sum())
            if size < min_size:
                continue
            rows.append({"layer": layer, "module": int(m), "n_features": size,
                         "auc": within_between_auc(S, labels, m) if S is not None else np.nan,
                         "lift": float(lift[m]), "lift_z": float(lift_z[m]), "lift_p": float(lift_p[m]),
                         "morans_i": float(moran[m])})
    return pd.DataFrame(rows)


def reliable_modules(cohesion, *, min_auc=0.6, max_lift_p=0.05, min_morans_i=0.3, min_size=3, layers=None):
    """Modules that pass the same cohesion thresholds in every layer.

    cohesion : the table of ``module_cohesion``. A module is kept when its features agree with the prior
    association (``auc >= min_auc``), it is a dense part of its feature graph (``lift_p <= max_lift_p``),
    its spatial score is not noise (``morans_i >= min_morans_i``) and it has at least ``min_size``
    features. The measures are comparable across layers, so one set of thresholds serves all layers;
    a threshold set to ``None`` is not applied.

    Returns (``{layer: [modules]}``, the table with a boolean column ``reliable``).
    """
    table = cohesion.copy()
    keep = table["n_features"] >= int(min_size)
    if min_auc is not None:
        keep &= table["auc"] >= float(min_auc)
    if max_lift_p is not None:
        keep &= table["lift_p"] <= float(max_lift_p)
    if min_morans_i is not None:
        keep &= table["morans_i"] >= float(min_morans_i)
    table["reliable"] = keep.to_numpy()
    layers = list(dict.fromkeys(table["layer"])) if layers is None else list(layers)
    selected = {layer: sorted(table.loc[(table["layer"] == layer) & table["reliable"], "module"].astype(int).tolist())
                for layer in layers}
    return selected, table


__all__ = ["module_cohesion", "morans_i", "reliable_modules", "within_between_auc"]

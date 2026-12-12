"""INTERLACE inputs from a filtered MuData.

Input format
------------
One MuData, one modality per INTERLACE layer; every modality has the same spots (``obs_names``, same
order). Features (``var``) are already filtered.

==============================================  ========================================================
``mdata[layer].X``                              spatial abundance of every feature (spots x features)
``mdata[layer].varp["association"]``            feature x feature association (correlation, structural
                                                similarity, ...); symmetric, any scale, only the
                                                positive part is used for the graph
``mdata[layer].obs["interlace_weight"]``        optional per-spot abundance weight of the layer
                                                (e.g. cell-type proportion); 1 when missing
``mdata.obsm["spatial"]``                       spot coordinates (or ``obsm["spatial"]`` of every
                                                modality)
``mdata.obs["section"]``                        tissue section of every spot (optional; one section
                                                when missing)
==============================================  ========================================================

Four builders write their results back into the MuData:

==================  ===================================  =======================================
function            result                               stored in
==================  ===================================  =======================================
``build_adj``       within-layer feature graph            ``mdata[layer].varp["interlace_adj"]``
``build_xsp``       spatial feature matrix (corrected)   ``mdata[layer].layers["interlace_xsp"]``
``build_xs``        node features (SVD of ``Xsp``)        ``mdata[layer].varm["interlace_xs"]``
``build_s_sim``     signed cross-layer similarity and    ``mdata.uns["interlace"]["s_sim"]``,
                    the spot graph                       ``mdata.obsp["interlace_spot_W"]``
==================  ===================================  =======================================

``interlace.InterlaceInputs.from_mudata(mdata)`` then collects everything for the model.
Associations can come from anywhere; ``coexpression`` and ``add_association`` help with the common
case of a single-cell co-expression matrix, and ``interlace.pp.msi`` builds structural similarities of
annotated MSI peaks.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD

from interlace._utils import to_dense_float32, to_nonnegative_float32
from interlace.pp.graphs import ensure_min_degree_one, mutual_topk, positive_tie_aware_ranks
from interlace.pp.spatial import (
    restrict_spatial_graph,
    section_aware_spatial_knn,
    weighted_spatial_cross_similarity,
    zscore_columns,
)

ASSOCIATION_KEY = "association"
WEIGHT_KEY = "interlace_weight"
ADJ_KEY = "interlace_adj"
XSP_KEY = "interlace_xsp"
XS_KEY = "interlace_xs"
SPOT_W_KEY = "interlace_spot_W"
UNS_KEY = "interlace"
SECTION_KEY = "section"
SPATIAL_KEY = "spatial"
XSP_CORRECTIONS = ("none", "zscore", "regress", "spot_center")


# ====================================================================== helpers
def _layers(mdata, layers):
    names = list(mdata.mod) if layers is None else list(layers)
    missing = [name for name in names if name not in mdata.mod]
    if missing:
        raise KeyError(f"layers not in the MuData: {missing}")
    return names


def _per_layer(value, layer, name):
    """Scalar setting, or a {layer: value} mapping."""
    if isinstance(value, Mapping):
        if layer not in value:
            raise KeyError(f"{name}: no value for layer {layer!r}")
        return value[layer]
    return value


def check_spots(mdata, layers=None):
    """Every modality must have the spots of ``mdata.obs`` in the same order."""
    obs_names = pd.Index(mdata.obs_names)
    for layer in _layers(mdata, layers):
        if not pd.Index(mdata[layer].obs_names).equals(obs_names):
            raise ValueError(
                f"modality {layer!r} does not have the spots of mdata.obs in the same order; "
                "INTERLACE layers must share all spots (fill absent features with 0)"
            )
    return obs_names


def spot_sections(mdata, section_key=SECTION_KEY):
    """Section of every spot as strings (one section when ``section_key`` is missing)."""
    if section_key in mdata.obs:
        return mdata.obs[section_key].astype(str).to_numpy()
    return np.full(mdata.n_obs, "section_0")


def spot_coordinates(mdata, spatial_key=SPATIAL_KEY):
    """Spot coordinates from ``mdata.obsm`` or, if absent, from the first modality that has them."""
    if spatial_key in mdata.obsm:
        return np.asarray(mdata.obsm[spatial_key], dtype=np.float64)
    for layer in mdata.mod:
        if spatial_key in mdata[layer].obsm:
            return np.asarray(mdata[layer].obsm[spatial_key], dtype=np.float64)
    raise KeyError(f"no obsm[{spatial_key!r}] in the MuData or its modalities")


def layer_weight(mdata, layer, weight_key=WEIGHT_KEY):
    """Per-spot abundance weight of a layer (1 when ``obs[weight_key]`` is missing)."""
    obs = mdata[layer].obs
    if weight_key in obs:
        return obs[weight_key].astype(float).to_numpy(np.float32)
    return np.ones(mdata.n_obs, dtype=np.float32)


# ====================================================================== associations
def coexpression(X, genes, *, min_cells=3):
    """Pearson correlation between genes over cells (e.g. log-normalised scRNA of one cell type).

    Genes that are constant over the cells are dropped. Returns a genes x genes DataFrame.
    """
    X = X.toarray() if sp.issparse(X) else np.asarray(X)
    X = X.astype(np.float32)
    if X.shape[0] < min_cells:
        raise ValueError(f"only {X.shape[0]} cells; at least {min_cells} are needed")
    var = X.var(axis=0)
    keep = np.isfinite(var) & (var > 0)
    genes = np.asarray(genes).astype(str)[keep]
    corr = np.corrcoef(X[:, keep], rowvar=False).astype(np.float32)
    return pd.DataFrame(corr, index=genes, columns=genes)


def esm_similarity(mod, key="esm_mean_vj"):
    """Pearson correlation of the clonotypes' embeddings (``varm[key]``, e.g. mean ESM embedding of the V and
    J segments) of a receptor modality. Returns a clonotypes x clonotypes DataFrame (NaN set to 0)."""
    S = np.corrcoef(np.asarray(mod.varm[key], dtype=np.float32))
    S = np.nan_to_num(S, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)
    names = np.asarray(mod.var_names).astype(str)
    return pd.DataFrame(S, index=names, columns=names)


def _gene_names(genes):
    """Gene names without allele (``*01``) and duplicate-gene suffix (``IGHV1-69D`` -> ``IGHV1-69``)."""
    genes = pd.Series(genes).astype(str).str.split("*").str[0].str.strip()
    return genes.str.replace(r"D$", "", regex=True).to_numpy()


def _edit_distances(seqs):
    """Levenshtein distance between all pairs of strings (rapidfuzz when installed)."""
    try:
        from rapidfuzz.distance import Levenshtein
        from rapidfuzz.process import cdist
        return cdist(seqs, seqs, scorer=Levenshtein.distance, dtype=np.int32, workers=-1)
    except ImportError:
        n = len(seqs)
        D = np.zeros((n, n), dtype=np.int32)
        for i in range(n):
            a = seqs[i]
            for j in range(i + 1, n):
                b = seqs[j]
                prev = list(range(len(b) + 1))
                for k, ca in enumerate(a, 1):
                    cur = [k]
                    for m, cb in enumerate(b, 1):
                        cur.append(min(prev[m] + 1, cur[m - 1] + 1, prev[m - 1] + (ca != cb)))
                    prev = cur
                D[i, j] = D[j, i] = prev[-1]
        return D


def sequence_similarity(mod, *, v_key="v_hit", j_key="j_hit", cdr3_key="seq", w_v=0.35, w_j=0.15, w_cdr3=0.5,
                        v_family=0.5):
    """Sequence similarity of the clonotypes of a receptor modality (V gene, J gene and CDR3).

    ``w_v * V + w_j * J + w_cdr3 * CDR3`` for every pair of clonotypes:

    - V: 1 for the same V gene, ``v_family`` for different genes of the same V family (``IGHV3-23`` and
      ``IGHV3-74``), else 0; alleles (``*01``) are ignored and duplicate genes (``IGHV1-69D``) count as their
      gene;
    - J: 1 for the same J gene, else 0;
    - CDR3: 1 - Levenshtein distance / length of the longer CDR3 (amino acids of ``var[cdr3_key]``; an
      unknown residue ``<unk>`` counts as a mismatch).

    With the default weights the similarity lies in [0, 1] (1 on the diagonal). Returns a clonotypes x
    clonotypes DataFrame for ``add_association``.
    """
    var = mod.var
    v, j = _gene_names(var[v_key]), _gene_names(var[j_key])
    v_fam = pd.Series(v).str.split("-").str[0].to_numpy()
    V = np.where(v[:, None] == v[None, :], 1.0, np.where(v_fam[:, None] == v_fam[None, :], v_family, 0.0))
    J = (j[:, None] == j[None, :]).astype(np.float64)
    cdr3 = pd.Series(var[cdr3_key]).astype(str).str.replace("<unk>", "X", regex=False).tolist()
    lengths = np.array([len(s) for s in cdr3])
    D = _edit_distances(cdr3)
    CDR3 = 1.0 - D / np.maximum(np.maximum(lengths[:, None], lengths[None, :]), 1)
    S = (w_v * V + w_j * J + w_cdr3 * CDR3).astype(np.float32)
    names = np.asarray(mod.var_names).astype(str)
    return pd.DataFrame(S, index=names, columns=names)


def add_association(mdata, layer, association, *, key=ASSOCIATION_KEY, drop_missing=False):
    """Store a feature x feature association (DataFrame indexed by feature names) as ``varp[key]``.

    The matrix is aligned to ``var_names``. Features without an entry raise an error, or are removed
    from the modality with ``drop_missing=True`` (``mdata.update()`` is called).
    """
    frame = pd.DataFrame(association)
    if not frame.index.equals(frame.columns):
        raise ValueError("association must have the same features as rows and columns")
    frame.index = frame.index.astype(str)
    frame.columns = frame.columns.astype(str)
    var_names = pd.Index(mdata[layer].var_names.astype(str))
    missing = var_names.difference(frame.index)
    if len(missing):
        if not drop_missing:
            raise KeyError(f"{layer}: {len(missing)} features have no association "
                           f"(e.g. {list(missing[:3])}); use drop_missing=True to remove them")
        mdata.mod[layer] = mdata[layer][:, var_names.isin(frame.index)].copy()
        mdata.update()
        var_names = pd.Index(mdata[layer].var_names.astype(str))
    S = frame.loc[var_names, var_names].to_numpy(np.float32)
    mdata[layer].varp[key] = S
    return mdata


# ====================================================================== 1. feature graphs
def association_graph(S, k=60, repair_isolates=True):
    """Feature graph from an association matrix: positive values ranked (ties averaged), mutual
    top-k neighbours kept; with ``repair_isolates`` every feature without an edge is linked to its
    most similar feature."""
    S = np.asarray(S, dtype=np.float32)
    if S.ndim != 2 or S.shape[0] != S.shape[1]:
        raise ValueError("association must be square")
    S = np.nan_to_num(S, nan=0.0, posinf=1.0, neginf=-1.0)
    S = 0.5 * (S + S.T)
    np.fill_diagonal(S, 0.0)
    ranked = positive_tie_aware_ranks(S)
    A = mutual_topk(ranked, k=int(k))
    if repair_isolates:
        A = ensure_min_degree_one(A, ranked)
    return A.astype(np.float32)


def build_adj(mdata, layers=None, *, k=60, repair_isolates=True, key=ASSOCIATION_KEY, key_added=ADJ_KEY):
    """Within-layer feature graph of every layer from ``varp[key]``.

    ``k`` and ``repair_isolates`` are one value or a {layer: value} mapping. Stored as a sparse
    matrix in ``mdata[layer].varp[key_added]``; also returned as {layer: matrix}.
    """
    out = {}
    for layer in _layers(mdata, layers):
        mod = mdata[layer]
        if key not in mod.varp:
            raise KeyError(f"{layer}: no varp[{key!r}]; add the association first (add_association)")
        S = mod.varp[key]
        S = S.toarray() if sp.issparse(S) else np.asarray(S)
        A = association_graph(S, k=_per_layer(k, layer, "k"),
                              repair_isolates=_per_layer(repair_isolates, layer, "repair_isolates"))
        mod.varp[key_added] = sp.csr_matrix(A)
        out[layer] = A
    return out


# ====================================================================== 2. spatial features
def correct_xsp(X, sections, correction="none", covariates=None, eps=1e-8):
    """Per section: ``"zscore"`` z-scores every feature; ``"regress"`` z-scores and regresses the
    covariates (spots x c) out of every feature; ``"spot_center"`` z-scores and subtracts each spot's
    mean over the layer's features. ``"none"`` returns X unchanged."""
    if correction not in XSP_CORRECTIONS:
        raise ValueError(f"correction must be one of {XSP_CORRECTIONS}")
    if correction == "none":
        return X
    X = to_dense_float32(X).astype(np.float64)
    sections = np.asarray(sections).astype(str)
    if correction == "regress":
        if covariates is None:
            raise ValueError("correction='regress' needs covariates")
        covariates = np.asarray(covariates, dtype=np.float64).reshape(len(X), -1)
    out = np.zeros_like(X)
    for section in pd.unique(sections):
        rows = sections == section
        Z = X[rows]
        Z = (Z - Z.mean(0)) / np.maximum(Z.std(0), eps)
        if correction == "spot_center":
            Z = Z - Z.mean(1, keepdims=True)
        elif correction == "regress":
            design = np.column_stack([np.ones(int(rows.sum())), covariates[rows]])
            Z = Z - design @ np.linalg.lstsq(design, Z, rcond=None)[0]
        out[rows] = Z
    return out.astype(np.float32)


def build_xsp(mdata, layers=None, *, source=None, nonnegative=True, correction="none", covariates=None,
              section_key=SECTION_KEY, key_added=XSP_KEY):
    """Spatial feature matrix of every layer: ``X`` (or ``layers[source]``), negative values clipped to
    0 (``nonnegative``), then corrected per section (``correction``, see ``correct_xsp``).

    ``source``, ``nonnegative``, ``correction`` and ``covariates`` are one value or a {layer: value}
    mapping. ``covariates`` are column names of ``mdata.obs`` or an array (spots x c).
    Stored in ``mdata[layer].layers[key_added]``; also returned as {layer: matrix}.
    """
    sections = spot_sections(mdata, section_key)
    out = {}
    for layer in _layers(mdata, layers):
        mod = mdata[layer]
        src = _per_layer(source, layer, "source")
        X = mod.X if src is None else mod.layers[src]
        if _per_layer(nonnegative, layer, "nonnegative"):
            X = to_nonnegative_float32(X)
        cov = _per_layer(covariates, layer, "covariates")
        if cov is not None and not isinstance(cov, np.ndarray):
            cov = mdata.obs[list(cov)].astype(float).to_numpy()
        X = correct_xsp(X, sections, _per_layer(correction, layer, "correction"), cov)
        X = X.astype(np.float32) if sp.issparse(X) else to_dense_float32(X)
        mod.layers[key_added] = X
        out[layer] = X
    return out


# ====================================================================== 3. node features
def node_features(Xsp, n_components=32, random_state=0):
    """Truncated SVD of the features' z-scored spatial profiles (features x components)."""
    X = to_dense_float32(Xsp)
    profiles = zscore_columns(X).T
    dim = min(int(n_components), profiles.shape[0], profiles.shape[1])
    return TruncatedSVD(n_components=dim, random_state=random_state).fit_transform(profiles).astype(np.float32)


def build_xs(mdata, layers=None, *, n_components=32, random_state=0, xsp_key=XSP_KEY, key_added=XS_KEY):
    """Node features of every layer from ``layers[xsp_key]`` (run ``build_xsp`` first).

    Stored in ``mdata[layer].varm[key_added]``; also returned as {layer: matrix}. The model uses the
    smallest number of components over the layers.
    """
    out = {}
    for layer in _layers(mdata, layers):
        mod = mdata[layer]
        if xsp_key not in mod.layers:
            raise KeyError(f"{layer}: no layers[{xsp_key!r}]; run build_xsp first")
        xs = node_features(mod.layers[xsp_key], _per_layer(n_components, layer, "n_components"), random_state)
        mod.varm[key_added] = xs
        out[layer] = xs
    return out


# ====================================================================== 4. cross-layer similarity
def zscore_within_sections(X, sections, eps=1e-8):
    """Column z-score inside each section."""
    X = to_dense_float32(X)
    sections = np.asarray(sections).astype(str)
    out = np.empty_like(X)
    for section in pd.unique(sections):
        rows = sections == section
        block = X[rows]
        out[rows] = (block - block.mean(0, keepdims=True)) / np.maximum(block.std(0, keepdims=True), eps)
    return out


def high_abundance_spots(left_weight, right_weight, sections, keep_q):
    """Spots at / above the ``keep_q`` quantile of both weights, quantiles computed per section."""
    sections = np.asarray(sections).astype(str)
    keep = np.zeros(sections.shape[0], dtype=bool)
    for section in pd.unique(sections):
        index = np.flatnonzero(sections == section)
        section_keep = np.ones(index.size, dtype=bool)
        for weight in (left_weight, right_weight):
            values = np.maximum(np.asarray(weight, dtype=np.float64)[index], 0.0)
            section_keep &= values >= np.quantile(values, float(keep_q))
        keep[index[section_keep]] = True
    if keep.sum() < 3:
        raise ValueError(f"keep_q={keep_q} leaves only {int(keep.sum())} spots")
    return keep


def spot_graph(mdata, *, k=6, max_dist_factor=None, spatial_key=SPATIAL_KEY, section_key=SECTION_KEY):
    """Row-normalised k-NN spot graph inside each section (``pp.section_aware_spatial_knn``)."""
    return section_aware_spatial_knn(spot_coordinates(mdata, spatial_key), spot_sections(mdata, section_key),
                                     k=k, row_norm=True, max_dist_factor=max_dist_factor)


def cross_similarity(X_left, X_right, w_left, w_right, W, sections, *, keep_q=0.5, mode="high_abundance",
                     scope="section"):
    """Signed feature-level similarity of two layers, ``0.5 * (corr(X, W Y) + corr(Y, W X)^T)``.

    ``mode="high_abundance"``: spots in the top ``1 - keep_q`` of both weights, unweighted correlation
    on them with the spot graph restricted to them. With ``scope="section"`` the quantiles and the
    feature z-scores are computed within each section (section offsets do not enter); ``"pooled"``
    treats all spots as one section. ``mode="weighted"``: all spots, weighted by
    ``sqrt(w_left * w_right)``.
    """
    if mode == "weighted":
        pair_weight = np.sqrt(np.maximum(w_left, 0) * np.maximum(w_right, 0) + 1e-12).astype(np.float32)
        return weighted_spatial_cross_similarity(X_left, X_right, W, spot_weights=pair_weight)
    if mode != "high_abundance":
        raise ValueError("mode must be 'high_abundance' or 'weighted'")
    if scope not in {"section", "pooled"}:
        raise ValueError("scope must be 'section' or 'pooled'")
    sections = np.asarray(sections).astype(str) if scope == "section" else np.zeros(len(w_left), dtype=str)
    keep_idx = np.flatnonzero(high_abundance_spots(w_left, w_right, sections, keep_q))
    W_sub = restrict_spatial_graph(W, keep_idx)
    kept = sections[keep_idx]
    left = to_dense_float32(X_left)[keep_idx]
    right = to_dense_float32(X_right)[keep_idx]
    if scope == "section":
        left, right = zscore_within_sections(left, kept), zscore_within_sections(right, kept)
    return weighted_spatial_cross_similarity(left, right, W_sub, spot_weights=None)


def _pair_key(left, right):
    return f"{left}|{right}"


def build_s_sim(mdata, layers=None, *, pairs=None, keep_q=0.5, mode="high_abundance", scope="section",
                k=6, max_dist_factor=None, weight_key=WEIGHT_KEY, xsp_key=XSP_KEY, spatial_key=SPATIAL_KEY,
                section_key=SECTION_KEY, key_added="s_sim"):
    """Signed cross-layer similarity for every layer pair (``cross_similarity``) and the spot graph.

    ``pairs``: list of (layer, layer) to compute; default all pairs of ``layers``. Pairs left out get
    no cross-layer alignment in the model. The spot graph (``spot_graph(k, max_dist_factor)``) is
    stored in ``mdata.obsp["interlace_spot_W"]``; the similarities in
    ``mdata.uns["interlace"][key_added]["<left>|<right>"]`` (left layer = rows). Returns
    {(left, right): matrix}.
    """
    names = _layers(mdata, layers)
    check_spots(mdata, names)
    sections = spot_sections(mdata, section_key)
    W = spot_graph(mdata, k=k, max_dist_factor=max_dist_factor, spatial_key=spatial_key, section_key=section_key)
    mdata.obsp[SPOT_W_KEY] = W
    if pairs is None:
        pairs = [(names[i], names[j]) for i in range(len(names)) for j in range(i + 1, len(names))]
    out = {}
    for left, right in pairs:
        for layer in (left, right):
            if xsp_key not in mdata[layer].layers:
                raise KeyError(f"{layer}: no layers[{xsp_key!r}]; run build_xsp first")
        out[(left, right)] = cross_similarity(
            mdata[left].layers[xsp_key], mdata[right].layers[xsp_key],
            layer_weight(mdata, left, weight_key), layer_weight(mdata, right, weight_key), W, sections,
            keep_q=keep_q, mode=mode, scope=scope)
    store = dict(mdata.uns.get(UNS_KEY, {}))
    store[key_added] = {_pair_key(a, b): S for (a, b), S in out.items()}
    store["s_sim_settings"] = {"keep_q": float(keep_q), "mode": mode, "scope": scope, "k": int(k),
                               "max_dist_factor": -1.0 if max_dist_factor is None else float(max_dist_factor)}
    mdata.uns[UNS_KEY] = store
    return out


# ====================================================================== assemble
def inputs_from_mudata(mdata, layers=None, *, adj_key=ADJ_KEY, xsp_key=XSP_KEY, xs_key=XS_KEY,
                       s_sim_key="s_sim", weight_key=WEIGHT_KEY, section_key=SECTION_KEY):
    """Collect the outputs of the four builders into :class:`interlace.InterlaceInputs`."""
    import torch

    from interlace._utils import to_torch_sparse_float32
    from interlace.data import InterlaceInputs

    names = _layers(mdata, layers)
    check_spots(mdata, names)
    for layer in names:
        mod = mdata[layer]
        for where, key, step in ((mod.varp, adj_key, "build_adj"), (mod.layers, xsp_key, "build_xsp"),
                                 (mod.varm, xs_key, "build_xs")):
            if key not in where:
                raise KeyError(f"{layer}: {key!r} missing; run {step} first")
    if SPOT_W_KEY not in mdata.obsp or s_sim_key not in mdata.uns.get(UNS_KEY, {}):
        raise KeyError("spot graph / s_sim missing; run build_s_sim first")

    stored = mdata.uns[UNS_KEY][s_sim_key]
    n = len(names)
    s_sim = [[None] * n for _ in range(n)]
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            if _pair_key(a, b) in stored:
                S = np.asarray(stored[_pair_key(a, b)], dtype=np.float32)
                s_sim[i][j], s_sim[j][i] = torch.as_tensor(S), torch.as_tensor(S.T.copy())
    x_dim = min(int(mdata[layer].varm[xs_key].shape[1]) for layer in names)
    sections = spot_sections(mdata, section_key)
    codes = pd.Categorical(sections).codes.astype(np.int64)
    Xsp = []
    for layer in names:
        X = mdata[layer].layers[xsp_key]
        Xsp.append(to_torch_sparse_float32(X) if sp.issparse(X) else np.asarray(X, dtype=np.float32))
    return InterlaceInputs(
        adjs=[to_torch_sparse_float32(sp.csr_matrix(mdata[layer].varp[adj_key])) for layer in names],
        xs=[np.asarray(mdata[layer].varm[xs_key][:, :x_dim], dtype=np.float32) for layer in names],
        Xsp=Xsp,
        spot_W=to_torch_sparse_float32(mdata.obsp[SPOT_W_KEY]),
        s_sim=s_sim,
        Xsp_weights=[layer_weight(mdata, layer, weight_key) for layer in names],
        spot_section_ids=[codes.copy() for _ in names],
        group_names=names,
        feature_names=[np.asarray(mdata[layer].var_names).astype(str) for layer in names],
        sample_ids=pd.unique(sections).tolist(),
    )


__all__ = [
    "add_association", "association_graph", "build_adj", "build_s_sim", "build_xs", "build_xsp",
    "check_spots", "coexpression", "esm_similarity", "sequence_similarity", "correct_xsp", "cross_similarity", "high_abundance_spots",
    "inputs_from_mudata", "layer_weight", "node_features", "spot_coordinates", "spot_graph",
    "spot_sections", "zscore_within_sections",
]

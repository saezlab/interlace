"""Immune-receptor (IGH/TRB) similarity graphs from ESM embeddings, V/J genes and CDR3."""

from __future__ import annotations

import numpy as np
import pandas as pd

from interlace.pp.graphs import (
    graph_from_similarity,
)


def subset_anndata_to_obs(chain_adata, target_obs_names, label):
    """Align a receptor AnnData object to target spatial observations."""
    target = pd.Index(np.asarray(target_obs_names).astype(str))
    source = pd.Index(np.asarray(chain_adata.obs_names).astype(str))

    if target.isin(source).all():
        # copy=True is important for recent AnnData versions: without it,
        # DataFrame-valued obsm/varm entries may remain views of the backed
        # parent and later index assignment attempts to copy that parent.
        out = chain_adata[target.tolist(), :].to_memory(copy=True)
        return out

    candidate_cols = ["id", "barcode", "spot", "spot_id", "sample_barcode"]
    for col in candidate_cols:
        if col not in chain_adata.obs:
            continue
        values = pd.Index(np.asarray(chain_adata.obs[col]).astype(str))
        if target.isin(values).all():
            if values.has_duplicates:
                raise ValueError(
                    f"{label}: obs[{col!r}] contains duplicate alignment keys"
                )
            pos = values.get_indexer(target)
            out = chain_adata[pos, :].to_memory(copy=True)
            out.obs_names = target.to_numpy(copy=True)
            return out

    overlap = target.intersection(source)
    raise ValueError(
        f"Cannot align {label}: target={len(target)}, source={len(source)}, "
        f"obs-name overlap={len(overlap)}"
    )


def receptor_graph(
    adata,
    label,
    esm_key="esm_mean_vj",
    graph_k=60,
):
    """Build a receptor sequence-similarity graph from ESM embeddings."""
    if esm_key not in adata.varm:
        raise KeyError(
            f"{label}: missing varm[{esm_key!r}]. "
            "The receptor MuData must contain V/J ESM embeddings."
        )

    embeddings = np.asarray(adata.varm[esm_key], dtype=np.float32)
    if embeddings.shape[0] != adata.n_vars:
        raise ValueError(
            f"{label}: ESM rows={embeddings.shape[0]} "
            f"but n_vars={adata.n_vars}"
        )
    if adata.n_vars < 2:
        raise ValueError(f"{label}: at least two active clones are required")

    similarity = np.corrcoef(embeddings)
    similarity = np.nan_to_num(
        similarity,
        nan=0.0,
        posinf=1.0,
        neginf=-1.0,
    ).astype(np.float32)
    adjacency = graph_from_similarity(
        similarity,
        k=graph_k,
    )
    return {
        "feature_names": np.asarray(adata.var_names).astype(str),
        "sequence_similarity": similarity,
        "adjacency": adjacency.astype(np.float32),
    }


def _levenshtein(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cdr3_identity_matrix(cdr3):
    cdr3 = [str(s) for s in cdr3]
    n = len(cdr3)
    lengths = np.array([len(s) for s in cdr3])
    M = np.eye(n, dtype=np.float32)
    for i in range(n):
        for j in range(i + 1, n):
            d = _levenshtein(cdr3[i], cdr3[j])
            M[i, j] = M[j, i] = 1.0 - d / max(lengths[i], lengths[j], 1)
    return M


def igh_sequence_similarity(v_genes, j_genes, cdr3, families=None, w_v=0.35, w_j=0.15, w_cdr3=0.5,
                            family_similarity=1.5):
    v = pd.Series(v_genes).astype(str).str.split("*").str[0].to_numpy()
    j = pd.Series(j_genes).astype(str).str.split("*").str[0].to_numpy()
    S = (w_v * (v[:, None] == v[None, :]) + w_j * (j[:, None] == j[None, :])
         + w_cdr3 * cdr3_identity_matrix(cdr3)).astype(np.float32)
    if families is not None:
        fam = pd.Series(families)
        known = fam.notna().to_numpy()
        same = (fam.to_numpy()[:, None] == fam.to_numpy()[None, :]) & known[:, None] & known[None, :]
        S[same] = family_similarity
    np.fill_diagonal(S, 0.0)
    return S


def igh_sequence_graph(igh, families=None, graph_k=60, cdr3_col="aaSeqCDR3", **weights):
    """Drop-in replacement for demo_utils.receptor_graph(igh, ...)."""
    var = igh.var
    S = igh_sequence_similarity(var["v_hit"], var["j_hit"], var[cdr3_col], families=families, **weights)
    A = graph_from_similarity(S, k=graph_k)
    return {"feature_names": np.asarray(igh.var_names).astype(str), "sequence_similarity": S,
            "adjacency": np.asarray(A, dtype=np.float32)}


def load_full_families(path, clone_ids):
    """Clonal family ids from the complete (not 1-clone-per-family) family table."""
    full = pd.read_csv(path, sep="\t")
    return full.set_index("clone_id_renamed")["clone_family_id"].reindex(list(clone_ids)).to_numpy()


def esm_vj_balanced_similarity(esm_vj, n_esm=480, w_esm=0.5, families=None, family_similarity=None):
    """Similarity from the ESM-mean + V/J embedding with an explicit weight for each block.

    The stored embedding concatenates an L2-normalised CDR3 ESM-mean block (first n_esm dims) and an L2-normalised
    V/J one-hot block. Pearson correlation of the concatenated vector is dominated by the V/J block. Here:
      ESM block  -> centred and scaled per dimension across clonotypes, then cosine similarity
      V/J block  -> cosine similarity of the one-hot block (1 same V and J, 0.5 one shared, 0 none)
    Each block similarity is standardised over off-diagonal entries, then combined as w_esm * ESM + (1 - w_esm) * VJ.
    Optionally, clonotypes of the same clonal family are set above every other similarity.
    """
    X = np.asarray(esm_vj, dtype=np.float64)
    esm, vj = X[:, :n_esm], X[:, n_esm:]
    Z = (esm - esm.mean(0)) / np.where(esm.std(0) > 0, esm.std(0), 1.0)
    Z /= np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)
    S_esm = Z @ Z.T
    V = vj / np.maximum(np.linalg.norm(vj, axis=1, keepdims=True), 1e-12)
    S_vj = V @ V.T
    iu = np.triu_indices(len(X), 1)
    def standardise(S):
        return (S - S[iu].mean()) / S[iu].std()
    S = w_esm * standardise(S_esm) + (1 - w_esm) * standardise(S_vj)
    if families is not None and family_similarity is not None:
        fam = pd.Series(families)
        known = fam.notna().to_numpy()
        same = (fam.to_numpy()[:, None] == fam.to_numpy()[None, :]) & known[:, None] & known[None, :]
        S[same] = max(family_similarity, S[iu].max() + 1.0)
    np.fill_diagonal(S, 0.0)
    return S.astype(np.float32), S_esm.astype(np.float32), S_vj.astype(np.float32)


def igh_esm_balanced_graph(igh, graph_k=60, esm_key="esm_mean_vj", n_esm=480, w_esm=0.5, families=None,
                           family_similarity=None):
    """Drop-in replacement for demo_utils.receptor_graph(igh, ...) with ESM and V/J weighted explicitly."""
    S, _, _ = esm_vj_balanced_similarity(np.asarray(igh.varm[esm_key]), n_esm=n_esm, w_esm=w_esm, families=families,
                                         family_similarity=family_similarity)
    A = graph_from_similarity(S, k=graph_k)
    return {"feature_names": np.asarray(igh.var_names).astype(str), "sequence_similarity": S,
            "adjacency": np.asarray(A, dtype=np.float32)}


__all__ = [
    "cdr3_identity_matrix",
    "esm_vj_balanced_similarity",
    "igh_esm_balanced_graph",
    "igh_sequence_graph",
    "igh_sequence_similarity",
    "load_full_families",
    "receptor_graph",
    "subset_anndata_to_obs",
]

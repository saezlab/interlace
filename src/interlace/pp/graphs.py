"""Feature-graph construction: rank-based mutual top-k graphs from similarity matrices."""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


def positive_tie_aware_ranks(S):
    """Rank positive similarities over valid unordered feature pairs.

    Only finite entries from the strict upper triangle are ranked. Equal
    similarities receive their average rank, and the result is copied to the
    lower triangle so that the ranked similarity matrix remains symmetric.
    Nonpositive, nonfinite, and diagonal entries receive weight zero.
    """
    S = np.asarray(S, dtype=np.float64)
    if S.ndim != 2 or S.shape[0] != S.shape[1]:
        raise ValueError("Similarity matrix must be square")

    n = S.shape[0]
    upper_row, upper_col = np.triu_indices(n, k=1)
    values = S[upper_row, upper_col]
    valid = np.isfinite(values) & (values > 0.0)
    if not np.any(valid):
        raise ValueError("No positive finite similarity pairs are available")

    # Dividing average ranks by the number of valid pairs maps them to (0, 1]
    # while preserving exact ties and keeping every positive pair positive.
    ranked_values = rankdata(values[valid], method="average") / valid.sum()
    ranked = np.zeros((n, n), dtype=np.float32)
    valid_row = upper_row[valid]
    valid_col = upper_col[valid]
    ranked[valid_row, valid_col] = ranked_values.astype(np.float32)
    ranked[valid_col, valid_row] = ranked_values.astype(np.float32)
    return ranked


def mutual_topk(S, k=60):
    S = np.asarray(S, dtype=np.float32)
    n = S.shape[0]
    if n < 2:
        raise ValueError("At least two features are required to build a graph")
    k = min(int(k), n - 1)
    directed = np.zeros_like(S, dtype=np.float32)
    for i in range(n):
        candidates = np.flatnonzero(S[i] > 0.0)
        if candidates.size == 0:
            continue
        # Stable sorting makes selection at a tied top-k boundary reproducible.
        order = np.argsort(-S[i, candidates], kind="stable")
        selected = candidates[order[:k]]
        directed[i, selected] = S[i, selected]

    # An edge is retained only when each endpoint selects the other.
    A = np.minimum(directed, directed.T)
    np.fill_diagonal(A, 0.0)
    return A


def ensure_min_degree_one(A, S_ref):
    A = np.asarray(A, dtype=np.float32).copy()
    ref = np.asarray(S_ref, dtype=np.float32).copy()
    np.fill_diagonal(A, 0.0)
    np.fill_diagonal(ref, 0.0)
    for i in range(A.shape[0]):
        if np.any(A[i] > 0.0):
            continue
        candidates = np.flatnonzero(ref[i] > 0.0)
        if candidates.size == 0:
            raise ValueError(
                f"Feature {i} has no positive similarity available for "
                "isolated-node backfilling"
            )
        best = np.max(ref[i, candidates])
        # Choose the lowest index deterministically when best scores are tied.
        j = int(candidates[np.flatnonzero(ref[i, candidates] == best)[0]])
        weight = float(ref[i, j])
        A[i, j] = weight
        A[j, i] = max(A[j, i], weight)
    return A


def graph_from_similarity(S, k=60):
    ranked = positive_tie_aware_ranks(S)
    A = mutual_topk(ranked, k=k)
    return ensure_min_degree_one(A, ranked)


__all__ = [
    "ensure_min_degree_one",
    "graph_from_similarity",
    "mutual_topk",
    "positive_tie_aware_ranks",
]

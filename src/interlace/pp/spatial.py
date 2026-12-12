"""Spatial neighbour graphs and weighted spatial-lag cross-layer similarities."""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.neighbors import NearestNeighbors

from interlace._utils import (
    to_dense_float32,
)


def section_aware_spatial_knn(
    coords,
    sections,
    k=6,
    row_norm=True,
    dtype=np.float32,
    max_dist_factor=None,
):
    """Build a block-diagonal spatial graph across tissue sections.

    With max_dist_factor, kNN edges longer than max_dist_factor times the
    section's spot spacing (median nearest-neighbour distance) are dropped,
    so a spot next to a hole or the tissue edge is not linked across it.
    On the Visium hex grid, 1.5 keeps only the first ring (1x spacing; the
    second ring is at sqrt(3)x).
    """
    coords = np.asarray(coords, dtype=np.float64)
    sections = np.asarray(sections).astype(str)
    n = coords.shape[0]
    rows_all = []
    cols_all = []
    data_all = []

    for section in pd.unique(sections):
        index = np.flatnonzero(sections == section)
        if index.size <= 1:
            continue
        n_neighbors = min(int(k), index.size - 1)
        nn = NearestNeighbors(n_neighbors=n_neighbors + 1)
        nn.fit(coords[index])
        distances, local_neighbors = nn.kneighbors(coords[index])
        local_neighbors = local_neighbors[:, 1:]
        rows = np.repeat(index, n_neighbors)
        cols = index[local_neighbors.reshape(-1)]
        if max_dist_factor is not None:
            spacing = np.median(distances[:, 1])
            near = (distances[:, 1:] <= float(max_dist_factor) * spacing).reshape(-1)
            rows, cols = rows[near], cols[near]
        rows_all.append(rows)
        cols_all.append(cols)
        data_all.append(np.ones(rows.shape[0], dtype=dtype))

    if rows_all:
        rows = np.concatenate(rows_all)
        cols = np.concatenate(cols_all)
        values = np.concatenate(data_all)
    else:
        rows = np.array([], dtype=np.int64)
        cols = np.array([], dtype=np.int64)
        values = np.array([], dtype=dtype)

    W = sp.csr_matrix((values, (rows, cols)), shape=(n, n), dtype=dtype)
    W = 0.5 * (W + W.T)
    W.setdiag(0)
    W.eliminate_zeros()

    if row_norm:
        row_sum = np.asarray(W.sum(axis=1)).ravel()
        row_sum[row_sum == 0] = 1.0
        W = sp.diags((1.0 / row_sum).astype(dtype)) @ W
    return W.tocsr()


def zscore_columns(X, eps=1e-8):
    X = to_dense_float32(X)
    mean = X.mean(axis=0, keepdims=True)
    std = np.maximum(X.std(axis=0, ddof=0, keepdims=True), eps)
    return (X - mean) / std


def weighted_corr_matrix(X, Y, weights=None, eps=1e-8):
    """Compute column-wise weighted Pearson correlations between X and Y."""
    X = to_dense_float32(X)
    Y = to_dense_float32(Y)
    if X.ndim != 2 or Y.ndim != 2 or X.shape[0] != Y.shape[0]:
        raise ValueError("X and Y must be 2D arrays with the same row count")

    n_spots = X.shape[0]
    if weights is None:
        weight = np.ones((n_spots, 1), dtype=np.float32)
    else:
        weight = np.asarray(weights, dtype=np.float32).reshape(-1, 1)
        if weight.shape[0] != n_spots:
            raise ValueError("weights must contain one value per spot")
        if not np.all(np.isfinite(weight)) or np.any(weight < 0.0):
            raise ValueError("weights must be finite and nonnegative")

    denominator = float(weight.sum(dtype=np.float64))
    if denominator <= eps:
        raise ValueError("weights must have a positive sum")

    mean_x = (weight * X).sum(axis=0, keepdims=True) / denominator
    mean_y = (weight * Y).sum(axis=0, keepdims=True) / denominator
    centered_x = X - mean_x
    centered_y = Y - mean_y
    std_x = np.sqrt(
        (weight * centered_x * centered_x).sum(axis=0, keepdims=True)
        / denominator
    )
    std_y = np.sqrt(
        (weight * centered_y * centered_y).sum(axis=0, keepdims=True)
        / denominator
    )
    valid_x = std_x > eps
    valid_y = std_y > eps
    standardized_x = np.divide(
        centered_x,
        std_x,
        out=np.zeros_like(centered_x),
        where=valid_x,
    )
    standardized_y = np.divide(
        centered_y,
        std_y,
        out=np.zeros_like(centered_y),
        where=valid_y,
    )
    correlation = (
        standardized_x.T @ (weight * standardized_y) / denominator
    )
    return np.clip(correlation, -1.0, 1.0).astype(np.float32, copy=False)


def weighted_spatial_cross_similarity(
    X_left,
    X_right,
    W,
    spot_weights=None,
    eps=1e-8,
):
    """Symmetric weighted spatial-lag correlation between feature layers."""
    X_left = to_dense_float32(X_left)
    X_right = to_dense_float32(X_right)
    lagged_left = W @ X_left
    lagged_right = W @ X_right

    left_to_right = weighted_corr_matrix(
        X_left,
        lagged_right,
        weights=spot_weights,
        eps=eps,
    )
    right_to_left = weighted_corr_matrix(
        X_right,
        lagged_left,
        weights=spot_weights,
        eps=eps,
    ).T

    return np.asarray(
        0.5 * (left_to_right + right_to_left),
        dtype=np.float32,
    )


def restrict_spatial_graph(W, keep_idx, eps=1e-8):
    """Principal submatrix of a row-normalized spatial graph, re-normalized."""
    W_sub = sp.csr_matrix(W)[keep_idx][:, keep_idx].tolil()
    W_sub.setdiag(0)
    W_sub = W_sub.tocsr()
    row_sum = np.asarray(W_sub.sum(axis=1)).ravel()
    W_sub = sp.diags((1.0 / (row_sum + eps)).astype(np.float32)) @ W_sub
    return W_sub.tocsr()


__all__ = [
    "restrict_spatial_graph",
    "section_aware_spatial_knn",
    "weighted_corr_matrix",
    "weighted_spatial_cross_similarity",
    "zscore_columns",
]

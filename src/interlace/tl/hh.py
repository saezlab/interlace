"""Co-high (HH) spatial association between INTERLACE module profiles, with a spatial-block permutation null.

Moved unchanged from INTERLACE_bc_demo.ipynb (cells 17 and 19) so that notebooks can import it instead of
defining it inline. Main entry point: calculate_mutual_hh_significance."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.cluster import KMeans
import torch

from interlace.tl.association import (
    adjust_assoc_pvals,
)


def _torch_graph_to_scipy(W):
    """Convert prepared torch/scipy graph to scipy CSR."""
    if sp.issparse(W):
        return W.tocsr()

    if not torch.is_tensor(W):
        return sp.csr_matrix(np.asarray(W))

    W = W.detach().cpu()

    if W.layout == torch.strided:
        return sp.csr_matrix(W.numpy())

    W = W.to_sparse_coo().coalesce()

    indices = W.indices().numpy()
    values = W.values().numpy()

    return sp.csr_matrix(
        (
            values,
            (indices[0], indices[1]),
        ),
        shape=tuple(W.shape),
    )


def _weighted_zscore_matrix(
    matrix,
    weights,
    eps=1e-12,
):
    """
    Weighted z-score for an n_spots × n_modules matrix.
    """
    matrix = np.asarray(matrix, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)

    denominator = weights.sum()
    if denominator <= eps:
        raise ValueError("Sum of weights is zero.")

    mean = (
        weights[:, None] * matrix
    ).sum(axis=0) / denominator

    centered = matrix - mean

    variance = (
        weights[:, None] * centered**2
    ).sum(axis=0) / denominator

    sd = np.sqrt(
        np.maximum(variance, eps)
    )

    return centered / sd


def _calculate_hh_matrix(
    X,
    Y,
    WX,
    WY,
    pair_weight,
):
    """
    Calculate symmetric C_HH for all module pairs.

    X  : spots × modules_i
    Y  : spots × modules_j
    WX : spatial lag of X
    WY : spatial lag of Y

    Returns
    -------
    C_HH : modules_i × modules_j
    """
    pair_weight = np.asarray(
        pair_weight,
        dtype=np.float64,
    )

    denominator = pair_weight.sum()
    if denominator <= 0:
        raise ValueError("Sum of pair weights is zero.")

    normalized_weight = (
        pair_weight / denominator
    )

    # Forward: X versus neighboring Y.
    zX = _weighted_zscore_matrix(
        X,
        pair_weight,
    )
    zWY = _weighted_zscore_matrix(
        WY,
        pair_weight,
    )

    # Reverse: Y versus neighboring X.
    zY = _weighted_zscore_matrix(
        Y,
        pair_weight,
    )
    zWX = _weighted_zscore_matrix(
        WX,
        pair_weight,
    )

    # Keep only positive weighted-centered values.
    X_high = np.clip(zX, 0.0, None)
    WY_high = np.clip(zWY, 0.0, None)

    Y_high = np.clip(zY, 0.0, None)
    WX_high = np.clip(zWX, 0.0, None)

    # modules_i × modules_j
    forward_HH = (
        X_high.T
        @ (
            normalized_weight[:, None]
            * WY_high
        )
    )

    # Initially modules_j × modules_i, then transpose.
    reverse_HH = (
        Y_high.T
        @ (
            normalized_weight[:, None]
            * WX_high
        )
    ).T

    return 0.5 * (
        forward_HH + reverse_HH
    )


def _make_spatial_blocks(
    adata_sp,
    section_col="section",
    spatial_key="spatial",
    block_size=50,
    random_state=0,
):
    """
    Split each section into spatially compact blocks.

    During permutation, values are shuffled only within each block.
    This preserves broad tissue gradients better than shuffling an
    entire section.
    """
    sections = (
        adata_sp.obs[section_col]
        .astype(str)
        .to_numpy()
    )

    coordinates = np.asarray(
        adata_sp.obsm[spatial_key],
        dtype=np.float64,
    )

    blocks = []

    for section in np.unique(sections):
        section_indices = np.flatnonzero(
            sections == section
        )

        n_section = section_indices.size

        if block_size is None:
            # Entire section is one permutation block.
            blocks.append(section_indices)
            continue

        n_blocks = max(
            1,
            int(np.ceil(n_section / block_size)),
        )

        if n_blocks == 1:
            blocks.append(section_indices)
            continue

        labels = KMeans(
            n_clusters=n_blocks,
            random_state=random_state,
            n_init=10,
        ).fit_predict(
            coordinates[section_indices]
        )

        for label in range(n_blocks):
            block_indices = section_indices[
                labels == label
            ]

            if block_indices.size > 0:
                blocks.append(block_indices)

    return blocks


def _permutation_index_from_blocks(
    n_spots,
    blocks,
    rng,
):
    """
    Generate a permutation that shuffles spots only within
    their spatial block.
    """
    permutation = np.arange(
        n_spots,
        dtype=int,
    )

    for indices in blocks:
        if indices.size > 1:
            permutation[indices] = (
                rng.permutation(indices)
            )

    return permutation


def calculate_mutual_hh_significance(
    adata_sp,
    obs_ovr_by_ct,
    group_names,
    raw_abundance,
    model,
    spot_W_tensor,
    n_permutations=999,
    block_size=50,
    section_col="section",
    spatial_key="spatial",
    layer_pairs=None,
    fdr_scope="global",
    seed=42,
    verbose=True,
):
    """
    Permutation test for C_HH across all requested module pairs.

    Returns
    -------
    mutual_HH_pvalue
    mutual_HH_fdr
    mutual_HH_excess
    mutual_HH_zscore
    observed_C_HH

    Each output uses the same nested matrix structure as
    mutual_gsea_nes.
    """
    n_layers = len(group_names)
    n_spots = adata_sp.n_obs

    if layer_pairs is None:
        layer_pairs = [
            (i, j)
            for i in range(n_layers)
            for j in range(i + 1, n_layers)
        ]
    else:
        layer_pairs = sorted(
            {
                (
                    min(int(i), int(j)),
                    max(int(i), int(j)),
                )
                for i, j in layer_pairs
                if int(i) != int(j)
            }
        )

    # Same prepared graph used by the model.
    W_torch = model._prepared_spot_graph(
        spot_W_tensor
    )
    W = _torch_graph_to_scipy(
        W_torch
    )

    if W.shape != (n_spots, n_spots):
        raise ValueError(
            f"W shape {W.shape} does not match "
            f"n_spots={n_spots}"
        )

    # Spatially restricted permutation blocks.
    spatial_blocks = _make_spatial_blocks(
        adata_sp=adata_sp,
        section_col=section_col,
        spatial_key=spatial_key,
        block_size=block_size,
        random_state=seed,
    )

    def empty_nested():
        return [
            [None for _ in range(n_layers)]
            for _ in range(n_layers)
        ]

    observed_C_HH = empty_nested()
    mutual_HH_pvalue = empty_nested()
    mutual_HH_excess = empty_nested()
    mutual_HH_zscore = empty_nested()

    # Only upper triangle enters multiple-testing correction.
    pvalue_upper = empty_nested()

    for pair_number, (i, j) in enumerate(
        layer_pairs,
        start=1,
    ):
        group_i = group_names[i]
        group_j = group_names[j]

        keys_i = list(
            obs_ovr_by_ct[group_i]
        )
        keys_j = list(
            obs_ovr_by_ct[group_j]
        )

        X = adata_sp.obs[
            keys_i
        ].to_numpy(dtype=np.float64)

        Y = adata_sp.obs[
            keys_j
        ].to_numpy(dtype=np.float64)

        if not np.all(np.isfinite(X)):
            raise ValueError(
                f"{group_i} OVR contains non-finite values."
            )

        if not np.all(np.isfinite(Y)):
            raise ValueError(
                f"{group_j} OVR contains non-finite values."
            )

        abundance_i = np.clip(
            np.asarray(
                raw_abundance[group_i],
                dtype=np.float64,
            ),
            0.0,
            None,
        )

        abundance_j = np.clip(
            np.asarray(
                raw_abundance[group_j],
                dtype=np.float64,
            ),
            0.0,
            None,
        )

        pair_weight = np.sqrt(
            abundance_i * abundance_j
        )

        if pair_weight.sum() <= 0:
            raise ValueError(
                f"Zero pair weight for "
                f"{group_i} × {group_j}"
            )

        if verbose:
            print(
                f"[{pair_number}/{len(layer_pairs)}] "
                f"{group_i} × {group_j}: "
                f"{X.shape[1]} × {Y.shape[1]}, "
                f"{n_permutations} permutations"
            )

        # Observed spatial lags.
        WX = W @ X
        WY = W @ Y

        observed = _calculate_hh_matrix(
            X=X,
            Y=Y,
            WX=WX,
            WY=WY,
            pair_weight=pair_weight,
        )

        shape = observed.shape

        exceed_count = np.zeros(
            shape,
            dtype=np.int64,
        )

        null_mean = np.zeros(
            shape,
            dtype=np.float64,
        )

        null_M2 = np.zeros(
            shape,
            dtype=np.float64,
        )

        rng = np.random.default_rng(
            seed
            + 100003 * i
            + 1009 * j
        )

        # Keep X and abundance weights fixed.
        # Permute all Y modules together so their within-layer
        # dependence structure is preserved.
        for permutation_number in range(
            1,
            n_permutations + 1,
        ):
            permutation = (
                _permutation_index_from_blocks(
                    n_spots=n_spots,
                    blocks=spatial_blocks,
                    rng=rng,
                )
            )

            Y_permuted = Y[
                permutation,
                :
            ]

            WY_permuted = W @ Y_permuted

            null_HH = _calculate_hh_matrix(
                X=X,
                Y=Y_permuted,
                WX=WX,
                WY=WY_permuted,
                pair_weight=pair_weight,
            )

            exceed_count += (
                null_HH >= observed
            )

            # Online mean and variance.
            delta = null_HH - null_mean

            null_mean += (
                delta / permutation_number
            )

            delta2 = null_HH - null_mean

            null_M2 += delta * delta2

        pvalue = (
            exceed_count + 1.0
        ) / (
            n_permutations + 1.0
        )

        if n_permutations > 1:
            null_variance = (
                null_M2
                / (n_permutations - 1)
            )
            null_sd = np.sqrt(
                np.maximum(
                    null_variance,
                    0.0,
                )
            )
        else:
            null_sd = np.full(
                shape,
                np.nan,
            )

        excess = (
            observed - null_mean
        )

        zscore = np.full(
            shape,
            np.nan,
            dtype=np.float64,
        )

        valid_sd = null_sd > 1e-12

        zscore[valid_sd] = (
            excess[valid_sd]
            / null_sd[valid_sd]
        )

        observed_C_HH[i][j] = observed
        observed_C_HH[j][i] = observed.T

        mutual_HH_pvalue[i][j] = pvalue
        mutual_HH_pvalue[j][i] = pvalue.T

        mutual_HH_excess[i][j] = excess
        mutual_HH_excess[j][i] = excess.T

        mutual_HH_zscore[i][j] = zscore
        mutual_HH_zscore[j][i] = zscore.T

        pvalue_upper[i][j] = pvalue

    # BH correction across unique unordered module pairs.
    mutual_HH_fdr = adjust_assoc_pvals(
        pvalue_upper,
        method="fdr_bh",
        scope=fdr_scope,
    )

    for i, j in layer_pairs:
        if mutual_HH_fdr[i][j] is not None:
            mutual_HH_fdr[j][i] = (
                mutual_HH_fdr[i][j].T
            )

    return (
        mutual_HH_pvalue,
        mutual_HH_fdr,
        mutual_HH_excess,
        mutual_HH_zscore,
        observed_C_HH,
    )


def mask_fdr_by_positive_excess(
    mutual_HH_fdr,
    mutual_HH_excess,
):
    masked_fdr = []

    for fdr_row, excess_row in zip(
        mutual_HH_fdr,
        mutual_HH_excess,
    ):
        masked_row = []

        for fdr, excess in zip(fdr_row, excess_row):
            if fdr is None or excess is None:
                masked_row.append(None)
                continue

            fdr = np.asarray(fdr, dtype=float)
            excess = np.asarray(excess, dtype=float)

            masked = np.where(
                np.isfinite(excess) & (excess > 0),
                fdr,
                1.0,  
            )

            masked_row.append(masked)

        masked_fdr.append(masked_row)

    return masked_fdr


def hh_fdr(mdata, model, result, pairs, *, fdr_scope="per_pair", mask_nonpositive=False, n_permutations=999,
           block_size=50, seed=42, layers=None, section_key="section", spatial_key="spatial",
           spot_graph_key="interlace_spot_W", verbose=False):
    """Co-high (HH) significance of the module pairs of the given layer pairs, from a run's MuData.

    Wraps ``calculate_mutual_hh_significance``: the module OVR profiles of ``result`` (``result.module_ovr``),
    the layer abundance weights (``obs["interlace_weight"]`` of each layer, 1 when missing), the model's spot
    graph (``obsp[spot_graph_key]``) and a spatial-block permutation null (``n_permutations`` permutations,
    blocks of ``block_size`` spots within each section of ``obs[section_key]``).

    mdata
        MuData with the run's inputs (``obs[section_key]``, ``obsm[spatial_key]``, ``obsp[spot_graph_key]``).
    model, result
        The INTERLACE model and its ``predict`` result.
    pairs
        Layer pairs to test, as names: ``[("Plasmablasts", "IGH"), ...]``.
    fdr_scope
        Benjamini-Hochberg within each layer pair (``"per_pair"``) or over all tested pairs (``"global"``).
    mask_nonpositive
        Set the FDR to 1 where the HH excess (observed minus null mean) is not positive.
    layers
        Layer names in the order of ``result``; default ``result.group_names``.

    Returns
    -------
    fdr, excess
        {"A|B": modules of A x modules of B} for every pair (A, B) of ``pairs``.
    """
    import anndata as ad
    import pandas as pd

    from interlace.pp.multilayer import layer_weight

    layers = list(layers if layers is not None else result.group_names)
    index = {g: k for k, g in enumerate(layers)}
    missing = sorted({g for pair in pairs for g in pair} - set(index))
    if missing:
        raise KeyError(f"layers not in the run: {missing}")
    spots = ad.AnnData(obs=pd.DataFrame({section_key: mdata.obs[section_key].astype(str).to_numpy()},
                                        index=mdata.obs_names))
    spots.obsm[spatial_key] = np.asarray(mdata.obsm[spatial_key], dtype=np.float64)
    keys = {}
    for g, ovr in zip(layers, result.module_ovr):
        keys[g] = [f"{g}_ovr_{k}" for k in range(ovr.shape[1])]
        for k, key in enumerate(keys[g]):
            spots.obs[key] = np.asarray(ovr[:, k], dtype=np.float64)
    weights = {g: layer_weight(mdata, g) for g in layers}
    W = mdata.obsp[spot_graph_key]
    W = torch.as_tensor(W.toarray() if sp.issparse(W) else np.asarray(W), dtype=torch.float32).to_sparse()
    index_pairs = [(index[a], index[b]) for a, b in pairs]
    _, fdr, excess, _, _ = calculate_mutual_hh_significance(
        adata_sp=spots, obs_ovr_by_ct=keys, group_names=layers, raw_abundance=weights, model=model,
        spot_W_tensor=W, n_permutations=n_permutations, block_size=block_size, section_col=section_key,
        spatial_key=spatial_key, layer_pairs=index_pairs, fdr_scope=fdr_scope, seed=seed, verbose=verbose)
    out_fdr, out_excess = {}, {}
    for (a, b), (i, j) in zip(pairs, index_pairs):
        e = np.asarray(excess[i][j], dtype=np.float64)
        f = np.asarray(fdr[i][j], dtype=np.float64)
        if mask_nonpositive:
            f = np.where(np.isfinite(e) & (e > 0), f, 1.0)
        out_fdr[f"{a}|{b}"] = f
        out_excess[f"{a}|{b}"] = e
    return out_fdr, out_excess


__all__ = [
    "calculate_mutual_hh_significance",
    "hh_fdr",
    "mask_fdr_by_positive_excess",
]

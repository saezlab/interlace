"""Cross-layer module association statistics (GSEA, co-occurrence, Pearson) and FDR."""

from __future__ import annotations

import numpy as np

from interlace._utils import (
    to_numpy,
)


def _intersection_keep_from_weights(
    weight_left=None,
    weight_right=None,
    quantile=0.1,
    eps=1e-8,
):
    """Keep spots passing the abundance cutoff in both nonconstant layers."""
    if quantile is None:
        return None

    masks = []
    n_spots = None
    for weight in (weight_left, weight_right):
        if weight is None:
            continue
        weight = np.clip(
            np.asarray(to_numpy(weight), dtype=np.float32).ravel(),
            0.0,
            None,
        )
        n_spots = weight.size if n_spots is None else n_spots
        if np.nanstd(weight) <= eps:
            continue
        masks.append(weight >= np.quantile(weight, quantile))

    if n_spots is None:
        return None
    if not masks:
        return np.ones(n_spots, dtype=bool)
    keep = masks[0].copy()
    for mask in masks[1:]:
        keep &= mask
    return keep


def _combined_spot_weight(weight_left=None, weight_right=None):
    """Combine two abundance vectors when GSEA uses all spots."""
    if weight_left is None and weight_right is None:
        return None
    if weight_left is None:
        return np.clip(to_numpy(weight_right).ravel(), 0.0, None)
    if weight_right is None:
        return np.clip(to_numpy(weight_left).ravel(), 0.0, None)
    left = np.clip(to_numpy(weight_left).ravel(), 0.0, None)
    right = np.clip(to_numpy(weight_right).ravel(), 0.0, None)
    return np.sqrt(left * right)


def _prepare_layer_profiles(module_ovr, xsp_weights=None, pairs=None):
    """Convert per-layer profiles/weights to NumPy and default to all ordered layer pairs."""
    profiles = [
        None if value is None else np.asarray(to_numpy(value), dtype=np.float32)
        for value in module_ovr
    ]
    n_layers = len(profiles)
    weights = (
        [None] * n_layers
        if xsp_weights is None
        else [None if value is None else to_numpy(value) for value in xsp_weights]
    )
    if pairs is None:
        pairs = [
            (source, target)
            for source in range(n_layers)
            for target in range(n_layers)
            if source != target
        ]
    return profiles, weights, pairs


def _empty_layer_pair_outputs(n_layers, n_outputs):
    """``n_outputs`` nested ``n_layers x n_layers`` lists filled with ``None``."""
    return [
        [[None for _ in range(n_layers)] for _ in range(n_layers)]
        for _ in range(n_outputs)
    ]


def _iter_layer_pairs(profiles, weights, pairs, quantile, eps=1e-8, skip=None):
    """Yield ``(source, target, source_matrix, target_matrix, keep)`` per layer pair.

    Pairs with a missing layer, ``source == target`` or ``skip(source, target)``
    are passed over. ``keep`` is the boolean spot mask from
    :func:`_intersection_keep_from_weights` (all spots if no cutoff applies).
    """
    for source, target in pairs:
        if source == target:
            continue
        if skip is not None and skip(source, target):
            continue
        source_matrix = profiles[source]
        target_matrix = profiles[target]
        if source_matrix is None or target_matrix is None:
            continue
        if source_matrix.shape[0] != target_matrix.shape[0]:
            raise ValueError(
                f"Layer pair ({source}, {target}) has unequal spot counts"
            )
        keep = _intersection_keep_from_weights(
            weights[source],
            weights[target],
            quantile=quantile,
            eps=eps,
        )
        if keep is None:
            keep = np.ones(source_matrix.shape[0], dtype=bool)
        yield source, target, source_matrix, target_matrix, keep


def _module_pair_matrices(source_matrix, target_matrix, n_outputs, statistic):
    """Evaluate ``statistic(source_module, target_module)`` for every module pair.

    ``statistic`` returns at least ``n_outputs`` numbers; they are written to
    ``n_outputs`` NaN-initialised ``(source modules x target modules)`` matrices.
    """
    shape = (source_matrix.shape[1], target_matrix.shape[1])
    matrices = [np.full(shape, np.nan, dtype=float) for _ in range(n_outputs)]
    for source_module in range(shape[0]):
        for target_module in range(shape[1]):
            result = statistic(source_module, target_module)
            for matrix, value in zip(matrices, result):
                matrix[source_module, target_module] = value
    return matrices


def _gsea_from_vectors(
    source_profile,
    target_profile,
    keep=None,
    spot_weight=None,
    source_high_rule="quantile",
    source_quantile=0.8,
    rank_weight=1.0,
    n_perm=500,
    seed=0,
    eps=1e-12,
):
    """Compute one directional enrichment score, NES and permutation p-value."""
    rng = np.random.default_rng(seed)
    source = np.asarray(source_profile, dtype=float).ravel()
    target = np.asarray(target_profile, dtype=float).ravel()
    valid = np.isfinite(source) & np.isfinite(target)
    if spot_weight is not None:
        spot_weight = np.asarray(spot_weight, dtype=float).ravel()
        valid &= np.isfinite(spot_weight)
    if keep is not None:
        valid &= np.asarray(keep, dtype=bool).ravel()

    source = source[valid]
    target = target[valid]
    if spot_weight is None:
        spot_weight = np.ones(source.size, dtype=float)
    else:
        spot_weight = np.clip(spot_weight[valid], 0.0, None)
    if source.size < 5:
        return np.nan, np.nan, np.nan, source.size, 0

    if source_high_rule == "gt0":
        hits = source > 0
    elif source_high_rule == "quantile":
        hits = source >= np.quantile(source, source_quantile)
    elif source_high_rule == "quantile_gt0":
        cutoff = np.quantile(source, source_quantile)
        hits = (source > 0) & (source >= cutoff)

    else:
        raise ValueError(
            "source_high_rule must be 'gt0', 'quantile', or 'quantile_gt0'"
        )

    n_hits = int(hits.sum())
    if n_hits == 0 or n_hits == hits.size:
        return np.nan, np.nan, np.nan, source.size, n_hits

    order = np.argsort(-target)
    target = target[order]
    hits = hits[order]
    spot_weight = spot_weight[order]
    target_rank_weight = np.abs(target) ** float(rank_weight)

    def enrichment_score(hit_mask):
        hit_mask = np.asarray(hit_mask, dtype=bool)
        hit_weight = hit_mask * target_rank_weight * spot_weight
        hit_sum = hit_weight.sum()
        if hit_sum <= eps:
            hit_weight = hit_mask * spot_weight
            hit_sum = hit_weight.sum()
        if hit_sum <= eps:
            p_hit = hit_mask.astype(float) / max(hit_mask.sum(), 1)
        else:
            p_hit = hit_weight / hit_sum

        miss_weight = (~hit_mask) * spot_weight
        miss_sum = miss_weight.sum()
        if miss_sum <= eps:
            p_miss = (~hit_mask).astype(float) / max((~hit_mask).sum(), 1)
        else:
            p_miss = miss_weight / miss_sum
        return float(np.cumsum(p_hit - p_miss).max())

    observed = enrichment_score(hits)
    null = np.asarray(
        [enrichment_score(rng.permutation(hits)) for _ in range(n_perm)],
        dtype=float,
    )
    p_value = (np.sum(null >= observed) + 1) / (n_perm + 1)
    positive_null = null[null > 0]
    nes = (
        np.nan
        if positive_null.size == 0
        else observed / (positive_null.mean() + eps)
    )
    return observed, float(nes), float(p_value), source.size, n_hits


def gsea_assoc_matrices(
    module_ovr,
    xsp_weights=None,
    pairs=None,
    abundance_quantile=0.1,
    source_high_rule="quantile",
    source_quantile=0.8,
    rank_weight=1.0,
    n_perm=500,
    seed=0,
    eps=1e-8,
):
    """Compute directional module GSEA matrices for selected layer pairs."""
    profiles, weights, pairs = _prepare_layer_profiles(
        module_ovr, xsp_weights, pairs
    )
    outputs = _empty_layer_pair_outputs(len(profiles), 5)
    for source, target, source_matrix, target_matrix, keep in _iter_layer_pairs(
        profiles, weights, pairs, abundance_quantile, eps
    ):
        spot_weight = None
        if abundance_quantile is None:
            spot_weight = _combined_spot_weight(
                weights[source],
                weights[target],
            )

        def statistic(source_module, target_module):
            return _gsea_from_vectors(
                source_matrix[:, source_module],
                target_matrix[:, target_module],
                keep=keep,
                spot_weight=spot_weight,
                source_high_rule=source_high_rule,
                source_quantile=source_quantile,
                rank_weight=rank_weight,
                n_perm=n_perm,
                seed=(
                    seed
                    + 100000 * source
                    + 1000 * target
                    + 10 * source_module
                    + target_module
                ),
            )

        matrices = _module_pair_matrices(
            source_matrix, target_matrix, 5, statistic
        )
        for output, matrix in zip(outputs, matrices):
            output[source][target] = matrix
    es_all, nes_all, pvalue_all, nspot_all, nhit_all = outputs
    return es_all, nes_all, pvalue_all, nspot_all, nhit_all


def _cooccurrence_from_vectors(
    source_profile,
    target_profile,
    keep=None,
    source_high_rule="gt0",
    source_quantile=0.8,
    target_high_rule="gt0",
    target_quantile=0.8,
    min_n=5,
    alternative="greater",
):
    """Fisher's exact test for presence/absence co-occurrence.

    Built for sparse, zero-inflated module profiles (e.g. BCR/TCR
    clone-abundance modules) where a ranked/quantile test like
    ``_gsea_from_vectors`` is unstable: a large tied mass at zero makes
    both the "top-quantile" cutoff and the permutation null unreliable.
    Here both profiles are collapsed to a binary "is this module active at
    this spot" indicator and tested with a classic 2x2 contingency table.
    The test is symmetric in source/target -- there is no forward/reverse
    direction to reconcile downstream, unlike GSEA.

    ``source_high_rule``/``target_high_rule``:
        "gt0": hit = value > 0. Matches the "trust presence, not the exact
        magnitude" reading of sparse count-like data.
        "quantile": hit = value >= quantile(value, *_quantile).

    ``alternative`` (passed straight to ``scipy.stats.fisher_exact``):
        "greater" (default): only tests for co-occurrence (odds ratio > 1
        -- source and target present together more than chance). A pair
        that is strongly *mutually exclusive* gets p close to 1 no matter
        how extreme, so it can never come out "significant" -- there is
        nothing to filter out downstream. "two-sided" also flags strong
        mutual exclusivity as significant (in the opposite direction from
        co-occurrence); "less" tests exclusively for mutual exclusivity.

    Returns ``(log_odds_ratio, odds_ratio, p_value, n_valid_spots,
    n_cooccurring)``; all but the spot count are NaN when either side has
    no variation or there are fewer than ``min_n`` valid spots.
    """
    from scipy.stats import fisher_exact

    source = np.asarray(source_profile, dtype=float).ravel()
    target = np.asarray(target_profile, dtype=float).ravel()
    valid = np.isfinite(source) & np.isfinite(target)
    if keep is not None:
        valid &= np.asarray(keep, dtype=bool).ravel()

    source = source[valid]
    target = target[valid]
    n_valid = source.size
    if n_valid < min_n:
        return np.nan, np.nan, np.nan, n_valid, 0

    def _hits(values, rule, quantile):
        if rule == "gt0":
            return values > 0
        if rule == "quantile":
            return values >= np.quantile(values, quantile)
        raise ValueError("rule must be 'gt0' or 'quantile'")

    source_hit = _hits(source, source_high_rule, source_quantile)
    target_hit = _hits(target, target_high_rule, target_quantile)

    n_source_hit = int(source_hit.sum())
    n_target_hit = int(target_hit.sum())
    if (
        n_source_hit == 0
        or n_source_hit == n_valid
        or n_target_hit == 0
        or n_target_hit == n_valid
    ):
        return np.nan, np.nan, np.nan, n_valid, 0

    both = int((source_hit & target_hit).sum())
    source_only = n_source_hit - both
    target_only = n_target_hit - both
    neither = n_valid - both - source_only - target_only

    table = [[both, source_only], [target_only, neither]]
    odds_ratio, p_value = fisher_exact(table, alternative=alternative)
    log_odds_ratio = float(
        np.log(
            (both + 0.5) * (neither + 0.5)
            / ((source_only + 0.5) * (target_only + 0.5))
        )
    )

    return log_odds_ratio, float(odds_ratio), float(p_value), n_valid, both


def cooccurrence_assoc_matrices(
    module_ovr,
    xsp_weights=None,
    pairs=None,
    abundance_quantile=0.1,
    source_high_rule="gt0",
    source_quantile=0.8,
    target_high_rule="gt0",
    target_quantile=0.8,
    min_n=5,
    alternative="greater",
    eps=1e-8,
):
    """Directional-call, symmetric-valued module co-occurrence matrices.

    Drop-in sibling of ``gsea_assoc_matrices`` for sparse/zero-inflated
    layers (IGH/TRB clone-abundance modules): instead of a ranked
    permutation-GSEA test, both profiles are thresholded to a binary
    "present at this spot" indicator and tested with Fisher's exact test
    on the resulting 2x2 table (see ``_cooccurrence_from_vectors``).
    Because the test does not rank one side against the other,
    ``result[i][j][a, b] == result[j][i][b, a]`` by construction -- each
    unordered layer pair is computed once and mirrored (the one-sided
    p-value survives the transpose used to mirror, since odds ratio is
    invariant under transposing a 2x2 table) -- so there is no
    forward/reverse asymmetry (and no ``max(p_forward, p_reverse)``
    reconciliation) to do downstream.

    ``alternative="greater"`` (the default, forwarded to
    ``_cooccurrence_from_vectors``) means only positive co-occurrence can
    ever be significant -- a mutually-exclusive pair, however extreme,
    gets p close to 1 and will never pass an FDR cutoff. Pass
    ``"two-sided"`` to flag strong mutual exclusivity too.

    Returns ``(log_odds_ratio, odds_ratio, pvalue, nspot, ncooccur)``,
    each an ``n_layers x n_layers`` nested list of ``(modules_i x
    modules_j)`` matrices -- the same shape convention as
    ``gsea_assoc_matrices`` output, so this can be passed straight into
    ``adjust_assoc_pvals`` (and, if you still want a combined view
    alongside GSEA results, ``make_mutual_gsea_matrices`` -- the
    max(p, p) it computes is a harmless no-op here since both directions
    already agree).
    """
    profiles, weights, pairs = _prepare_layer_profiles(
        module_ovr, xsp_weights, pairs
    )
    outputs = _empty_layer_pair_outputs(len(profiles), 5)
    pvalue_all = outputs[2]

    def mirror_if_computed(source, target):
        # Unordered pair already computed the other way -- the test is
        # symmetric, so mirror instead of recomputing.
        if pvalue_all[target][source] is None:
            return False
        for output in outputs:
            output[source][target] = output[target][source].T
        return True

    for source, target, source_matrix, target_matrix, keep in _iter_layer_pairs(
        profiles,
        weights,
        pairs,
        abundance_quantile,
        eps,
        skip=mirror_if_computed,
    ):

        def statistic(source_module, target_module):
            return _cooccurrence_from_vectors(
                source_matrix[:, source_module],
                target_matrix[:, target_module],
                keep=keep,
                source_high_rule=source_high_rule,
                source_quantile=source_quantile,
                target_high_rule=target_high_rule,
                target_quantile=target_quantile,
                min_n=min_n,
                alternative=alternative,
            )

        matrices = _module_pair_matrices(
            source_matrix, target_matrix, 5, statistic
        )
        for output, matrix in zip(outputs, matrices):
            output[source][target] = matrix
    log_odds_all, odds_all, pvalue_all, nspot_all, ncooccur_all = outputs
    return log_odds_all, odds_all, pvalue_all, nspot_all, ncooccur_all


def adjust_gsea_pvals(gsea_pvalue, method="fdr_bh", scope="global"):
    """Apply multiple-testing correction to directional GSEA p-values."""
    from statsmodels.stats.multitest import multipletests

    n_layers = len(gsea_pvalue)
    adjusted = [
        [None for _ in range(n_layers)]
        for _ in range(n_layers)
    ]
    if scope == "per_pair":
        for source in range(n_layers):
            for target in range(n_layers):
                pvalue = gsea_pvalue[source][target]
                if pvalue is None:
                    continue
                pvalue = np.asarray(pvalue, dtype=float)
                fdr = np.full(pvalue.shape, np.nan, dtype=float)
                valid = np.isfinite(pvalue)
                if valid.any():
                    fdr[valid] = multipletests(
                        pvalue[valid], method=method
                    )[1]
                adjusted[source][target] = fdr
        return adjusted
    if scope != "global":
        raise ValueError("scope must be 'per_pair' or 'global'")

    values = []
    locations = []
    for source in range(n_layers):
        for target in range(n_layers):
            pvalue = gsea_pvalue[source][target]
            if pvalue is None:
                continue
            pvalue = np.asarray(pvalue, dtype=float)
            adjusted[source][target] = np.full(
                pvalue.shape, np.nan, dtype=float
            )
            rows, columns = np.where(np.isfinite(pvalue))
            values.extend(pvalue[rows, columns].tolist())
            locations.extend(
                (source, target, row, column)
                for row, column in zip(rows, columns)
            )
    if values:
        fdr_values = multipletests(
            np.asarray(values), method=method
        )[1]
        for fdr, location in zip(fdr_values, locations):
            source, target, row, column = location
            adjusted[source][target][row, column] = fdr
    return adjusted


def _pearson_from_vectors(x, y, keep=None, min_n=5, eps=1e-12):
    """Compute Pearson r, a two-sided p-value, and the valid spot count."""
    from scipy.stats import pearsonr

    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    valid = np.isfinite(x) & np.isfinite(y)
    if keep is not None:
        valid &= np.asarray(keep, dtype=bool).ravel()
    x = x[valid]
    y = y[valid]
    n_spots = x.size
    if n_spots < int(min_n):
        return np.nan, np.nan, n_spots
    if np.nanstd(x) <= eps or np.nanstd(y) <= eps:
        return np.nan, np.nan, n_spots
    correlation, p_value = pearsonr(x, y)
    return float(correlation), float(p_value), n_spots


def pearson_assoc_matrices(
    module_ovr,
    xsp_weights=None,
    thr=0.7,
    min_n=5,
    eps=1e-8,
):
    """Compute cross-layer Pearson r, two-sided p-value and spot-count matrices."""
    profiles, weights, pairs = _prepare_layer_profiles(module_ovr, xsp_weights)
    outputs = _empty_layer_pair_outputs(len(profiles), 3)
    for source, target, source_matrix, target_matrix, keep in _iter_layer_pairs(
        profiles, weights, pairs, thr, eps
    ):

        def statistic(source_module, target_module):
            return _pearson_from_vectors(
                source_matrix[:, source_module],
                target_matrix[:, target_module],
                keep=keep,
                min_n=min_n,
                eps=eps,
            )

        matrices = _module_pair_matrices(
            source_matrix, target_matrix, 3, statistic
        )
        for output, matrix in zip(outputs, matrices):
            output[source][target] = matrix
    correlations, pvalues, nspots = outputs
    return correlations, pvalues, nspots


def adjust_assoc_pvals(pvalues, method="fdr_bh", scope="global"):
    """Generic multiple-testing correction for list-of-list p-value matrices."""
    return adjust_gsea_pvals(pvalues, method=method, scope=scope)


__all__ = [
    "adjust_assoc_pvals",
    "adjust_gsea_pvals",
    "cooccurrence_assoc_matrices",
    "gsea_assoc_matrices",
    "pearson_assoc_matrices",
]

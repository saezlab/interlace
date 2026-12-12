"""Module-level summaries: labels, graph density/cohesion, ranking, cliques, spatial profiles."""

from __future__ import annotations

from itertools import combinations
import re
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from interlace._utils import (
    to_numpy,
)
from interlace.tl.association import (
    _pearson_from_vectors,
)


def qs_to_labels(qs):
    """Convert soft module assignments into hard module labels."""
    return [
        to_numpy(q).argmax(axis=1).astype(int)
        for q in qs
    ]


def cluster_graph_density(adjacency, labels, include_self=False):
    """Compute binary density and mean edge weight within every module."""
    adjacency = np.asarray(to_numpy(adjacency), dtype=float)
    labels = np.asarray(labels, dtype=int)
    rows = []

    for module in np.unique(labels):
        indices = np.where(labels == module)[0]
        block = adjacency[np.ix_(indices, indices)].copy()
        if not include_self:
            np.fill_diagonal(block, 0)

        n_features = indices.size
        if n_features <= 1:
            density = np.nan
            mean_weight = np.nan
            n_edges = 0
        else:
            denominator = (
                n_features * n_features
                if include_self
                else n_features * (n_features - 1)
            )
            n_edges = int((block > 0).sum())
            density = n_edges / denominator
            mean_weight = float(block.sum() / denominator)

        rows.append(
            {
                "cluster": int(module),
                "n": int(n_features),
                "within_density": density,
                "within_mean_weight": mean_weight,
                "within_edges": n_edges,
            }
        )
    return pd.DataFrame(rows)


def module_graph_cohesion(
    adjacencies,
    qs,
    group_names=None,
    eps=1e-12,
):
    """Compute module-level retention of positive within-layer edge mass.

    For soft membership vector ``q_k`` and the positive, off-diagonal part
    ``A+`` of a layer graph, cohesion is

    ``q_k.T @ A+ @ q_k / (q_k.T @ A+ @ 1)``.

    The score lies in ``[0, 1]`` when memberships are row-normalized. A high
    value means that graph edge mass incident on a module is mostly retained
    within that module. ``hard_graph_cohesion`` reports the same quantity
    after taking the argmax module label.
    """
    if len(adjacencies) != len(qs):
        raise ValueError("adjacencies and qs must have the same length")
    n_layers = len(qs)
    if group_names is None:
        group_names = [f"layer_{index}" for index in range(n_layers)]
    if len(group_names) != n_layers:
        raise ValueError("group_names must have one entry per layer")

    rows = []
    for layer_index, (adjacency, q_value) in enumerate(
        zip(adjacencies, qs)
    ):
        q = np.asarray(to_numpy(q_value), dtype=float)
        if q.ndim != 2:
            raise ValueError(
                f"qs[{layer_index}] must be a two-dimensional matrix"
            )
        if not np.isfinite(q).all():
            raise ValueError(f"qs[{layer_index}] contains non-finite values")
        q = np.clip(q, 0.0, None)
        row_sum = q.sum(axis=1, keepdims=True)
        if np.any(row_sum <= eps):
            raise ValueError(
                f"qs[{layer_index}] contains a row with zero membership"
            )
        q = q / row_sum

        if torch.is_tensor(adjacency) and adjacency.layout != torch.strided:
            sparse_adjacency = (
                adjacency.detach().cpu().to_sparse_coo().coalesce()
            )
            indices = sparse_adjacency.indices().numpy()
            values = sparse_adjacency.values().numpy().astype(float)
            positive = (values > 0) & (indices[0] != indices[1])
            graph = sp.csr_matrix(
                (
                    values[positive],
                    (indices[0, positive], indices[1, positive]),
                ),
                shape=tuple(sparse_adjacency.shape),
            )
        elif sp.issparse(adjacency):
            graph = adjacency.tocsr(copy=True).astype(float)
            graph.setdiag(0.0)
            graph.data[graph.data <= 0] = 0.0
            graph.eliminate_zeros()
        else:
            graph = np.asarray(to_numpy(adjacency), dtype=float).copy()
            if graph.ndim != 2 or graph.shape[0] != graph.shape[1]:
                raise ValueError(
                    f"adjacencies[{layer_index}] must be square"
                )
            graph[~np.isfinite(graph)] = 0.0
            graph[graph <= 0] = 0.0
            np.fill_diagonal(graph, 0.0)

        if graph.shape[0] != q.shape[0]:
            raise ValueError(
                f"adjacencies[{layer_index}] and qs[{layer_index}] "
                "have incompatible feature counts"
            )

        degree = np.asarray(graph.sum(axis=1)).reshape(-1)
        graph_q = np.asarray(graph @ q)
        soft_numerator = (q * graph_q).sum(axis=0)
        soft_denominator = (q * degree[:, None]).sum(axis=0)
        soft_cohesion = np.divide(
            soft_numerator,
            soft_denominator,
            out=np.full(q.shape[1], np.nan, dtype=float),
            where=soft_denominator > eps,
        )

        labels = q.argmax(axis=1)
        for module in range(q.shape[1]):
            hard_membership = (labels == module).astype(float)
            hard_denominator = float(hard_membership @ degree)
            if hard_denominator > eps:
                hard_numerator = float(
                    hard_membership @ (graph @ hard_membership)
                )
                hard_cohesion = hard_numerator / hard_denominator
            else:
                hard_cohesion = np.nan
            hard_mask = labels == module
            confidence = (
                float(q[hard_mask, module].mean())
                if hard_mask.any()
                else np.nan
            )
            rows.append(
                {
                    "layer_index": int(layer_index),
                    "layer": str(group_names[layer_index]),
                    "module": int(module),
                    "n_features": int(hard_mask.sum()),
                    "effective_size": float(q[:, module].sum()),
                    "assignment_confidence": confidence,
                    "graph_cohesion": float(soft_cohesion[module]),
                    "hard_graph_cohesion": float(hard_cohesion),
                    "incident_positive_weight": float(
                        soft_denominator[module]
                    ),
                }
            )

    result = pd.DataFrame(rows)
    result["cohesion_percentile"] = result.groupby(
        "layer_index"
    )["graph_cohesion"].rank(method="average", pct=True)
    return result


def _row_concentration(row, method="entropy", eps=1e-12):
    """How concentrated one row-normalized coupling row is on a single value.

    ``"margin"``: top1 - top2. ``"top1_share"``: top1 alone. ``"entropy"``
    (default): 1 - normalized Shannon entropy, matching the confidence
    convention already used by ``cluster_align._entropy_confidence``; unlike
    a raw margin it stays comparable across rows of different length (i.e.
    target layers with different cluster counts). Returns NaN for an
    all-zero row.
    """
    row = np.clip(np.asarray(row, dtype=float), 0.0, None)
    total = row.sum()
    if total <= eps:
        return np.nan
    normalized = row / total
    if method == "margin":
        sorted_vals = np.sort(normalized)[::-1]
        top2 = sorted_vals[1] if sorted_vals.size > 1 else 0.0
        return float(sorted_vals[0] - top2)
    if method == "top1_share":
        return float(normalized.max())
    if method == "entropy":
        n_candidates = normalized.size
        entropy = -(normalized * np.log(normalized + eps)).sum()
        max_entropy = float(np.log(max(n_candidates, 2)))
        return float(np.clip(1.0 - entropy / max_entropy, 0.0, 1.0))
    raise ValueError(
        "method must be 'margin', 'top1_share', or 'entropy'"
    )


def _row_best_match(row, method="entropy", eps=1e-12):
    """``_row_concentration`` plus which column (target cluster) is the
    argmax of the row, and that column's raw share of the row's total mass.

    Returns ``(score, best_index, top1_share)``; all three are NaN/None for
    an all-zero row.
    """
    row = np.clip(np.asarray(row, dtype=float), 0.0, None)
    total = row.sum()
    if total <= eps:
        return np.nan, None, np.nan
    normalized = row / total
    best_index = int(np.argmax(normalized))
    top1_share = float(normalized[best_index])
    score = _row_concentration(row, method=method, eps=eps)
    return score, best_index, top1_share


def rank_clusters_by_quality(
    adjacencies,
    qs,
    ot_coupling,
    group_names=None,
    cross_layer_method="entropy",
    mutual_gsea_fdr=None,
    max_fdr=0.05,
    eps=1e-12,
):
    """Rank every (layer, cluster) so the top row is the one worth checking
    first: cleanly self-contained on its own graph *and* unambiguous in its
    cross-layer correspondence, instead of having to eyeball every cluster.

    Signal 1 (within-layer quality): ``hard_graph_cohesion`` from
    ``module_graph_cohesion`` -- the fraction of a cluster's incident graph
    edge weight that stays inside the cluster (its own graph's "same-module
    neighbor fraction").

    Signal 2 (cross-layer uniqueness): for cluster c in layer i, and every
    other layer j with a coupling row ``ot_coupling[i][j][c, :]``, how
    concentrated that (row-normalized) row is on a single target cluster,
    via ``cross_layer_method`` (see ``_row_concentration``). When a cluster
    has a coupling row against several other layers, the *best* (maximum)
    concentration across those layers is kept -- this asks "is cluster c
    unique with at least one other layer", not "unique with every other
    layer". The identity of that best match is reported alongside the score
    in ``unique_with_layer`` / ``unique_with_cluster`` / ``unique_with_top1_share``.

If ``mutual_gsea_fdr`` is supplied (same ``[i][j]`` nested-matrix convention
    as ``ot_coupling``), the best match is still found by coupling
    concentration alone -- FDR plays no part in the search -- and only
    *afterwards* is that single result checked: if its mutual GSEA FDR is
    not below ``max_fdr`` (or no FDR matrix is available for that layer
    pair), the match is discarded and this row gets no cross-layer match at
    all (the same as if no coupling row had existed). Unlike masking
    candidates before the search, this never substitutes a second-best
    candidate -- it only ever computes the single best-by-coupling match,
    then keeps or drops it. Leave ``mutual_gsea_fdr=None`` (the default) to
    keep the old behavior of never checking FDR at all.

    Signal 3 (partner quality): ``hard_graph_cohesion`` of that same best
    match, reported as ``unique_with_hard_graph_cohesion``. Signal 1 only
    speaks to cluster c's own self-containment; without this, a cluster
    could rank near the top purely by being unambiguously coupled to a
    partner that is itself a poorly self-contained, low-quality cluster.

    Each signal is independently min-max normalized to ``[0, 1]`` across
    every valid (layer, cluster) row, then combined by elementwise minimum
    (an AND, not a sum): a row only ranks near the top when all three are
    good, so a cluster that is very unique cross-layer but poorly
    self-contained -- or whose best match is unique but itself junk --
    cannot coast to the top on the other signals alone. If all finite values
    of one signal are equal, they are assigned 1.0 so that a non-informative
    constant signal does not force every combined score to zero.

    Returns a DataFrame sorted by ``combined_score`` descending, with a
    ``rank`` column (1 = check this one first). Rows where any raw signal is
    undefined (e.g. an isolated cluster with no incident graph edges, no
    valid coupling row at all, or -- when ``mutual_gsea_fdr`` is supplied --
    no cross-layer candidate that clears ``max_fdr``) sort last.
    """
    n_layers = len(qs)
    if len(adjacencies) != n_layers:
        raise ValueError("adjacencies and qs must have the same length")
    if len(ot_coupling) != n_layers or any(
        len(row) != n_layers for row in ot_coupling
    ):
        raise ValueError(
            "ot_coupling must be an n_layers x n_layers nested list/array"
        )
    if mutual_gsea_fdr is not None and (
        len(mutual_gsea_fdr) != n_layers
        or any(len(row) != n_layers for row in mutual_gsea_fdr)
    ):
        raise ValueError(
            "mutual_gsea_fdr must be an n_layers x n_layers nested list/array"
        )
    if not 0.0 <= float(max_fdr) <= 1.0:
        raise ValueError("max_fdr must be in [0, 1]")
    if group_names is None:
        group_names = [f"layer_{index}" for index in range(n_layers)]

    result = module_graph_cohesion(
        adjacencies, qs, group_names=group_names, eps=eps
    )
    own_cohesion_lookup = {
        (int(row.layer_index), int(row.module)): float(
            row.hard_graph_cohesion
        )
        for row in result.itertuples(index=False)
    }

    cross_scores = []
    match_layers = []
    match_clusters = []
    match_top1_shares = []
    match_cohesions = []
    for _, row in result.iterrows():
        layer_index = int(row["layer_index"])
        cluster = int(row["module"])
        best_score = -np.inf
        best_layer = None
        best_layer_index = None
        best_cluster = None
        best_top1_share = np.nan
        for other in range(n_layers):
            if other == layer_index:
                continue
            coupling = ot_coupling[layer_index][other]
            if coupling is None:
                continue
            coupling_row = to_numpy(coupling)[cluster]
            score, target_cluster, top1_share = _row_best_match(
                coupling_row, method=cross_layer_method, eps=eps
            )
            if np.isfinite(score) and score > best_score:
                best_score = score
                best_layer = group_names[other]
                best_layer_index = other
                best_cluster = target_cluster
                best_top1_share = top1_share

        # FDR is applied only after the single best-by-coupling match is
        # already fixed -- it either survives as-is or is discarded outright,
        # it never causes a different (second-best) match to be substituted.
        if best_layer is not None and mutual_gsea_fdr is not None:
            fdr_matrix = mutual_gsea_fdr[layer_index][best_layer_index]
            fdr_value = (
                np.nan
                if fdr_matrix is None
                else to_numpy(fdr_matrix)[cluster, best_cluster]
            )
            if not np.isfinite(fdr_value) or fdr_value >= float(max_fdr):
                best_score = -np.inf
                best_layer = None
                best_layer_index = None
                best_cluster = None
                best_top1_share = np.nan

        if best_layer is None:
            cross_scores.append(np.nan)
            match_layers.append(None)
            match_clusters.append(np.nan)
            match_top1_shares.append(np.nan)
            match_cohesions.append(np.nan)
        else:
            cross_scores.append(float(best_score))
            match_layers.append(best_layer)
            match_clusters.append(best_cluster)
            match_top1_shares.append(best_top1_share)
            match_cohesions.append(
                own_cohesion_lookup.get(
                    (best_layer_index, best_cluster), np.nan
                )
            )
    result["cross_layer_uniqueness"] = cross_scores
    result["unique_with_layer"] = match_layers
    result["unique_with_cluster"] = match_clusters
    result["unique_with_top1_share"] = match_top1_shares
    result["unique_with_hard_graph_cohesion"] = match_cohesions

    def _minmax_normalize(values):
        values = np.asarray(values, dtype=float)
        normalized = np.full(values.shape, np.nan, dtype=float)
        finite = np.isfinite(values)
        if not finite.any():
            return normalized

        finite_values = values[finite]
        minimum = float(finite_values.min())
        maximum = float(finite_values.max())
        value_range = maximum - minimum
        if value_range <= eps:
            normalized[finite] = 1.0
        else:
            normalized[finite] = (
                finite_values - minimum
            ) / value_range
        return np.clip(normalized, 0.0, 1.0)

    result["normalized_within"] = _minmax_normalize(
        result["hard_graph_cohesion"].to_numpy()
    )
    result["normalized_cross"] = _minmax_normalize(
        result["cross_layer_uniqueness"].to_numpy()
    )
    result["normalized_partner_within"] = _minmax_normalize(
        result["unique_with_hard_graph_cohesion"].to_numpy()
    )
    result["combined_score"] = np.minimum(
        np.minimum(
            result["normalized_within"],
            result["normalized_cross"],
        ),
        result["normalized_partner_within"],
    )

    undefined = (
        result["hard_graph_cohesion"].isna()
        | result["cross_layer_uniqueness"].isna()
        | result["unique_with_hard_graph_cohesion"].isna()
    )
    result.loc[undefined, "combined_score"] = np.nan

    result = result.sort_values(
        "combined_score", ascending=False, na_position="last"
    ).reset_index(drop=True)
    result.insert(0, "rank", np.arange(1, len(result) + 1))
    return result


def _mutual_nested_value(
    matrices,
    left_layer,
    right_layer,
    left_module,
    right_module,
    reducer,
):
    """Read both directions of a nested matrix and combine finite values."""
    values = []
    for source, target, row, column in (
        (left_layer, right_layer, left_module, right_module),
        (right_layer, left_layer, right_module, left_module),
    ):
        matrix = matrices[source][target]
        if matrix is None:
            continue
        matrix = np.asarray(to_numpy(matrix), dtype=float)
        if matrix.ndim != 2:
            raise ValueError(
                f"Nested matrix for layer pair ({source}, {target}) "
                "must be two-dimensional"
            )
        if row >= matrix.shape[0] or column >= matrix.shape[1]:
            raise ValueError(
                "Nested matrix shape is incompatible with module counts "
                f"for layer pair ({source}, {target})"
            )
        value = float(matrix[row, column])
        if np.isfinite(value):
            values.append(value)
    if not values:
        return np.nan
    return float(reducer(values))


def find_multilayer_module_cliques(
    affinity,
    mutual_gsea_nes,
    mutual_gsea_fdr,
    adjacencies,
    qs,
    group_names=None,
    selected_modules_by_layer=None,
    min_affinity=0.20,
    max_fdr=0.05,
    min_nes=1.3,
    min_graph_cohesion=0.20,
    min_cohesion_percentile=None,
    min_layers=3,
    max_layers=None,
    maximal_only=True,
    max_cliques=100000,
):
    """Find quality-constrained cliques of cross-layer modules.

    A graph node is ``(layer, module)``. Edges are created only across
    different layers and require all three cross-layer criteria:

    - symmetrized spatial affinity greater than ``min_affinity``;
    - mutual GSEA FDR smaller than ``max_fdr``;
    - mutual GSEA NES greater than ``min_nes``.

    Node quality is the soft module-level graph cohesion returned by
    :func:`module_graph_cohesion`. Set ``min_graph_cohesion=None`` to rank
    candidates by cohesion without an absolute cutoff. The optional
    ``min_cohesion_percentile`` applies a within-layer relative cutoff; for
    example, ``0.5`` retains modules in the top half of their own layer.

    ``selected_modules_by_layer`` optionally restricts the search before
    edges are constructed. Keys may be layer names or integer layer indices.
    Values may be an iterable of module indices, ``None``, or ``"all"``;
    missing layers, ``None``, and ``"all"`` retain every module in that
    layer, while an empty iterable excludes the layer.

    If ``maximal_only=True`` (the default), a clique is omitted whenever all
    of its members are contained in a larger returned clique. This removes,
    for example, the two- and three-layer subsets of a four-layer clique,
    while retaining an independent two-layer clique when ``min_layers=2``.

    Returns
    -------
    cliques : pandas.DataFrame
        Maximal complete multipartite subgraphs with at least ``min_layers``
        by default, or all such subgraphs if ``maximal_only=False``.
        Candidates are ranked by layer count, weakest affinity, weakest
        module cohesion, mean affinity, and worst FDR.
    edges : pandas.DataFrame
        Every cross-layer edge passing affinity, FDR, and NES thresholds.
        ``quality_pass`` shows whether both endpoint modules pass the node
        quality threshold and therefore entered the clique graph.
    module_quality : pandas.DataFrame
        Module-level graph cohesion and supporting diagnostics.
    """
    n_layers = len(qs)
    inputs = {
        "affinity": affinity,
        "mutual_gsea_nes": mutual_gsea_nes,
        "mutual_gsea_fdr": mutual_gsea_fdr,
        "adjacencies": adjacencies,
    }
    for name, value in inputs.items():
        if len(value) != n_layers:
            raise ValueError(f"{name} must have one entry per layer")
        if name != "adjacencies" and any(
            len(row) != n_layers for row in value
        ):
            raise ValueError(f"{name} must be a square nested matrix")
    if group_names is None:
        group_names = [f"layer_{index}" for index in range(n_layers)]
    if len(group_names) != n_layers:
        raise ValueError("group_names must have one entry per layer")
    if min_layers < 2:
        raise ValueError("min_layers must be at least 2")
    if max_layers is None:
        max_layers = n_layers
    if max_layers < min_layers or max_layers > n_layers:
        raise ValueError(
            "max_layers must be between min_layers and the number of layers"
        )
    if max_cliques is not None and max_cliques < 1:
        raise ValueError("max_cliques must be positive or None")
    if not isinstance(maximal_only, (bool, np.bool_)):
        raise TypeError("maximal_only must be a boolean")
    if (
        min_graph_cohesion is not None
        and not 0.0 <= float(min_graph_cohesion) <= 1.0
    ):
        raise ValueError("min_graph_cohesion must be in [0, 1] or None")
    if (
        min_cohesion_percentile is not None
        and not 0.0 <= float(min_cohesion_percentile) <= 1.0
    ):
        raise ValueError(
            "min_cohesion_percentile must be in [0, 1] or None"
        )

    module_counts = [np.asarray(to_numpy(q)).shape[1] for q in qs]
    selected_modules = {
        layer: list(range(count))
        for layer, count in enumerate(module_counts)
    }
    if selected_modules_by_layer is not None:
        if not isinstance(selected_modules_by_layer, dict):
            raise TypeError("selected_modules_by_layer must be a dict or None")
        layer_name_to_index = {
            str(name): index for index, name in enumerate(group_names)
        }
        for layer_key, requested in selected_modules_by_layer.items():
            if isinstance(layer_key, (int, np.integer)):
                layer_index = int(layer_key)
                if not 0 <= layer_index < n_layers:
                    raise ValueError(
                        f"Unknown layer index in selection: {layer_index}"
                    )
            else:
                layer_key = str(layer_key)
                if layer_key not in layer_name_to_index:
                    raise ValueError(
                        f"Unknown layer name in selection: {layer_key!r}"
                    )
                layer_index = layer_name_to_index[layer_key]

            if requested is None or (
                isinstance(requested, str)
                and requested.lower() == "all"
            ):
                modules = list(range(module_counts[layer_index]))
            else:
                if isinstance(requested, str):
                    raise ValueError(
                        "Module selection strings must be 'all'"
                    )
                try:
                    modules = sorted({int(value) for value in requested})
                except TypeError as error:
                    raise TypeError(
                        "Each module selection must be iterable, None, or 'all'"
                    ) from error
                invalid = [
                    module
                    for module in modules
                    if not 0 <= module < module_counts[layer_index]
                ]
                if invalid:
                    raise ValueError(
                        f"Invalid modules for {group_names[layer_index]!r}: "
                        f"{invalid}; valid range is 0 to "
                        f"{module_counts[layer_index] - 1}"
                    )
            selected_modules[layer_index] = modules

    selected_nodes = {
        (layer, module)
        for layer, modules in selected_modules.items()
        for module in modules
    }

    module_quality = module_graph_cohesion(
        adjacencies=adjacencies,
        qs=qs,
        group_names=group_names,
    )
    module_quality["selected_for_search"] = [
        (int(row.layer_index), int(row.module)) in selected_nodes
        for row in module_quality.itertuples(index=False)
    ]
    quality_lookup = {
        (int(row.layer_index), int(row.module)): float(row.graph_cohesion)
        for row in module_quality.itertuples(index=False)
    }
    percentile_lookup = {
        (int(row.layer_index), int(row.module)): float(
            row.cohesion_percentile
        )
        for row in module_quality.itertuples(index=False)
    }

    def quality_passes(node):
        cohesion = quality_lookup[node]
        percentile = percentile_lookup[node]
        if not np.isfinite(cohesion) or not np.isfinite(percentile):
            return False
        absolute_pass = (
            min_graph_cohesion is None
            or cohesion >= float(min_graph_cohesion)
        )
        relative_pass = (
            min_cohesion_percentile is None
            or percentile >= float(min_cohesion_percentile)
        )
        return absolute_pass and relative_pass

    edge_rows = []
    clique_adjacency = {
        (layer, module): set()
        for layer, modules in selected_modules.items()
        for module in modules
        if quality_passes((layer, module))
    }
    edge_lookup = {}

    for left_layer in range(n_layers):
        for right_layer in range(left_layer + 1, n_layers):
            for left_module in selected_modules[left_layer]:
                for right_module in selected_modules[right_layer]:
                    spatial_affinity = _mutual_nested_value(
                        affinity,
                        left_layer,
                        right_layer,
                        left_module,
                        right_module,
                        np.mean,
                    )
                    mutual_nes = _mutual_nested_value(
                        mutual_gsea_nes,
                        left_layer,
                        right_layer,
                        left_module,
                        right_module,
                        np.min,
                    )
                    mutual_fdr = _mutual_nested_value(
                        mutual_gsea_fdr,
                        left_layer,
                        right_layer,
                        left_module,
                        right_module,
                        np.max,
                    )
                    edge_passes = (
                        np.isfinite(spatial_affinity)
                        and np.isfinite(mutual_nes)
                        and np.isfinite(mutual_fdr)
                        and spatial_affinity > float(min_affinity)
                        and mutual_fdr < float(max_fdr)
                        and mutual_nes > float(min_nes)
                    )
                    if not edge_passes:
                        continue

                    left_node = (left_layer, left_module)
                    right_node = (right_layer, right_module)
                    endpoint_quality_pass = (
                        quality_passes(left_node)
                        and quality_passes(right_node)
                    )
                    row = {
                        "left_layer_index": int(left_layer),
                        "left_layer": str(group_names[left_layer]),
                        "left_module": int(left_module),
                        "right_layer_index": int(right_layer),
                        "right_layer": str(group_names[right_layer]),
                        "right_module": int(right_module),
                        "spatial_affinity": spatial_affinity,
                        "mutual_gsea_nes": mutual_nes,
                        "mutual_gsea_fdr": mutual_fdr,
                        "left_graph_cohesion": quality_lookup[left_node],
                        "right_graph_cohesion": quality_lookup[right_node],
                        "left_cohesion_percentile": percentile_lookup[
                            left_node
                        ],
                        "right_cohesion_percentile": percentile_lookup[
                            right_node
                        ],
                        "quality_pass": bool(endpoint_quality_pass),
                    }
                    edge_rows.append(row)
                    if endpoint_quality_pass:
                        clique_adjacency[left_node].add(right_node)
                        clique_adjacency[right_node].add(left_node)
                        edge_lookup[frozenset((left_node, right_node))] = row

    edge_columns = [
        "left_layer_index",
        "left_layer",
        "left_module",
        "right_layer_index",
        "right_layer",
        "right_module",
        "spatial_affinity",
        "mutual_gsea_nes",
        "mutual_gsea_fdr",
        "left_graph_cohesion",
        "right_graph_cohesion",
        "left_cohesion_percentile",
        "right_cohesion_percentile",
        "quality_pass",
    ]
    edges = pd.DataFrame(edge_rows, columns=edge_columns)
    if not edges.empty:
        edges = edges.sort_values(
            ["spatial_affinity", "mutual_gsea_fdr"],
            ascending=[False, True],
        ).reset_index(drop=True)

    nodes = sorted(clique_adjacency)
    clique_nodes = []

    def expand(prefix, candidates):
        if len(prefix) + len(candidates) < min_layers:
            return
        for position, node in enumerate(candidates):
            new_prefix = prefix + (node,)
            if len(new_prefix) >= min_layers:
                clique_nodes.append(new_prefix)
                if (
                    max_cliques is not None
                    and len(clique_nodes) > max_cliques
                ):
                    raise RuntimeError(
                        "Clique count exceeded max_cliques; strengthen "
                        "thresholds or increase max_cliques"
                    )
            if len(new_prefix) >= max_layers:
                continue
            used_layers = {layer for layer, _ in new_prefix}
            future = [
                candidate
                for candidate in candidates[position + 1 :]
                if candidate in clique_adjacency[node]
                and candidate[0] not in used_layers
            ]
            expand(new_prefix, future)

    expand(tuple(), nodes)

    if maximal_only and clique_nodes:
        # Largest cliques are considered first. Any later clique whose node
        # set is a strict subset of one already retained is redundant.
        clique_nodes = sorted(
            clique_nodes,
            key=lambda members: (-len(members), members),
        )
        maximal_cliques = []
        maximal_member_sets = []
        for members in clique_nodes:
            member_set = frozenset(members)
            if any(
                member_set < larger_set
                for larger_set in maximal_member_sets
            ):
                continue
            maximal_cliques.append(members)
            maximal_member_sets.append(member_set)
        clique_nodes = maximal_cliques

    clique_rows = []
    for members in clique_nodes:
        pair_rows = [
            edge_lookup[frozenset((left, right))]
            for left, right in combinations(members, 2)
        ]
        affinities = np.asarray(
            [row["spatial_affinity"] for row in pair_rows],
            dtype=float,
        )
        fdrs = np.asarray(
            [row["mutual_gsea_fdr"] for row in pair_rows],
            dtype=float,
        )
        nes_values = np.asarray(
            [row["mutual_gsea_nes"] for row in pair_rows],
            dtype=float,
        )
        cohesions = np.asarray(
            [quality_lookup[node] for node in members],
            dtype=float,
        )
        cohesion_percentiles = np.asarray(
            [percentile_lookup[node] for node in members],
            dtype=float,
        )
        member_labels = tuple(
            f"{group_names[layer]} m{module}"
            for layer, module in members
        )
        row = {
            "n_layers": int(len(members)),
            "n_edges": int(len(pair_rows)),
            "members": member_labels,
            "member_string": " | ".join(member_labels),
            "min_affinity": float(affinities.min()),
            "mean_affinity": float(affinities.mean()),
            "min_mutual_gsea_nes": float(nes_values.min()),
            "max_mutual_gsea_fdr": float(fdrs.max()),
            "min_graph_cohesion": float(cohesions.min()),
            "mean_graph_cohesion": float(cohesions.mean()),
            "min_cohesion_percentile": float(
                cohesion_percentiles.min()
            ),
            "mean_cohesion_percentile": float(
                cohesion_percentiles.mean()
            ),
        }
        member_by_layer = dict(members)
        for layer_index, layer_name in enumerate(group_names):
            row[f"{layer_name}_module"] = member_by_layer.get(
                layer_index,
                pd.NA,
            )
        clique_rows.append(row)

    clique_columns = [
        "clique_rank",
        "n_layers",
        "n_edges",
        "members",
        "member_string",
        "min_affinity",
        "mean_affinity",
        "min_mutual_gsea_nes",
        "max_mutual_gsea_fdr",
        "min_graph_cohesion",
        "mean_graph_cohesion",
        "min_cohesion_percentile",
        "mean_cohesion_percentile",
    ] + [f"{name}_module" for name in group_names]
    cliques = pd.DataFrame(clique_rows)
    if cliques.empty:
        cliques = pd.DataFrame(columns=clique_columns)
    else:
        cliques = cliques.sort_values(
            [
                "n_layers",
                "min_affinity",
                "min_graph_cohesion",
                "mean_affinity",
                "max_mutual_gsea_fdr",
            ],
            ascending=[False, False, False, False, True],
        ).reset_index(drop=True)
        cliques.insert(
            0,
            "clique_rank",
            np.arange(1, len(cliques) + 1, dtype=int),
        )
        cliques = cliques[clique_columns]

    return cliques, edges, module_quality


def compute_layer_umaps(
    adjacency,
    node_features,
    embedding=None,
    spectral_components=8,
    n_neighbors=5,
    random_state=0,
):
    """Compute UMAPs from graph structure, encoder embedding and node features."""
    import umap
    from sklearn.manifold import SpectralEmbedding

    adjacency = np.asarray(to_numpy(adjacency), dtype=float)
    node_features = np.asarray(to_numpy(node_features), dtype=float)
    n_nodes = adjacency.shape[0]
    n_components = max(
        1,
        min(int(spectral_components), n_nodes - 2),
    )
    graph_embedding = SpectralEmbedding(
        n_components=n_components,
        affinity="precomputed",
        random_state=random_state,
    ).fit_transform(adjacency)

    reducer_kwargs = dict(
        n_components=2,
        n_neighbors=min(int(n_neighbors), max(2, n_nodes - 1)),
        random_state=random_state,
        metric="cosine",
    )
    output = {
        "adjacency": umap.UMAP(**reducer_kwargs).fit_transform(
            graph_embedding
        ),
        "node_features": umap.UMAP(**reducer_kwargs).fit_transform(
            node_features
        ),
    }
    if embedding is not None:
        output["embedding"] = umap.UMAP(**reducer_kwargs).fit_transform(
            np.asarray(embedding, dtype=float)
        )
    return output


def add_module_profiles_to_obs(
    adata_sp,
    model,
    group_names,
    profile="ovr",
):
    """Write module OVR or module mean profiles into ``adata_sp.obs``."""
    if profile == "ovr":
        values = model.module_ovr
        prefix = "ovr"
    elif profile == "Mean":
        values = model.module_score
        prefix = "Mean"
    else:
        raise ValueError("profile must be 'ovr' or 'Mean'")

    keys_by_group = {}
    frames = []
    for layer_index, group in enumerate(group_names):
        matrix = values[layer_index]
        if matrix is None:
            keys_by_group[group] = []
            continue
        matrix = to_numpy(matrix)
        columns = {
            f"{prefix}:{group} module {module}": matrix[:, module]
            for module in range(matrix.shape[1])
        }
        frames.append(pd.DataFrame(columns, index=adata_sp.obs_names))
        keys_by_group[group] = list(columns)

    if frames:
        new_columns = {
            column
            for frame in frames
            for column in frame.columns
        }
        keep_columns = [
            column
            for column in adata_sp.obs.columns
            if column not in new_columns
        ]
        adata_sp.obs = pd.concat(
            [adata_sp.obs.loc[:, keep_columns]] + frames,
            axis=1,
        )
    return keys_by_group


def add_mean_no_pc1_to_obs(
    adata_sp,
    mean_keys_by_group,
    group,
    prefix="Mean_noPC1",
):
    """Remove the first PC from one layer's module mean profiles."""
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    columns = list(mean_keys_by_group[group])
    matrix = adata_sp.obs[columns].astype(float).to_numpy()
    matrix = np.nan_to_num(matrix)
    scaled = StandardScaler().fit_transform(matrix)
    pca = PCA(
        n_components=min(scaled.shape),
        random_state=0,
    )
    scores = pca.fit_transform(scaled)
    pc1 = scores[:, [0]] @ pca.components_[[0], :]
    residual = StandardScaler().fit_transform(scaled - pc1)

    output_columns = [
        column.replace("Mean:", f"{prefix}:")
        for column in columns
    ]
    adata_sp.obs[output_columns] = pd.DataFrame(
        residual,
        index=adata_sp.obs_names,
        columns=output_columns,
    )
    return output_columns, pca


def select_modules_by_layer(
    sim,
    group_names,
    i_list,
    j_list,
    selected_modules_by_layer=None,
):
    """Turn a layer-name -> module-ID selection into row/column selections.

    Works for either orientation: a layer listed in ``i_list`` is filtered
    on the rows and a layer listed in ``j_list`` on the columns.  Layers not
    in ``selected_modules_by_layer`` keep all modules.  Out-of-range IDs are
    dropped and the user-given order is preserved.

    Returns ``(row_modules, col_modules_by_j)`` keyed by layer index, ready
    for ``plot_cross_layer_correspondence``.
    """
    if isinstance(i_list, int):
        i_list = [i_list]
    if isinstance(j_list, int):
        j_list = [j_list]
    selected_modules_by_layer = dict(selected_modules_by_layer or {})

    def _modules(layer, n_modules):
        candidates = selected_modules_by_layer.get(group_names[layer])
        if candidates is None:
            return list(range(n_modules))
        return [
            int(module)
            for module in candidates
            if 0 <= int(module) < n_modules
        ]

    row_modules = {
        source: _modules(
            source,
            to_numpy(sim[source][j_list[0]]).shape[0],
        )
        for source in i_list
    }
    col_modules_by_j = {
        target: _modules(
            target,
            to_numpy(sim[i_list[0]][target]).shape[1],
        )
        for target in j_list
    }
    return row_modules, col_modules_by_j


# Fine-grained C2L cell-subset -> broad lineage, for col_split in
# plot_module_cell_subset_correlation. Column names match
# adata_sp.obsm["prop"].columns (R-sanitized: "+"/"/" become ".").
CELL_SUBSET_TO_LINEAGE = {
    # B cell
    "GC": "B cell",
    "Cycling": "B cell",
    "Activated": "B cell",
    "LZ.GC": "B cell",
    "DZ.GC": "B cell",
    "FCRL2.3high.GC": "B cell",
    "preGC": "B cell",
    "MBC": "B cell",
    "MBC.FCRL4.": "B cell",
    "TIM3..DN": "B cell",
    "Plasmablast": "B cell",
    "prePB": "B cell",
    "Naive": "B cell",
    # T cell
    "Treg": "T cell",
    "TfH": "T cell",
    "TfR": "T cell",
    "CD4.": "T cell",
    "CD4..NCM": "T cell",
    "CD8..Cytotoxic": "T cell",
    "CD8..NCM": "T cell",
    "Cycling.T": "T cell",
    # Myeloid
    "MAC1": "Myeloid",
    "MAC2": "Myeloid",
    "MAC3": "Myeloid",
    "cDC1": "Myeloid",
    "pDC": "Myeloid",
    # NK / ILC
    "NK": "NK/ILC",
    "ILC": "NK/ILC",
    # Stromal
    "FDC": "FDC",
    # Unclear lineage
    "Precursors": "Other",
}


def module_cell_subset_correlation(
    adata_sp,
    mean_no_pc1_keys_by_group,
    group_names,
    prop_key="prop",
    cell_subset_lineage=None,
    min_n=5,
    fdr_method="fdr_bh",
):
    """Pearson-correlate every module against every fine-grained cell subset.

    Uses each module's ``Mean_noPC1`` profile (``mean_no_pc1_keys_by_group``,
    as returned by ``add_mean_no_pc1_to_obs``) rather than the raw module
    mean: the raw profile is dominated by "how much of this layer's cell
    type is here overall", which would make every module in a layer
    correlate with every same-lineage cell subset regardless of which
    specific state it captures. Removing that shared axis first is what
    lets a correlation here mean "this specific module, beyond general
    abundance, tracks this specific cell subset".

    ``prop_key`` is the ``adata_sp.obsm`` key holding the fine-grained C2L
    cell-subset proportions (spots x subsets).

    Returns ``(correlation_df, pvalue_df, fdr_df, row_split, col_split)``:
    the three matrices are (module rows x cell-subset columns), and
    ``row_split``/``col_split`` are the layer / broad-lineage grouping
    Series for ``pch.ClusterMapPlotter``'s ``row_split``/``col_split``.
    """
    if prop_key not in adata_sp.obsm:
        raise KeyError(f"adata_sp.obsm[{prop_key!r}] not found")
    if cell_subset_lineage is None:
        cell_subset_lineage = CELL_SUBSET_TO_LINEAGE

    prop = adata_sp.obsm[prop_key]
    subset_names = list(prop.columns)
    unmapped = [
        name for name in subset_names if name not in cell_subset_lineage
    ]
    if unmapped:
        raise KeyError(
            f"cell_subset_lineage is missing entries for: {unmapped}"
        )
    prop_values = prop.to_numpy(dtype=float)

    row_names = []
    row_groups = []
    correlation_rows = []
    pvalue_rows = []
    for group in group_names:
        for column in mean_no_pc1_keys_by_group.get(group, []):
            module_value = adata_sp.obs[column].astype(float).to_numpy()
            module_match = re.search(r"module (\d+)$", column)
            module_label = (
                module_match.group(1) if module_match else column
            )
            row_names.append(f"{group} m{module_label}")
            row_groups.append(group)

            correlation_row = np.full(
                len(subset_names), np.nan, dtype=float
            )
            pvalue_row = np.full(len(subset_names), np.nan, dtype=float)
            for subset_index in range(len(subset_names)):
                correlation, pvalue, _ = _pearson_from_vectors(
                    module_value,
                    prop_values[:, subset_index],
                    min_n=min_n,
                )
                correlation_row[subset_index] = correlation
                pvalue_row[subset_index] = pvalue
            correlation_rows.append(correlation_row)
            pvalue_rows.append(pvalue_row)

    correlation_df = pd.DataFrame(
        correlation_rows, index=row_names, columns=subset_names
    )
    pvalue_df = pd.DataFrame(
        pvalue_rows, index=row_names, columns=subset_names
    )

    from statsmodels.stats.multitest import multipletests

    flat_pvalues = pvalue_df.to_numpy().ravel()
    fdr_flat = np.full(flat_pvalues.shape, np.nan, dtype=float)
    valid = np.isfinite(flat_pvalues)
    if valid.any():
        fdr_flat[valid] = multipletests(
            flat_pvalues[valid], method=fdr_method
        )[1]
    fdr_df = pd.DataFrame(
        fdr_flat.reshape(pvalue_df.shape),
        index=row_names,
        columns=subset_names,
    )

    row_split = pd.Series(row_groups, index=row_names, name="Layer")
    col_split = pd.Series(
        [cell_subset_lineage[name] for name in subset_names],
        index=subset_names,
        name="Cell type",
    )
    return correlation_df, pvalue_df, fdr_df, row_split, col_split


__all__ = [
    "CELL_SUBSET_TO_LINEAGE",
    "add_mean_no_pc1_to_obs",
    "add_module_profiles_to_obs",
    "cluster_graph_density",
    "compute_layer_umaps",
    "find_multilayer_module_cliques",
    "module_cell_subset_correlation",
    "module_graph_cohesion",
    "qs_to_labels",
    "rank_clusters_by_quality",
    "select_modules_by_layer",
]

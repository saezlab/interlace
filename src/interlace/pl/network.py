"""Multilayer module affinity network plots."""

from __future__ import annotations

from functools import partial
from itertools import combinations
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from interlace._utils import (
    to_numpy,
)
from interlace.tl.modules import (
    _mutual_nested_value,
    module_graph_cohesion,
)


def _layer_index_from_key(layer_key, n_layers, layer_name_to_index):
    """Resolve a layer name or integer index to a validated layer index."""
    if isinstance(layer_key, (int, np.integer)):
        layer_index = int(layer_key)
        if not 0 <= layer_index < n_layers:
            raise ValueError(f"Unknown layer index: {layer_index}")
        return layer_index
    layer_key = str(layer_key)
    if layer_key not in layer_name_to_index:
        raise ValueError(f"Unknown layer name: {layer_key!r}")
    return layer_name_to_index[layer_key]


def _infer_module_count(layer_index, affinity, group_names):
    """Number of modules of one layer, read from the shapes of its affinity matrices."""
    n_layers = len(group_names)
    counts = []
    for other_index in range(n_layers):
        if other_index == layer_index:
            continue
        direct = affinity[layer_index][other_index]
        if direct is not None:
            matrix = np.asarray(to_numpy(direct))
            if matrix.ndim != 2:
                raise ValueError("Affinity matrices must be two-dimensional")
            counts.append(int(matrix.shape[0]))
        reverse = affinity[other_index][layer_index]
        if reverse is not None:
            matrix = np.asarray(to_numpy(reverse))
            if matrix.ndim != 2:
                raise ValueError("Affinity matrices must be two-dimensional")
            counts.append(int(matrix.shape[1]))
    if not counts:
        raise ValueError(
            f"Cannot infer module count for {group_names[layer_index]!r}"
        )
    if len(set(counts)) != 1:
        raise ValueError(
            f"Inconsistent module counts for {group_names[layer_index]!r}: "
            f"{sorted(set(counts))}"
        )
    return counts[0]


def _plot_affinity_network(
    affinity,
    mutual_gsea_fdr,
    group_names,
    selected_modules_by_layer,
    adjacencies=None,
    qs=None,
    module_quality_df=None,
    min_affinity=0.40,
    max_fdr=0.05,
    anchor_layer=None,
    min_graph_cohesion=None,
    min_cohesion_percentile=None,
    min_layers=3,
    edge_width_scale=8.0,
    min_visible_edge_width=0.35,
    node_size_min=1400.0,
    node_size_max=5200.0,
    node_font_size=13.0,
    layer_font_size=16.0,
    edge_font_size=9.0,
    layout="adaptive_layered",
    layout_seed=7,
    edge_curvature=0.07,
    keep_best_clique_for_busy_nodes=False,
    busy_node_min_cliques=3,
    show_edge_labels=True,
    edge_label_min_affinity=None,
    layer_colors=None,
    figsize=(19, 12),
):
    """Shared implementation of the two affinity-network plots.

    With ``anchor_layer`` set, only cliques and direct pairs containing that
    layer are kept (:func:`plot_selected_multilayer_affinity_network`).
    With ``anchor_layer=None`` every layer combination is searched and
    modules are first gated by graph cohesion
    (:func:`plot_all_pairs_affinity_network`).
    """
    anchored = anchor_layer is not None
    n_layers = len(group_names)
    for name, value in {
        "affinity": affinity,
        "mutual_gsea_fdr": mutual_gsea_fdr,
    }.items():
        if len(value) != n_layers or any(
            len(row) != n_layers for row in value
        ):
            raise ValueError(f"{name} must be a square nested matrix")
    if anchored and anchor_layer not in group_names:
        raise ValueError(f"Unknown anchor layer: {anchor_layer!r}")
    if not isinstance(selected_modules_by_layer, dict):
        raise TypeError("selected_modules_by_layer must be a dict")
    if float(min_affinity) < 0:
        raise ValueError("min_affinity must be non-negative")
    if not 0 <= float(max_fdr) <= 1:
        raise ValueError("max_fdr must be in [0, 1]")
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
    if int(min_layers) < 2:
        raise ValueError("min_layers must be at least 2")
    if float(edge_width_scale) <= 0:
        raise ValueError("edge_width_scale must be positive")
    if float(min_visible_edge_width) < 0:
        raise ValueError("min_visible_edge_width must be non-negative")
    if float(node_size_min) <= 0:
        raise ValueError("node_size_min must be positive")
    if float(node_size_max) <= float(node_size_min):
        raise ValueError("node_size_max must be greater than node_size_min")
    if float(node_font_size) <= 0 or float(layer_font_size) <= 0:
        raise ValueError("node and layer font sizes must be positive")
    if float(edge_font_size) <= 0:
        raise ValueError("edge_font_size must be positive")
    if layout not in {"adaptive_layered", "module_order"}:
        raise ValueError(
            "layout must be 'adaptive_layered' or 'module_order'"
        )
    if not 0 <= float(edge_curvature) <= 0.5:
        raise ValueError("edge_curvature must be in [0, 0.5]")
    if int(busy_node_min_cliques) < 2:
        raise ValueError("busy_node_min_cliques must be at least 2")

    layer_name_to_index = {
        str(name): index for index, name in enumerate(group_names)
    }

    layer_index_from_key = partial(
        _layer_index_from_key,
        n_layers=n_layers,
        layer_name_to_index=layer_name_to_index,
    )

    infer_module_count = partial(
        _infer_module_count,
        affinity=affinity,
        group_names=group_names,
    )

    selected_modules = {}
    selected_layer_order = []
    for layer_key, requested in selected_modules_by_layer.items():
        layer_index = layer_index_from_key(layer_key)
        if layer_index in selected_modules:
            raise ValueError(
                f"Layer {group_names[layer_index]!r} was selected twice"
            )
        module_count = infer_module_count(layer_index)
        if requested is None or (
            isinstance(requested, str) and requested.lower() == "all"
        ):
            modules = list(range(module_count))
        else:
            if isinstance(requested, str):
                raise ValueError("Module selection strings must be 'all'")
            try:
                modules = list(dict.fromkeys(int(value) for value in requested))
            except TypeError as error:
                raise TypeError(
                    "Each module selection must be iterable, None, or 'all'"
                ) from error
            invalid = [
                module
                for module in modules
                if not 0 <= module < module_count
            ]
            if invalid:
                raise ValueError(
                    f"Invalid modules for {group_names[layer_index]!r}: "
                    f"{invalid}; valid range is 0 to {module_count - 1}"
                )
        selected_modules[layer_index] = modules
        selected_layer_order.append(layer_index)

    anchor_layer_index = None
    if anchored:
        anchor_layer_index = group_names.index(anchor_layer)
        if anchor_layer_index not in selected_modules:
            raise ValueError(
                f"selected_modules_by_layer must include {anchor_layer!r}"
            )

    if module_quality_df is None:
        if adjacencies is None or qs is None:
            raise ValueError(
                "Supply both adjacencies and qs, or provide "
                "module_quality_df, so node area can represent graph cohesion"
            )
        module_quality_df = module_graph_cohesion(
            adjacencies=adjacencies,
            qs=qs,
            group_names=group_names,
        )
    else:
        module_quality_df = pd.DataFrame(module_quality_df).copy()
    required_quality_columns = {
        "layer_index",
        "module",
        "graph_cohesion",
    }
    missing_quality_columns = (
        required_quality_columns - set(module_quality_df.columns)
    )
    if missing_quality_columns:
        raise ValueError(
            "module_quality_df is missing columns: "
            f"{sorted(missing_quality_columns)}"
        )
    if (
        min_cohesion_percentile is not None
        and "cohesion_percentile" not in module_quality_df.columns
    ):
        raise ValueError(
            "module_quality_df must have a 'cohesion_percentile' column "
            "to use min_cohesion_percentile"
        )
    duplicated_quality = module_quality_df.duplicated(
        ["layer_index", "module"],
        keep=False,
    )
    if duplicated_quality.any():
        raise ValueError(
            "module_quality_df has duplicate layer_index/module rows"
        )
    cohesion_lookup = {
        (int(row.layer_index), int(row.module)): float(row.graph_cohesion)
        for row in module_quality_df.itertuples(index=False)
    }
    percentile_lookup = {}
    if min_cohesion_percentile is not None:
        percentile_lookup = {
            (int(row.layer_index), int(row.module)): float(
                row.cohesion_percentile
            )
            for row in module_quality_df.itertuples(index=False)
        }

    def cohesion_passes(node):
        cohesion = cohesion_lookup.get(node, np.nan)
        if not np.isfinite(cohesion):
            return False
        if (
            min_graph_cohesion is not None
            and cohesion < float(min_graph_cohesion)
        ):
            return False
        if min_cohesion_percentile is not None:
            percentile = percentile_lookup.get(node, np.nan)
            if not np.isfinite(percentile) or percentile < float(
                min_cohesion_percentile
            ):
                return False
        return True

    if not anchored:
        for layer_index in list(selected_modules):
            selected_modules[layer_index] = [
                module
                for module in selected_modules[layer_index]
                if cohesion_passes((layer_index, module))
            ]

    graph = nx.Graph()
    for layer_index, modules in selected_modules.items():
        for module in modules:
            graph.add_node(
                (layer_index, module),
                layer_index=int(layer_index),
                layer=str(group_names[layer_index]),
                module=int(module),
                label=f"{group_names[layer_index]} m{module}",
            )

    for left_position, left_layer in enumerate(selected_layer_order):
        for right_layer in selected_layer_order[left_position + 1 :]:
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
                        and np.isfinite(mutual_fdr)
                        and spatial_affinity > float(min_affinity)
                        and mutual_fdr < float(max_fdr)
                    )
                    if not edge_passes:
                        continue
                    graph.add_edge(
                        (left_layer, left_module),
                        (right_layer, right_module),
                        affinity=float(spatial_affinity),
                        mutual_gsea_fdr=float(mutual_fdr),
                    )

    if anchored:
        # Keep active anchor modules and their direct neighbours only.
        anchor_nodes = {
            node for node in graph if node[0] == anchor_layer_index
        }
        active_anchor_nodes = {
            node for node in anchor_nodes if graph.degree(node) > 0
        }
        direct_anchor_neighbors = {
            neighbor
            for node in active_anchor_nodes
            for neighbor in graph.neighbors(node)
        }
        retained_nodes = active_anchor_nodes | direct_anchor_neighbors
        graph = graph.subgraph(retained_nodes).copy()
    else:
        graph.remove_nodes_from(list(nx.isolates(graph)))

    maximal_cliques = []
    for members in nx.find_cliques(graph):
        if len(members) < int(min_layers):
            continue
        if anchored and not any(
            node[0] == anchor_layer_index for node in members
        ):
            continue
        if len({node[0] for node in members}) != len(members):
            continue
        maximal_cliques.append(
            tuple(sorted(members, key=lambda node: (node[0], node[1])))
        )
    maximal_cliques.sort(key=lambda members: (-len(members), members))

    candidate_cliques = list(maximal_cliques)
    clique_mean_affinity = {}
    clique_min_affinity = {}
    for members in candidate_cliques:
        values = np.asarray(
            [
                graph.edges[left, right]["affinity"]
                for left, right in combinations(members, 2)
            ],
            dtype=float,
        )
        clique_mean_affinity[members] = float(values.mean())
        clique_min_affinity[members] = float(values.min())

    clique_membership_count = {
        node: sum(node in members for members in candidate_cliques)
        for node in graph
    }
    busy_nodes = {
        node
        for node, count in clique_membership_count.items()
        if count >= int(busy_node_min_cliques)
    }
    if keep_best_clique_for_busy_nodes and busy_nodes:
        ranked_cliques = sorted(
            candidate_cliques,
            key=lambda members: (
                -clique_mean_affinity[members],
                -clique_min_affinity[members],
                -len(members),
                members,
            ),
        )
        claimed_busy_nodes = set()
        maximal_cliques = []
        for members in ranked_cliques:
            clique_busy_nodes = set(members) & busy_nodes
            if clique_busy_nodes & claimed_busy_nodes:
                continue
            maximal_cliques.append(members)
            claimed_busy_nodes.update(clique_busy_nodes)
        maximal_cliques.sort(
            key=lambda members: (
                -len(members),
                -clique_mean_affinity[members],
                members,
            )
        )

    count_prefix = "msi_clique" if anchored else "clique"
    graph.graph[f"candidate_{count_prefix}_count"] = len(candidate_cliques)
    graph.graph[f"displayed_{count_prefix}_count"] = len(maximal_cliques)
    graph.graph["busy_clique_nodes"] = tuple(
        sorted(busy_nodes, key=lambda node: (node[0], node[1]))
    )

    clique_edge_keys = {
        frozenset((left, right))
        for members in maximal_cliques
        for left, right in combinations(members, 2)
    }
    if anchored:
        # Non-anchor edges survive only if they close an anchored clique.
        edges_to_remove = []
        for left, right in graph.edges():
            edge_key = frozenset((left, right))
            is_direct_anchor = (
                left[0] == anchor_layer_index
                or right[0] == anchor_layer_index
            )
            if not is_direct_anchor and edge_key not in clique_edge_keys:
                edges_to_remove.append((left, right))
        graph.remove_edges_from(edges_to_remove)
        graph.remove_nodes_from(list(nx.isolates(graph)))

        missing_quality_nodes = sorted(set(graph) - set(cohesion_lookup))
        nonfinite_quality_nodes = sorted(
            node
            for node in graph
            if node in cohesion_lookup
            and not np.isfinite(cohesion_lookup[node])
        )
        invalid_quality_nodes = (
            missing_quality_nodes + nonfinite_quality_nodes
        )
        if invalid_quality_nodes:
            invalid_labels = [
                f"{group_names[layer_index]} m{module}"
                for layer_index, module in invalid_quality_nodes
            ]
            raise ValueError(
                "Graph cohesion is missing or non-finite for plotted "
                "modules: " + ", ".join(invalid_labels)
            )

    if anchored:
        clique_edge_type = "MSI-containing maximal clique"
        pair_edge_type = "MSI direct pair only"
        clique_legend_label = clique_edge_type
        pair_legend_label = pair_edge_type
        empty_message = "No MSI-linked edges pass the thresholds"
    else:
        clique_edge_type = "maximal clique"
        pair_edge_type = "direct pair only"
        clique_legend_label = f"Maximal clique (≥{int(min_layers)} layers)"
        pair_legend_label = "Direct pair only"
        empty_message = "No edges pass the thresholds"

    for node in graph:
        cohesion = float(cohesion_lookup[node])
        graph.nodes[node]["graph_cohesion"] = cohesion
        graph.nodes[node]["display_size"] = (
            float(node_size_min)
            + np.clip(cohesion, 0.0, 1.0)
            * (float(node_size_max) - float(node_size_min))
        )

    for left, right, attributes in graph.edges(data=True):
        edge_key = frozenset((left, right))
        attributes["edge_type"] = (
            clique_edge_type
            if edge_key in clique_edge_keys
            else pair_edge_type
        )
        attributes["display_width"] = max(
            float(min_visible_edge_width),
            float(edge_width_scale) * attributes["affinity"],
        )

    clique_rows = []
    for clique_rank, members in enumerate(maximal_cliques, start=1):
        pair_edges = list(combinations(members, 2))
        affinities = np.asarray(
            [graph.edges[left, right]["affinity"] for left, right in pair_edges],
            dtype=float,
        )
        fdr_values = np.asarray(
            [
                graph.edges[left, right]["mutual_gsea_fdr"]
                for left, right in pair_edges
            ],
            dtype=float,
        )
        member_labels = tuple(graph.nodes[node]["label"] for node in members)
        clique_rows.append(
            {
                "clique_rank": int(clique_rank),
                "n_layers": int(len(members)),
                "n_edges": int(len(pair_edges)),
                "members": member_labels,
                "member_string": " | ".join(member_labels),
                "min_affinity": float(affinities.min()),
                "mean_affinity": float(affinities.mean()),
                "max_affinity": float(affinities.max()),
                "max_mutual_gsea_fdr": float(fdr_values.max()),
            }
        )
    clique_columns = [
        "clique_rank",
        "n_layers",
        "n_edges",
        "members",
        "member_string",
        "min_affinity",
        "mean_affinity",
        "max_affinity",
        "max_mutual_gsea_fdr",
    ]
    cliques = pd.DataFrame(clique_rows, columns=clique_columns)
    if not cliques.empty:
        cliques = cliques.sort_values(
            ["n_layers", "min_affinity", "mean_affinity"],
            ascending=[False, False, False],
        ).reset_index(drop=True)
        cliques["clique_rank"] = np.arange(1, len(cliques) + 1)

    edge_rows = []
    for left, right, attributes in graph.edges(data=True):
        if anchored:
            swap = (
                right[0] == anchor_layer_index
                and left[0] != anchor_layer_index
            )
        else:
            swap = (right[0], right[1]) < (left[0], left[1])
        if swap:
            left, right = right, left
        edge_rows.append(
            {
                "source_layer": str(graph.nodes[left]["layer"]),
                "source_module": int(graph.nodes[left]["module"]),
                "target_layer": str(graph.nodes[right]["layer"]),
                "target_module": int(graph.nodes[right]["module"]),
                "affinity": float(attributes["affinity"]),
                "mutual_gsea_fdr": float(attributes["mutual_gsea_fdr"]),
                "edge_type": str(attributes["edge_type"]),
                "display_width": float(attributes["display_width"]),
            }
        )
    edge_columns = [
        "source_layer",
        "source_module",
        "target_layer",
        "target_module",
        "affinity",
        "mutual_gsea_fdr",
        "edge_type",
        "display_width",
    ]
    edges = pd.DataFrame(edge_rows, columns=edge_columns)
    if not edges.empty:
        edges = edges.sort_values(
            ["edge_type", "affinity", "mutual_gsea_fdr"],
            ascending=[True, False, True],
        ).reset_index(drop=True)

    default_colors = {
        "B-cells": "#4C78A8",
        "Cancer Epithelial": "#E45756",
        "Normal Epithelial": "#72B7B2",
        "T-cells": "#F2CF5B",
        "MSI": "#B279A2",
    }
    if layer_colors is None:
        layer_colors = default_colors
    else:
        layer_colors = {**default_colors, **dict(layer_colors)}

    plotted_layers = [
        layer_index
        for layer_index in selected_layer_order
        if any(node[0] == layer_index for node in graph)
    ]
    position = {}
    if plotted_layers:
        x_coordinates = np.linspace(0.0, 1.0, len(plotted_layers))
        topology_position = {}
        if layout == "adaptive_layered" and graph.number_of_nodes() > 1:
            topology_position = nx.spring_layout(
                graph,
                seed=int(layout_seed),
                weight="affinity",
                iterations=300,
                k=max(0.35, 1.7 / np.sqrt(graph.number_of_nodes())),
            )
        for x_coordinate, layer_index in zip(x_coordinates, plotted_layers):
            layer_nodes = [
                node for node in graph if node[0] == layer_index
            ]
            if topology_position:
                layer_nodes.sort(
                    key=lambda node: (
                        -float(topology_position[node][1]),
                        node[1],
                    )
                )
            else:
                layer_nodes.sort(
                    key=lambda node: selected_modules[layer_index].index(
                        node[1]
                    )
                )
            y_coordinates = (
                np.asarray([0.5])
                if len(layer_nodes) == 1
                else np.linspace(0.95, 0.05, len(layer_nodes))
            )
            for node, y_coordinate in zip(layer_nodes, y_coordinates):
                position[node] = (float(x_coordinate), float(y_coordinate))
    else:
        x_coordinates = np.asarray([])

    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    clique_edges = [
        (left, right)
        for left, right, attributes in graph.edges(data=True)
        if attributes["edge_type"] == clique_edge_type
    ]
    direct_pair_edges = [
        (left, right)
        for left, right, attributes in graph.edges(data=True)
        if attributes["edge_type"] == pair_edge_type
    ]
    graph_node_order = list(graph.nodes)
    graph_node_sizes = [
        graph.nodes[node]["display_size"] for node in graph_node_order
    ]
    if direct_pair_edges:
        nx.draw_networkx_edges(
            graph,
            position,
            ax=ax,
            edgelist=direct_pair_edges,
            width=[graph.edges[edge]["display_width"] for edge in direct_pair_edges],
            edge_color="#8A8A8A",
            style="dashed",
            alpha=0.45,
            arrows=True,
            arrowstyle="-",
            connectionstyle=f"arc3,rad={float(edge_curvature):g}",
            nodelist=graph_node_order,
            node_size=graph_node_sizes,
        )
    if clique_edges:
        nx.draw_networkx_edges(
            graph,
            position,
            ax=ax,
            edgelist=clique_edges,
            width=[graph.edges[edge]["display_width"] for edge in clique_edges],
            edge_color="#3F3F3F",
            alpha=0.72,
            arrows=True,
            arrowstyle="-",
            connectionstyle=f"arc3,rad={-float(edge_curvature):g}",
            nodelist=graph_node_order,
            node_size=graph_node_sizes,
        )
    if graph.number_of_nodes():
        nx.draw_networkx_nodes(
            graph,
            position,
            ax=ax,
            node_color=[
                layer_colors.get(graph.nodes[node]["layer"], "#9D9D9D")
                for node in graph
            ],
            nodelist=graph_node_order,
            node_size=graph_node_sizes,
            edgecolors="#303030",
            linewidths=1.2,
        )
        nx.draw_networkx_labels(
            graph,
            position,
            ax=ax,
            labels={node: f"m{node[1]}" for node in graph},
            font_size=float(node_font_size),
            font_weight="semibold",
        )
    if show_edge_labels and graph.number_of_edges():
        edge_labels = {
            (left, right): f"{attributes['affinity']:.2f}"
            for left, right, attributes in graph.edges(data=True)
            if edge_label_min_affinity is None
            or attributes["affinity"] >= float(edge_label_min_affinity)
        }
        nx.draw_networkx_edge_labels(
            graph,
            position,
            ax=ax,
            edge_labels=edge_labels,
            font_size=float(edge_font_size),
            rotate=False,
            bbox={
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.70,
                "pad": 0.15,
            },
        )
    for x_coordinate, layer_index in zip(x_coordinates, plotted_layers):
        layer_name = str(group_names[layer_index])
        ax.text(
            x_coordinate,
            1.07,
            layer_name,
            ha="center",
            va="bottom",
            fontsize=float(layer_font_size),
            fontweight="bold",
            color=layer_colors.get(layer_name, "#303030"),
        )
    for node, coordinates in position.items():
        graph.nodes[node]["plot_position"] = tuple(coordinates)
    legend_handles = []
    if clique_edges:
        legend_handles.append(
            Line2D(
                [0],
                [0],
                color="#3F3F3F",
                linewidth=2.5,
                label=clique_legend_label,
            )
        )
    if direct_pair_edges:
        legend_handles.append(
            Line2D(
                [0],
                [0],
                color="#8A8A8A",
                linestyle="dashed",
                linewidth=2.0,
                label=pair_legend_label,
            )
        )
    if legend_handles:
        layer_legend = ax.legend(
            handles=legend_handles,
            bbox_to_anchor=(1.01, 1.0),
            loc="upper left",
            frameon=False,
            fontsize=14,
        )
        ax.add_artist(layer_legend)
        cohesion_levels = [0.2, 0.5, 0.8]
        cohesion_handles = [
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="none",
                markerfacecolor="#D9D9D9",
                markeredgecolor="#303030",
                markersize=np.sqrt(
                    float(node_size_min)
                    + cohesion * (
                        float(node_size_max) - float(node_size_min)
                    )
                ),
                label=f"{cohesion:.1f}",
            )
            for cohesion in cohesion_levels
        ]
        ax.legend(
            handles=cohesion_handles,
            title="Graph cohesion\n(node area)",
            bbox_to_anchor=(1.01, 0.40),
            loc="upper left",
            frameon=False,
            fontsize=13,
            title_fontsize=14,
            labelspacing=3.0,
            handlelength=3.5,
            handletextpad=1.5,
            borderpad=1.2,
        )
    if not graph.number_of_edges():
        ax.text(
            0.5,
            0.5,
            empty_message,
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
    cohesion_note = (
        f", graph cohesion ≥ {float(min_graph_cohesion):g}"
        if min_graph_cohesion is not None
        else ""
    )
    title_head = (
        f"{anchor_layer}-anchored module cliques and direct pairs"
        if anchored
        else "Cross-layer module cliques and direct pairs (all layer pairs)"
    )
    ax.set_title(
        f"{title_head}\n"
        f"affinity > {float(min_affinity):g}, FDR < {float(max_fdr):g}"
        f"{cohesion_note}",
        fontsize=17,
        fontweight="bold",
    )
    ax.set_xlim(-0.08, 1.08)
    ax.set_ylim(-0.05, 1.13)
    ax.axis("off")
    return fig, ax, graph, edges, cliques


def plot_selected_multilayer_affinity_network(
    affinity,
    mutual_gsea_fdr,
    group_names,
    selected_modules_by_layer,
    adjacencies=None,
    qs=None,
    module_quality_df=None,
    min_affinity=0.40,
    max_fdr=0.05,
    anchor_layer="MSI",
    edge_width_scale=8.0,
    min_visible_edge_width=0.35,
    node_size_min=1400.0,
    node_size_max=5200.0,
    node_font_size=13.0,
    layer_font_size=16.0,
    edge_font_size=9.0,
    layout="adaptive_layered",
    layout_seed=7,
    edge_curvature=0.07,
    keep_best_clique_for_busy_nodes=False,
    busy_node_min_cliques=3,
    show_edge_labels=True,
    edge_label_min_affinity=None,
    layer_colors=None,
    figsize=(19, 12),
):
    """Plot maximal cross-layer cliques anchored on MSI plus MSI pairs.

    A retained edge must connect different layers and satisfy both
    ``affinity > min_affinity`` and ``mutual_gsea_fdr < max_fdr``. A circle
    is interpreted strictly as a clique: every pair of modules in the circle
    must have a retained edge. Only maximal cliques containing an MSI module
    and at least three layers are reported, so subsets of a larger clique are
    not repeated.

    The plotted graph contains:

    - every edge belonging to an MSI-containing maximal clique; and
    - every direct MSI-to-one-layer edge, even if it forms no clique.

    Modules without a direct MSI edge are removed. Non-MSI edges are removed
    unless they close an MSI-containing clique.

    Parameters
    ----------
    affinity, mutual_gsea_fdr : nested sequence of matrices
        Cross-layer matrices indexed as ``[source_layer][target_layer]``.
        One or both directions may be supplied. When both are present,
        affinity is averaged and FDR uses the more conservative maximum.
    group_names : sequence of str
        Layer names in nested-matrix order.
    selected_modules_by_layer : dict
        Mapping from layer name or integer index to module indices, ``None``,
        or ``"all"``. Layers absent from the mapping are excluded.
    adjacencies, qs : sequence, optional
        Within-layer adjacency matrices and soft module memberships used to
        compute graph cohesion. Supply both unless ``module_quality_df`` is
        provided.
    module_quality_df : pandas.DataFrame, optional
        Precomputed output of :func:`module_graph_cohesion`. Node area is an
        absolute linear encoding of ``graph_cohesion`` in ``[0, 1]``.
    layout : {"adaptive_layered", "module_order"}
        The adaptive layout keeps one column per layer but orders modules
        vertically using a force-directed topology layout to reduce crossings.
        ``"module_order"`` reproduces the original module-number ordering.
    edge_curvature : float
        Curvature used to separate edges from nodes and overlapping routes.
    keep_best_clique_for_busy_nodes : bool
        If true, a module belonging to at least ``busy_node_min_cliques``
        maximal MSI cliques can participate in only one displayed clique.
        Candidate cliques are selected greedily by decreasing mean pairwise
        affinity, then minimum affinity and clique size. Independent MSI pairs
        remain visible as dashed edges.
    busy_node_min_cliques : int
        Number of maximal MSI-clique memberships that defines a busy module.
    min_affinity, max_fdr : float
        Strict edge thresholds. Defaults implement affinity greater than 0.4
        and mutual GSEA FDR smaller than 0.05.
    anchor_layer : str
        Layer that every reported clique or direct pair must contain.

    Returns
    -------
    fig, ax : matplotlib figure and axes
    graph : networkx.Graph
        Filtered MSI-anchored graph used for plotting.
    edges : pandas.DataFrame
        Retained clique edges and direct MSI-only pairs.
    cliques : pandas.DataFrame
        Maximal MSI-containing cliques with at least three layers.
    """
    return _plot_affinity_network(
        affinity=affinity,
        mutual_gsea_fdr=mutual_gsea_fdr,
        group_names=group_names,
        selected_modules_by_layer=selected_modules_by_layer,
        adjacencies=adjacencies,
        qs=qs,
        module_quality_df=module_quality_df,
        min_affinity=min_affinity,
        max_fdr=max_fdr,
        anchor_layer=anchor_layer,
        edge_width_scale=edge_width_scale,
        min_visible_edge_width=min_visible_edge_width,
        node_size_min=node_size_min,
        node_size_max=node_size_max,
        node_font_size=node_font_size,
        layer_font_size=layer_font_size,
        edge_font_size=edge_font_size,
        layout=layout,
        layout_seed=layout_seed,
        edge_curvature=edge_curvature,
        keep_best_clique_for_busy_nodes=keep_best_clique_for_busy_nodes,
        busy_node_min_cliques=busy_node_min_cliques,
        show_edge_labels=show_edge_labels,
        edge_label_min_affinity=edge_label_min_affinity,
        layer_colors=layer_colors,
        figsize=figsize,
        min_layers=3,
    )


def plot_all_pairs_affinity_network(
    affinity,
    mutual_gsea_fdr,
    group_names,
    selected_modules_by_layer,
    adjacencies=None,
    qs=None,
    module_quality_df=None,
    min_affinity=0.40,
    max_fdr=0.05,
    min_graph_cohesion=None,
    min_cohesion_percentile=None,
    min_layers=3,
    edge_width_scale=8.0,
    min_visible_edge_width=0.35,
    node_size_min=1400.0,
    node_size_max=5200.0,
    node_font_size=13.0,
    layer_font_size=16.0,
    edge_font_size=9.0,
    layout="adaptive_layered",
    layout_seed=7,
    edge_curvature=0.07,
    keep_best_clique_for_busy_nodes=False,
    busy_node_min_cliques=3,
    show_edge_labels=True,
    edge_label_min_affinity=None,
    layer_colors=None,
    figsize=(19, 12),
):
    """Plot every cross-layer module clique and direct pair -- the
    unrestricted counterpart of ``plot_selected_multilayer_affinity_network``.

    That function requires every reported clique or pair to contain a
    designated ``anchor_layer`` (e.g. MSI), and drops every module without a
    direct edge to it. This function has no anchor: it searches *every*
    combination of layers, so a clique or pair between, say, two cell-type
    layers with no MSI module involved is found and drawn just as readily as
    one that does involve MSI.

    A retained edge must connect different layers and satisfy both
    ``affinity > min_affinity`` and ``mutual_gsea_fdr < max_fdr``. A circle
    is interpreted strictly as a clique: every pair of modules in the circle
    must have a retained edge.

    ``min_graph_cohesion`` / ``min_cohesion_percentile`` gate which modules
    are allowed into the graph at all -- a poorly self-contained module (low
    within-layer graph purity, from :func:`module_graph_cohesion`) is
    dropped before any edge is even computed, the same semantics
    :func:`find_multilayer_module_cliques` already uses. This is a hard
    filter, independent of the node-size encoding both functions also give
    ``graph_cohesion``. A module whose cohesion is undefined (e.g. an
    isolated node with no incident graph edges) is always excluded,
    regardless of the thresholds.

    The plotted graph contains every edge that individually passes the
    affinity/FDR/cohesion thresholds; edges belonging to a maximal clique of
    at least ``min_layers`` layers are drawn solid ("maximal clique"),
    everything else dashed ("direct pair only"). Unlike the anchored
    version, no node or edge is additionally pruned for failing to touch one
    particular layer.

    Parameters
    ----------
    affinity, mutual_gsea_fdr : nested sequence of matrices
        Cross-layer matrices indexed as ``[source_layer][target_layer]``.
        One or both directions may be supplied. When both are present,
        affinity is averaged and FDR uses the more conservative maximum.
    group_names : sequence of str
        Layer names in nested-matrix order.
    selected_modules_by_layer : dict
        Mapping from layer name or integer index to module indices, ``None``,
        or ``"all"``. Layers absent from the mapping are excluded.
    adjacencies, qs : sequence, optional
        Within-layer adjacency matrices and soft module memberships used to
        compute graph cohesion. Supply both unless ``module_quality_df`` is
        provided.
    module_quality_df : pandas.DataFrame, optional
        Precomputed output of :func:`module_graph_cohesion`. Node area is an
        absolute linear encoding of ``graph_cohesion`` in ``[0, 1]``.
    min_graph_cohesion, min_cohesion_percentile : float, optional
        Modules below these cutoffs (absolute cohesion in ``[0, 1]``, or
        within-layer percentile rank in ``[0, 1]``) are excluded before
        edges are built. ``None`` (the default for both) disables that
        cutoff -- pass e.g. ``min_graph_cohesion=0.3`` to drop modules that
        aren't reasonably self-contained on their own graph.
    min_layers : int
        Minimum clique size (in distinct layers) to be reported and drawn
        with a solid "maximal clique" edge.
    layout : {"adaptive_layered", "module_order"}
        The adaptive layout keeps one column per layer but orders modules
        vertically using a force-directed topology layout to reduce crossings.
        ``"module_order"`` reproduces the original module-number ordering.
    edge_curvature : float
        Curvature used to separate edges from nodes and overlapping routes.
    keep_best_clique_for_busy_nodes : bool
        If true, a module belonging to at least ``busy_node_min_cliques``
        maximal cliques can participate in only one displayed clique.
        Candidate cliques are selected greedily by decreasing mean pairwise
        affinity, then minimum affinity and clique size. Independent pairs
        remain visible as dashed edges.
    busy_node_min_cliques : int
        Number of maximal-clique memberships that defines a busy module.
    min_affinity, max_fdr : float
        Strict edge thresholds. Defaults implement affinity greater than 0.4
        and mutual GSEA FDR smaller than 0.05.

    Returns
    -------
    fig, ax : matplotlib figure and axes
    graph : networkx.Graph
        The full filtered graph used for plotting.
    edges : pandas.DataFrame
        Retained clique edges and direct pairs.
    cliques : pandas.DataFrame
        Maximal cliques with at least ``min_layers`` layers.
    """
    return _plot_affinity_network(
        affinity=affinity,
        mutual_gsea_fdr=mutual_gsea_fdr,
        group_names=group_names,
        selected_modules_by_layer=selected_modules_by_layer,
        adjacencies=adjacencies,
        qs=qs,
        module_quality_df=module_quality_df,
        min_affinity=min_affinity,
        max_fdr=max_fdr,
        min_graph_cohesion=min_graph_cohesion,
        min_cohesion_percentile=min_cohesion_percentile,
        min_layers=min_layers,
        edge_width_scale=edge_width_scale,
        min_visible_edge_width=min_visible_edge_width,
        node_size_min=node_size_min,
        node_size_max=node_size_max,
        node_font_size=node_font_size,
        layer_font_size=layer_font_size,
        edge_font_size=edge_font_size,
        layout=layout,
        layout_seed=layout_seed,
        edge_curvature=edge_curvature,
        keep_best_clique_for_busy_nodes=keep_best_clique_for_busy_nodes,
        busy_node_min_cliques=busy_node_min_cliques,
        show_edge_labels=show_edge_labels,
        edge_label_min_affinity=edge_label_min_affinity,
        layer_colors=layer_colors,
        figsize=figsize,
        anchor_layer=None,
    )


__all__ = [
    "plot_all_pairs_affinity_network",
    "plot_selected_multilayer_affinity_network",
]

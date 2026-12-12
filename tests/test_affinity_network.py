import matplotlib
import numpy as np

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from interlace.pl import plot_selected_multilayer_affinity_network


def _empty_nested(module_counts, fill):
    n_layers = len(module_counts)
    nested = [[None for _ in range(n_layers)] for _ in range(n_layers)]
    for left in range(n_layers):
        for right in range(left + 1, n_layers):
            matrix = np.full(
                (module_counts[left], module_counts[right]),
                fill,
                dtype=float,
            )
            nested[left][right] = matrix
            nested[right][left] = matrix.T.copy()
    return nested


def _set_symmetric(nested, left, left_module, right, right_module, value):
    nested[left][right][left_module, right_module] = value
    nested[right][left][right_module, left_module] = value


def _module_quality(module_counts):
    return pd.DataFrame(
        [
            {
                "layer_index": layer,
                "module": module,
                "graph_cohesion": 0.2 + 0.1 * module,
            }
            for layer, count in enumerate(module_counts)
            for module in range(count)
        ]
    )


def test_msi_network_keeps_maximal_cliques_and_direct_pairs_only():
    group_names = ["B-cells", "Cancer Epithelial", "T-cells", "MSI"]
    module_counts = [2, 2, 2, 2]
    affinity = _empty_nested(module_counts, 0.0)
    fdr = _empty_nested(module_counts, 1.0)

    # Strict three-layer clique: every pair is present.
    for left, left_module, right, right_module, value in (
        (0, 0, 1, 0, 0.50),
        (0, 0, 3, 0, 0.55),
        (1, 0, 3, 0, 0.60),
    ):
        _set_symmetric(
            affinity, left, left_module, right, right_module, value
        )
        _set_symmetric(fdr, left, left_module, right, right_module, 0.01)

    # Direct MSI pair that forms no clique.
    _set_symmetric(affinity, 2, 0, 3, 1, 0.65)
    _set_symmetric(fdr, 2, 0, 3, 1, 0.01)

    # Unrelated edge: neither endpoint connects to MSI, so both disappear.
    _set_symmetric(affinity, 0, 1, 1, 1, 0.70)
    _set_symmetric(fdr, 0, 1, 1, 1, 0.01)

    # Both endpoints are retained through different MSI nodes, but this edge
    # closes no MSI clique and must therefore be removed.
    _set_symmetric(affinity, 1, 0, 2, 0, 0.80)
    _set_symmetric(fdr, 1, 0, 2, 0, 0.01)

    # The affinity threshold is strict, so exactly 0.40 must not pass.
    _set_symmetric(affinity, 0, 1, 3, 1, 0.40)
    _set_symmetric(fdr, 0, 1, 3, 1, 0.01)

    fig, _, graph, edges, cliques = (
        plot_selected_multilayer_affinity_network(
            affinity=affinity,
            mutual_gsea_fdr=fdr,
            group_names=group_names,
            selected_modules_by_layer={name: "all" for name in group_names},
            module_quality_df=_module_quality(module_counts),
        )
    )

    assert set(graph.nodes) == {
        (0, 0),
        (1, 0),
        (2, 0),
        (3, 0),
        (3, 1),
    }
    assert {frozenset(edge) for edge in graph.edges} == {
        frozenset(((0, 0), (1, 0))),
        frozenset(((0, 0), (3, 0))),
        frozenset(((1, 0), (3, 0))),
        frozenset(((2, 0), (3, 1))),
    }
    assert edges["edge_type"].value_counts().to_dict() == {
        "MSI-containing maximal clique": 3,
        "MSI direct pair only": 1,
    }
    assert len(cliques) == 1
    assert cliques.loc[0, "n_layers"] == 3
    assert cliques.loc[0, "n_edges"] == 3
    assert set(cliques.loc[0, "members"]) == {
        "B-cells m0",
        "Cancer Epithelial m0",
        "MSI m0",
    }
    assert graph.nodes[(0, 0)]["graph_cohesion"] == 0.2
    assert graph.nodes[(0, 0)]["display_size"] == 2160.0
    plt.close(fig)


def test_msi_network_returns_empty_outputs_when_no_edges_pass():
    group_names = ["B-cells", "MSI"]
    module_counts = [1, 1]
    affinity = _empty_nested(module_counts, 0.40)
    fdr = _empty_nested(module_counts, 0.01)

    fig, _, graph, edges, cliques = (
        plot_selected_multilayer_affinity_network(
            affinity=affinity,
            mutual_gsea_fdr=fdr,
            group_names=group_names,
            selected_modules_by_layer={name: "all" for name in group_names},
            module_quality_df=_module_quality(module_counts),
        )
    )

    assert graph.number_of_nodes() == 0
    assert graph.number_of_edges() == 0
    assert edges.empty
    assert cliques.empty
    plt.close(fig)


def test_msi_network_keeps_best_mean_clique_for_busy_node():
    group_names = ["B-cells", "Cancer Epithelial", "T-cells", "MSI"]
    module_counts = [2, 1, 1, 3]
    affinity = _empty_nested(module_counts, 0.0)
    fdr = _empty_nested(module_counts, 1.0)

    # Three distinct MSI cliques share T-cell m0. Their mean affinities are
    # 0.50, 0.70, and 0.60, so only the second clique should remain solid.
    clique_specs = [
        (((0, 0), (2, 0), (3, 0)), 0.50),
        (((0, 1), (2, 0), (3, 1)), 0.70),
        (((1, 0), (2, 0), (3, 2)), 0.60),
    ]
    for members, value in clique_specs:
        for (left, left_module), (right, right_module) in zip(
            (members[0], members[0], members[1]),
            (members[1], members[2], members[2]),
        ):
            _set_symmetric(
                affinity,
                left,
                left_module,
                right,
                right_module,
                value,
            )
            _set_symmetric(
                fdr,
                left,
                left_module,
                right,
                right_module,
                0.01,
            )

    fig, _, graph, edges, cliques = (
        plot_selected_multilayer_affinity_network(
            affinity=affinity,
            mutual_gsea_fdr=fdr,
            group_names=group_names,
            selected_modules_by_layer={name: "all" for name in group_names},
            module_quality_df=_module_quality(module_counts),
            keep_best_clique_for_busy_nodes=True,
            busy_node_min_cliques=3,
        )
    )

    assert graph.graph["candidate_msi_clique_count"] == 3
    assert graph.graph["displayed_msi_clique_count"] == 1
    assert graph.graph["busy_clique_nodes"] == ((2, 0),)
    assert len(cliques) == 1
    assert set(cliques.loc[0, "members"]) == {
        "B-cells m1",
        "T-cells m0",
        "MSI m1",
    }
    assert edges["edge_type"].value_counts().to_dict() == {
        "MSI direct pair only": 4,
        "MSI-containing maximal clique": 3,
    }
    plt.close(fig)


def test_all_pairs_network_has_no_anchor_and_gates_on_cohesion():
    from interlace.pl import plot_all_pairs_affinity_network

    group_names = ["B-cells", "T-cells", "MSI"]
    module_counts = [2, 2, 2]
    affinity = _empty_nested(module_counts, 0.0)
    fdr = _empty_nested(module_counts, 1.0)
    # A pair that does not involve MSI is kept, unlike in the anchored plot.
    _set_symmetric(affinity, 0, 1, 1, 1, 0.70)
    _set_symmetric(fdr, 0, 1, 1, 1, 0.01)
    kwargs = dict(
        affinity=affinity,
        mutual_gsea_fdr=fdr,
        group_names=group_names,
        selected_modules_by_layer={name: "all" for name in group_names},
        module_quality_df=_module_quality(module_counts),
    )

    fig, _, graph, edges, cliques = plot_all_pairs_affinity_network(**kwargs)
    assert set(graph.nodes) == {(0, 1), (1, 1)}
    assert edges["edge_type"].tolist() == ["direct pair only"]
    assert cliques.empty
    plt.close(fig)

    # Module 1 has cohesion 0.3 in _module_quality; a stricter gate removes it.
    fig, _, graph, _, _ = plot_all_pairs_affinity_network(
        **kwargs, min_graph_cohesion=0.5
    )
    assert graph.number_of_nodes() == 0
    plt.close(fig)

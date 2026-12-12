import numpy as np

from interlace.tl import find_multilayer_module_cliques


def _nested_pair_matrices(n_layers, n_modules, fill):
    matrices = [[None] * n_layers for _ in range(n_layers)]
    for left in range(n_layers):
        for right in range(left + 1, n_layers):
            matrix = np.full((n_modules, n_modules), fill, dtype=float)
            matrices[left][right] = matrix
            matrices[right][left] = matrix.T
    return matrices


def test_find_multilayer_module_cliques_requires_every_pairwise_edge():
    n_layers = 3
    n_modules = 2
    group_names = ["A", "B", "C"]
    qs = [
        np.asarray(
            [
                [1.0, 0.0],
                [1.0, 0.0],
                [0.0, 1.0],
                [0.0, 1.0],
            ]
        )
        for _ in range(n_layers)
    ]
    adjacency = np.asarray(
        [
            [0.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 0.0],
        ]
    )
    adjacencies = [adjacency.copy() for _ in range(n_layers)]

    affinity = _nested_pair_matrices(n_layers, n_modules, 0.0)
    nes = _nested_pair_matrices(n_layers, n_modules, 0.0)
    fdr = _nested_pair_matrices(n_layers, n_modules, 1.0)
    for left in range(n_layers):
        for right in range(left + 1, n_layers):
            affinity[left][right][0, 0] = 0.8
            nes[left][right][0, 0] = 2.0
            fdr[left][right][0, 0] = 0.001
            affinity[right][left] = affinity[left][right].T
            nes[right][left] = nes[left][right].T
            fdr[right][left] = fdr[left][right].T

    # Module 1 has a three-node cycle with one missing pair, so it is not a
    # three-layer clique under the all-pairs requirement.
    for left, right in ((0, 1), (1, 2)):
        affinity[left][right][1, 1] = 0.9
        nes[left][right][1, 1] = 2.2
        fdr[left][right][1, 1] = 0.001
        affinity[right][left] = affinity[left][right].T
        nes[right][left] = nes[left][right].T
        fdr[right][left] = fdr[left][right].T

    cliques, edges, quality = find_multilayer_module_cliques(
        affinity=affinity,
        mutual_gsea_nes=nes,
        mutual_gsea_fdr=fdr,
        adjacencies=adjacencies,
        qs=qs,
        group_names=group_names,
        min_graph_cohesion=0.5,
        min_cohesion_percentile=0.5,
    )

    assert len(cliques) == 1
    assert cliques.loc[0, "members"] == ("A m0", "B m0", "C m0")
    assert cliques.loc[0, "n_edges"] == 3
    assert np.isclose(cliques.loc[0, "min_affinity"], 0.8)
    assert len(edges) == 5
    assert edges["quality_pass"].all()
    assert np.allclose(quality["graph_cohesion"], 1.0)

    filtered_cliques, filtered_edges, filtered_quality = (
        find_multilayer_module_cliques(
            affinity=affinity,
            mutual_gsea_nes=nes,
            mutual_gsea_fdr=fdr,
            adjacencies=adjacencies,
            qs=qs,
            group_names=group_names,
            selected_modules_by_layer={
                "A": [0],
                "B": [0],
                "C": "all",
            },
            min_graph_cohesion=0.5,
        )
    )

    assert len(filtered_cliques) == 1
    assert len(filtered_edges) == 3
    assert filtered_cliques.loc[0, "members"] == (
        "A m0",
        "B m0",
        "C m0",
    )
    selected = filtered_quality.set_index(["layer", "module"])[
        "selected_for_search"
    ]
    assert bool(selected.loc[("A", 0)])
    assert not bool(selected.loc[("A", 1)])
    assert bool(selected.loc[("C", 1)])


def test_find_multilayer_module_cliques_keeps_only_maximal_cliques():
    n_layers = 4
    n_modules = 2
    group_names = ["A", "B", "C", "D"]
    qs = [np.eye(n_modules, dtype=float) for _ in range(n_layers)]
    adjacencies = [
        np.asarray([[0.0, 1.0], [1.0, 0.0]])
        for _ in range(n_layers)
    ]

    affinity = _nested_pair_matrices(n_layers, n_modules, 0.0)
    nes = _nested_pair_matrices(n_layers, n_modules, 0.0)
    fdr = _nested_pair_matrices(n_layers, n_modules, 1.0)

    # Module 0 forms one four-layer clique.
    for left in range(n_layers):
        for right in range(left + 1, n_layers):
            affinity[left][right][0, 0] = 0.8
            nes[left][right][0, 0] = 2.0
            fdr[left][right][0, 0] = 0.001
            affinity[right][left] = affinity[left][right].T
            nes[right][left] = nes[left][right].T
            fdr[right][left] = fdr[left][right].T

    # Module 1 forms an independent two-layer clique.
    affinity[0][1][1, 1] = 0.7
    nes[0][1][1, 1] = 1.8
    fdr[0][1][1, 1] = 0.01
    affinity[1][0] = affinity[0][1].T
    nes[1][0] = nes[0][1].T
    fdr[1][0] = fdr[0][1].T

    cliques, _, _ = find_multilayer_module_cliques(
        affinity=affinity,
        mutual_gsea_nes=nes,
        mutual_gsea_fdr=fdr,
        adjacencies=adjacencies,
        qs=qs,
        group_names=group_names,
        min_graph_cohesion=0.0,
        min_layers=2,
        maximal_only=True,
    )

    assert len(cliques) == 2
    assert set(cliques["members"]) == {
        ("A m0", "B m0", "C m0", "D m0"),
        ("A m1", "B m1"),
    }

    all_cliques, _, _ = find_multilayer_module_cliques(
        affinity=affinity,
        mutual_gsea_nes=nes,
        mutual_gsea_fdr=fdr,
        adjacencies=adjacencies,
        qs=qs,
        group_names=group_names,
        min_graph_cohesion=0.0,
        min_layers=2,
        maximal_only=False,
    )

    # K4 contributes 6 pairs, 4 triples, and 1 quartet, plus the independent
    # module-1 pair.
    assert len(all_cliques) == 12

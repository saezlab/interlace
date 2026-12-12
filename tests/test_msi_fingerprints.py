import pytest

pytest.importorskip("rdkit")

import numpy as np
import pandas as pd

from interlace.pp.msi import (
    build_candidate_fingerprints,
    build_candidate_similarity_matrix,
    build_ranked_msi_graph,
    find_peak_positions,
    fixed_count_fingerprint_matrix,
)


def _example_inputs():
    annotation = pd.DataFrame(
        {
            "annotation_index": [10, 12, 15],
            "feature_id": ["a", "b", "c"],
            "MSI m/z": [100.0, 200.0, 300.0],
        }
    )
    structure_cache = pd.DataFrame(
        {
            "annotation_index": [10, 10, 12, 15],
            "resolution_status": ["resolved", "resolved", "resolved", "unresolved"],
            "canonical_smiles": ["CCO", "OCC", "CCN", ""],
            "source_database": ["A", "B", "A", "A"],
            "source_id": ["1", "2", "3", "4"],
        }
    )
    return annotation, structure_cache


def test_noncontiguous_annotation_indices_remain_row_aligned():
    annotation, structure_cache = _example_inputs()
    candidates = build_candidate_fingerprints(
        annotation,
        structure_cache,
        radius=3,
        fp_size=128,
    )

    # OCC and CCO canonicalize to the same structure and are deduplicated.
    assert [len(candidates.fixed_count[index]) for index in (10, 12, 15)] == [1, 1, 0]

    filtered_annotation = annotation.iloc[[0, 2]].reset_index(drop=True)
    filtered_candidates = candidates.subset([10, 15])
    matrix, missing = fixed_count_fingerprint_matrix(
        filtered_annotation,
        filtered_candidates.fixed_count,
        fp_size=128,
    )

    assert matrix.shape == (2, 128)
    assert matrix[0].sum() > 0
    assert matrix[1].sum() == 0
    assert missing == [15]


def test_similarity_graph_and_peak_lookup():
    annotation, structure_cache = _example_inputs()
    candidates = build_candidate_fingerprints(
        annotation,
        structure_cache,
        radius=3,
        fp_size=128,
    )
    similarity = build_candidate_similarity_matrix(candidates, top_k=3)

    assert similarity.shape == (3, 3)
    assert np.allclose(similarity, similarity.T)
    assert np.allclose(np.diag(similarity), [1.0, 1.0, 0.0])

    adjacency, ranked, qc = build_ranked_msi_graph(
        similarity,
        k=1,
        repair_isolates=False,
    )
    assert adjacency.shape == similarity.shape
    assert ranked.shape == similarity.shape
    assert qc["isolates"] == 1

    positions, mz_column = find_peak_positions(
        annotation,
        {"peak b": 200.0},
        mz_tolerance=1e-8,
    )
    assert positions.tolist() == [1]
    assert mz_column == "MSI m/z"

"""Checks of the graph-construction helpers."""

import numpy as np

from interlace import pp


def test_graph_from_similarity_is_symmetric_without_isolated_nodes():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 12))
    S = np.corrcoef(X).astype(np.float32)
    A = np.asarray(pp.graph_from_similarity(S, k=5))
    assert A.shape == (40, 40)
    np.testing.assert_allclose(A, A.T)
    assert np.all(np.diag(A) == 0)
    assert ((A > 0).sum(axis=1) >= 1).all()


def test_section_aware_knn_never_links_sections():
    rng = np.random.default_rng(0)
    coords = rng.random((30, 2))
    sections = np.repeat(["s1", "s2"], 15)
    W = pp.section_aware_spatial_knn(coords, sections, k=4, row_norm=True)
    W = W.toarray() if hasattr(W, "toarray") else np.asarray(W)
    assert np.allclose(W[:15, 15:], 0) and np.allclose(W[15:, :15], 0)
    np.testing.assert_allclose(W.sum(axis=1), 1.0, rtol=1e-5)

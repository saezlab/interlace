"""section_aware_spatial_knn: block-diagonal graph and the max_dist_factor cut."""

import numpy as np

import interlace as il


def _hex_grid(n_rows=6, n_cols=6, spacing=1.0):
    xy = [((c + 0.5 * (r % 2)) * spacing, r * spacing * np.sqrt(3) / 2)
          for r in range(n_rows) for c in range(n_cols)]
    return np.asarray(xy)


def test_sections_are_not_linked():
    xy = np.vstack([_hex_grid(), _hex_grid()])
    sections = np.repeat(["s1", "s2"], len(xy) // 2)
    W = il.pp.section_aware_spatial_knn(xy, sections, k=6).tocoo()
    assert np.all(sections[W.row] == sections[W.col])
    np.testing.assert_allclose(np.asarray(W.sum(axis=1)).ravel(), 1.0, rtol=1e-6)


def test_max_dist_factor_keeps_first_ring_only():
    xy = _hex_grid()
    sections = np.zeros(len(xy), dtype=int)
    W_all = il.pp.section_aware_spatial_knn(xy, sections, k=6, row_norm=False).tocoo()
    W_cut = il.pp.section_aware_spatial_knn(xy, sections, k=6, row_norm=False,
                                            max_dist_factor=1.5).tocoo()
    dist = lambda W: np.linalg.norm(xy[W.row] - xy[W.col], axis=1)  # noqa: E731
    assert dist(W_cut).max() <= 1.0 + 1e-9          # only direct neighbours
    assert dist(W_all).max() > 1.5                  # edge spots reach further without the cut
    assert W_cut.nnz < W_all.nnz
    # interior spots keep all six neighbours
    assert np.bincount(W_cut.row, minlength=len(xy)).max() == 6

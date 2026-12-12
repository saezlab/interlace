"""Checks of the cross-layer module association matrices."""

import numpy as np

from interlace import tl


def _profiles(seed=0, n_spots=120):
    rng = np.random.default_rng(seed)
    shared = rng.normal(size=n_spots)
    a = np.column_stack([shared, rng.normal(size=n_spots)]).astype(np.float32)
    b = np.column_stack(
        [rng.normal(size=n_spots), shared + 0.1 * rng.normal(size=n_spots), -shared]
    ).astype(np.float32)
    return [a, b]


def test_pearson_matrices_shapes_and_values():
    profiles = _profiles()
    r, p, n = tl.pearson_assoc_matrices(profiles, thr=0)
    assert r[0][0] is None and r[1][1] is None
    assert r[0][1].shape == (2, 3) and r[1][0].shape == (3, 2)
    np.testing.assert_allclose(r[0][1], r[1][0].T, rtol=1e-6)
    expected = np.corrcoef(profiles[0][:, 0], profiles[1][:, 1])[0, 1]
    np.testing.assert_allclose(r[0][1][0, 1], expected, rtol=1e-5)
    assert r[0][1][0, 2] < -0.99
    assert (n[0][1] == 120).all()


def test_cooccurrence_is_mirrored_between_directions():
    out = tl.cooccurrence_assoc_matrices(_profiles(), abundance_quantile=None)
    for matrices in out:
        np.testing.assert_array_equal(matrices[0][1], matrices[1][0].T)


def test_gsea_respects_pairs_and_is_seeded():
    profiles = _profiles()
    kwargs = dict(pairs=[(0, 1)], abundance_quantile=None, n_perm=50, seed=3)
    first = tl.gsea_assoc_matrices(profiles, **kwargs)
    second = tl.gsea_assoc_matrices(profiles, **kwargs)
    es, nes, pvalue, nspot, nhit = first
    assert es[1][0] is None and es[0][1].shape == (2, 3)
    np.testing.assert_array_equal(nes[0][1], second[1][0][1])
    assert es[0][1][0, 1] > es[0][1][0, 2]

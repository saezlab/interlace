import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

pytest.importorskip("PyComplexHeatmap")
import interlace as il


def _nested(a_b):
    return [[None, a_b], [a_b.T, None]]


def _inputs():
    rng = np.random.default_rng(0)
    sim = rng.normal(size=(4, 5))
    fdr = np.full((4, 5), 0.5)
    fdr[0, 1] = 0.0005
    marks = np.zeros((4, 5), dtype=bool)
    marks[2, 3] = True
    sim[0, 1] = 1.0
    return sim, fdr, marks


def test_marks_drawn_as_symbol():
    sim, _, marks = _inputs()
    _, _, data, annot = il.pl.plot_cross_layer_correspondence(
        _nested(sim), ["A", "B"], [0], [1], marks=_nested(marks), annotation_mode="mark")
    plt.close("all")
    assert data.shape == (4, 5)
    assert (annot == "●").to_numpy().sum() == 1 and annot.loc["A m2", "B m3"] == "●"


def test_fdr_stars_and_deprecated_names():
    sim, fdr, _ = _inputs()
    _, _, _, annot = il.pl.plot_cross_layer_correspondence(
        _nested(sim), ["A", "B"], [0], [1], effect=_nested(sim), fdr=_nested(fdr), annotation_mode="fdr")
    plt.close("all")
    assert annot.loc["A m0", "B m1"] == "***" and (annot != "").to_numpy().sum() == 1
    with pytest.warns(DeprecationWarning):
        _, _, _, old = il.pl.plot_cross_layer_correspondence(
            _nested(sim), ["A", "B"], [0], [1], gsea_nes=_nested(sim), gsea_fdr=_nested(fdr))
    plt.close("all")
    assert old.equals(annot)


def test_mark_mode_requires_marks():
    sim, _, _ = _inputs()
    with pytest.raises(ValueError):
        il.pl.plot_cross_layer_correspondence(_nested(sim), ["A", "B"], [0], [1], annotation_mode="mark")

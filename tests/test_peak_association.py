import numpy as np
import pandas as pd

from interlace.tl.peak_association import (
    _make_abundance_keep_mask,
    _make_spatial_blocks,
    _positive_one_sided_p,
    _residualize_against_pc1,
    _standardize,
    compare_abundance_matched_peak_associations,
)


def test_abundance_mask_uses_only_the_eligible_population():
    abundance = np.arange(10, dtype=float)
    eligible = np.array(
        [False, False, True, True, True, True, True, True, False, False]
    )

    keep, cutoff = _make_abundance_keep_mask(
        abundance,
        eligible_mask=eligible,
        keep_q=0.5,
    )

    assert cutoff == 4.5
    assert np.flatnonzero(keep).tolist() == [5, 6, 7]


def test_spatial_blocks_cover_rectangular_grid():
    x, y = np.meshgrid(np.arange(6), np.arange(6))
    coordinates = np.column_stack([x.ravel(), y.ravel()])
    blocks = _make_spatial_blocks(coordinates, n_bins=6)
    assert blocks.shape == (36,)
    assert len(np.unique(blocks)) == 36


def test_one_sided_p_and_pc1_residualization():
    assert _positive_one_sided_p(1.0, 0.10) == 0.05
    assert _positive_one_sided_p(-1.0, 0.10) == 0.95

    pc1 = np.arange(10, dtype=float)
    residual = _residualize_against_pc1(2.0 * pc1 + 3.0, pc1)
    assert np.nanmax(np.abs(residual)) < 1e-12

    standardized = _standardize(np.arange(5, dtype=float), "test")
    assert np.isclose(standardized.mean(), 0.0)
    assert np.isclose(standardized.std(), 1.0)


def test_abundance_matched_comparison_does_not_intersect_cell_types():
    rng = np.random.default_rng(7)
    n_spots = 80

    class DummyAdata:
        pass

    adata = DummyAdata()
    adata.n_obs = n_spots
    adata.obs_names = pd.Index([f"spot_{i}" for i in range(n_spots)])
    adata.obs = pd.DataFrame(
        {
            "annotation": ["Tumor"] * 40 + ["Other"] * 40,
            "sample_id": ["section_1"] * n_spots,
            "t0": rng.normal(size=n_spots),
            "c0": rng.normal(size=n_spots),
        },
        index=adata.obs_names,
    )
    x, y = np.meshgrid(np.arange(10), np.arange(8))
    adata.obsm = {"spatial": np.column_stack([x.ravel(), y.ravel()])}

    msi_peak_matrix = np.column_stack([
        0.4 * adata.obs["t0"].to_numpy() + rng.normal(size=n_spots),
        0.4 * adata.obs["c0"].to_numpy() + rng.normal(size=n_spots),
    ])
    msi_module_table = pd.DataFrame(
        {
            "module": [27, 27],
            "Name": ["peak_a", "peak_b"],
            "Observed m/z": [700.1, 720.2],
        }
    )
    raw_abundance = {
        "T-cells": rng.uniform(size=n_spots),
        "Cancer Epithelial": rng.uniform(size=n_spots),
    }
    profile_mappings = {
        "mean_noPC1": {
            "T-cells": ["t0"],
            "Cancer Epithelial": ["c0"],
        }
    }

    result = compare_abundance_matched_peak_associations(
        adata=adata,
        msi_peak_matrix=msi_peak_matrix,
        msi_module_table=msi_module_table,
        raw_abundance=raw_abundance,
        msi_row_total=rng.uniform(10, 20, size=n_spots),
        profile_mappings=profile_mappings,
        selected_msi_modules=[27],
        predictor_modules=[
            ("T-cells", 0),
            ("Cancer Epithelial", 0),
        ],
        profile_kind="mean_noPC1",
        section_value="section_1",
        tumor_only=False,
        n_spatial_bins=3,
        remove_msi_pc1=False,
        abundance_keep_q=0.5,
    )

    matched = result["matched_results"]
    assert set(result["group_runs"]) == {
        "T-cells",
        "Cancer Epithelial",
    }
    assert len(matched) == 4
    assert (
        matched["predictor_group"]
        == matched["abundance_filter_group"]
    ).all()
    assert matched["n_spots"].max() < n_spots

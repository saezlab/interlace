"""SVD node features from spatial matrices (used by the simulation benchmark; MuData route: ``pp.build_xs``)."""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import TruncatedSVD

from interlace._utils import to_dense_float32
from interlace.pp.spatial import (
    zscore_columns,
)


def build_xs_from_xsp(
    Xsp_by_group,
    n_components=32,
    random_state=0,
):
    output = {}

    for group, Xsp in Xsp_by_group.items():
        X = to_dense_float32(Xsp)

        feature_by_spot = zscore_columns(X).T

        dimension = min(
            int(n_components),
            feature_by_spot.shape[0],
            feature_by_spot.shape[1],
        )

        output[group] = TruncatedSVD(
            n_components=dimension,
            random_state=random_state,
        ).fit_transform(feature_by_spot).astype(np.float32)

    return output


__all__ = [
    "build_xs_from_xsp",
]

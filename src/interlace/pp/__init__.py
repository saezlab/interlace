"""Preprocessing: build feature graphs, spatial graphs, cross-layer similarities and model inputs.

MSI fingerprint utilities live in ``interlace.pp.msi`` (requires RDKit) and are not imported here."""

from interlace.pp.graphs import (
    ensure_min_degree_one,
    graph_from_similarity,
    mutual_topk,
    positive_tie_aware_ranks,
)
from interlace.pp.spatial import (
    restrict_spatial_graph,
    section_aware_spatial_knn,
    weighted_corr_matrix,
    weighted_spatial_cross_similarity,
    zscore_columns,
)
from interlace.pp.receptor import (
    cdr3_identity_matrix,
    esm_vj_balanced_similarity,
    igh_esm_balanced_graph,
    igh_sequence_graph,
    igh_sequence_similarity,
    load_full_families,
    receptor_graph,
    subset_anndata_to_obs,
)
from interlace._utils import read_pickle
from interlace.pp.inputs import build_xs_from_xsp
from interlace.pp.multilayer import (
    add_association,
    association_graph,
    build_adj,
    build_s_sim,
    build_xs,
    build_xsp,
    coexpression,
    correct_xsp,
    esm_similarity,
    sequence_similarity,
    cross_similarity,
    inputs_from_mudata,
    spot_graph,
)

__all__ = [
    # MuData route (one modality per layer)
    "add_association",
    "association_graph",
    "build_adj",
    "build_s_sim",
    "build_xs",
    "build_xsp",
    "coexpression",
    "esm_similarity",
    "sequence_similarity",
    "correct_xsp",
    "cross_similarity",
    "inputs_from_mudata",
    "spot_graph",
    # building blocks
    "read_pickle",
    "build_xs_from_xsp",
    "cdr3_identity_matrix",
    "ensure_min_degree_one",
    "esm_vj_balanced_similarity",
    "graph_from_similarity",
    "igh_esm_balanced_graph",
    "igh_sequence_graph",
    "igh_sequence_similarity",
    "load_full_families",
    "mutual_topk",
    "positive_tie_aware_ranks",
    "receptor_graph",
    "restrict_spatial_graph",
    "section_aware_spatial_knn",
    "subset_anndata_to_obs",
    "weighted_corr_matrix",
    "weighted_spatial_cross_similarity",
    "zscore_columns",
]

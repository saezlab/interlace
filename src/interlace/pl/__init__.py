"""Plotting."""

from interlace.pl.embedding import (
    embed_graph,
    plot_embedding_2d,
    plot_embedding_2d_highlight,
    plot_embedding_2d_q_label,
    plot_module_density,
    reduce_to_2d,
)
from interlace.pl.spatial import (
    build_spatial_knn_graph,
    plot_jaccard_box_by_group,
    plot_module_section_with_annot,
    plot_module_profiles_on_section,
    spatial,
    spot_data,
)
from interlace.pl.correspondence import (
    plot_cross_layer_correspondence,
    plot_module_cell_subset_correlation,
)
from interlace.pl.network import (
    plot_all_pairs_affinity_network,
    plot_selected_multilayer_affinity_network,
)

__all__ = [
    "build_spatial_knn_graph",
    "embed_graph",
    "plot_all_pairs_affinity_network",
    "plot_cross_layer_correspondence",
    "plot_embedding_2d",
    "plot_embedding_2d_highlight",
    "plot_embedding_2d_q_label",
    "plot_jaccard_box_by_group",
    "plot_module_cell_subset_correlation",
    "plot_module_density",
    "plot_module_section_with_annot",
    "plot_module_profiles_on_section",
    "plot_selected_multilayer_affinity_network",
    "reduce_to_2d",
    "spatial",
    "spot_data",
]

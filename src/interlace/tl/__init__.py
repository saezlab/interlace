"""Tools: module summaries, cross-layer association statistics and spatial null models.

MSI peak-association models live in ``interlace.tl.peak_association`` and are not imported here."""

from interlace.tl.association import (
    adjust_assoc_pvals,
    adjust_gsea_pvals,
    cooccurrence_assoc_matrices,
    gsea_assoc_matrices,
    pearson_assoc_matrices,
)
from interlace.tl.modules import (
    CELL_SUBSET_TO_LINEAGE,
    add_mean_no_pc1_to_obs,
    add_module_profiles_to_obs,
    cluster_graph_density,
    compute_layer_umaps,
    find_multilayer_module_cliques,
    module_cell_subset_correlation,
    module_graph_cohesion,
    qs_to_labels,
    rank_clusters_by_quality,
    select_modules_by_layer,
)
from interlace.tl.cohesion import (
    module_cohesion,
    morans_i,
    reliable_modules,
)
from interlace.tl.msr import (
    mem_bases,
    module_affinity_test,
    msr_surrogate,
    msr_test,
)
from interlace.tl.clone_set import (
    clone_set_test,
    detection_strata,
    module_ovr,
    pair_stats,
)
from interlace.tl.lee import lee_local
from interlace.tl.hh import (
    calculate_mutual_hh_significance,
    hh_fdr,
    mask_fdr_by_positive_excess,
)

__all__ = [
    "CELL_SUBSET_TO_LINEAGE",
    "add_mean_no_pc1_to_obs",
    "add_module_profiles_to_obs",
    "adjust_assoc_pvals",
    "adjust_gsea_pvals",
    "calculate_mutual_hh_significance",
    "clone_set_test",
    "cluster_graph_density",
    "compute_layer_umaps",
    "cooccurrence_assoc_matrices",
    "detection_strata",
    "find_multilayer_module_cliques",
    "gsea_assoc_matrices",
    "hh_fdr",
    "lee_local",
    "mask_fdr_by_positive_excess",
    "mem_bases",
    "module_cohesion",
    "morans_i",
    "reliable_modules",
    "module_affinity_test",
    "module_cell_subset_correlation",
    "module_graph_cohesion",
    "module_ovr",
    "msr_surrogate",
    "msr_test",
    "pair_stats",
    "pearson_assoc_matrices",
    "qs_to_labels",
    "rank_clusters_by_quality",
    "select_modules_by_layer",
]

# Changelog

## 0.1.0 (unreleased)

- `tl.lee_local(x, y, coords, sections=None, k=6)`: Lee's L (Lee 2001), computed separately in each section
  (binary k-NN weights, each spot its own neighbour, rows standardised; means and global L within the
  section). Returns a per-spot table (`local`, `z`, `x_lag`, `y_lag`, `quadrant` HH/LL/HL/LH, `n_neighbours`)
  and {section: global L}.
- `tl.hh_fdr(mdata, model, result, pairs, fdr_scope=..., mask_nonpositive=...)`: HH significance of the module
  pairs of the given layer pairs from a run's MuData (wraps `calculate_mutual_hh_significance`); returns
  ({"A|B": FDR}, {"A|B": HH excess}).
- `pl.plot_cross_layer_correspondence`: `gsea_nes` / `gsea_fdr` renamed to `effect` / `fdr` (old names still
  accepted, with a DeprecationWarning; `annotation_mode="nes"` is now `"effect"`); new `marks` (boolean module
  pairs, e.g. the main matches of `result.ot_coupling`) drawn as `mark_symbol` (●) with `annotation_mode="mark"`.
- `pp.sequence_similarity(mod, w_v=0.35, w_j=0.15, w_cdr3=0.5, v_family=0.5)`: sequence similarity of the
  clonotypes of a receptor modality (same V gene / V family, same J gene, CDR3 1 - normalised Levenshtein
  distance), as a DataFrame for `pp.add_association`.
- `pp.esm_similarity(mod)`: Pearson correlation of the clonotypes' embeddings (`varm["esm_mean_vj"]`) of a
  receptor modality, as a DataFrame for `pp.add_association`.
- `io.ovr(mdata, layer, module=None)`: module OVR profiles of a run (`obsm["interlace_ovr"]`; computed from
  `interlace_xsp` / `interlace_q` for runs written without it).
- Removed `pl.lee_local_no_squidpy` and `pl.add_and_plot_lee_local_no_squidpy`: use `tl.lee_local` and
  `pl.spatial`. (They centred all sections together and left the spot itself out of its neighbourhood.)
- `io` module: `load_model` (checkpoints with or without `model_kwargs`, checked against the inputs),
  `write_results` (results of a run in the MuData), `read_pairs` / `pairs_to_dict`, `module_usage`,
  `dense`, `anndata_io`.
- `pl.spot_data(coords, sections)`: AnnData of spot coordinates for `pl.spatial`.
- `pl.spatial(data, color, section=...)`: spots of one section as circles (scanpy `pl.embedding`),
  continuous values (colour bar, `vcenter`) or categories (palette, order), NaN spots grey, optional ring
  around `outline` spots; spot size follows the spot spacing in data units.
- **Input format: filtered MuData.** One modality per layer; feature associations in
  `varp["association"]`, optional spot weights in `obs["interlace_weight"]`. Four builders write the
  model inputs back into the MuData: `pp.build_adj`, `pp.build_xsp`, `pp.build_xs`, `pp.build_s_sim`;
  `InterlaceInputs.from_mudata` collects them. Helpers `pp.coexpression`, `pp.add_association`.
  `mudata` is now a dependency.
- `InterlaceResult` no longer has `cross_evidence` and `module_score` (not used downstream); the module
  score is still available as `model.module_score` after `predict`.
- `tl.module_cohesion(inputs, result, mdata)`: per-module cohesion comparable across layers (AUC of
  within- vs between-module association, degree-corrected lift with a label-permutation test, Moran's I
  of the module score); `tl.reliable_modules` keeps the modules that pass one set of thresholds in all
  layers.
- `tl.module_affinity_test(inputs, result)`: Moran spectral randomisation test of the learned module
  affinities (any layer pairs), with BH FDR.
- `pl.plot_cross_layer_correspondence`: the legend now lists `+` (FDR < 0.1), which was drawn but not
  explained.
- Tutorial 2 (`docs/tutorials/02_breast_tumour_gex_msi.ipynb`): breast tumour GEX + MSI from a MuData.
- Removed the previous input route: `pp.assemble_model_inputs`, `pp.build_xsp_legacy` (and the old
  `pp.build_xsp(adata_sp, igh, trb, ...)` call), `pp.load_c2l_correlation_graphs`, `pp.load_c2l_graphs`,
  `pp.build_abundance`, `pp.build_cross_similarities`, `pp.high_abundance_mask`,
  `pp.keep_active_features`, `pp.transform_nonnegative`; and the unused helpers `_utils.robust_limits`,
  `pl.embedding._to_dense_if_small`. Use the MuData builders. Tutorial 1 still uses the removed route and
  is to be ported.
- Renamed `alpha` to `lam_assign` (weight of the module-assignment loss). `alpha=` still works with a
  `DeprecationWarning`; checkpoints saved with `alpha` load unchanged.
- `INTERLACE(..., abundance_quantile_scope="section")`: the high-abundance spot cutoff of the module
  affinity is computed within each section (default `"pooled"`, unchanged).
- `pp.section_aware_spatial_knn(..., max_dist_factor=)`: drops k-NN edges longer than that multiple of
  the spot spacing (default `None`, unchanged).

- First packaged version, reorganized from the `INTERLACE_demo` research folder.
- `interlace.INTERLACE` gains `fit`, `predict`, `save`, `load`; `c_mode` and `seed`
  are constructor arguments. The network itself (`InterlaceCore`) is unchanged.
- `InterlaceInputs` / `InterlaceResult` containers.
- `pp`, `tl`, `pl` namespaces replace `demo_utils.py`, `demo_visualization.py`,
  `vis_plots.py` and the standalone test scripts.
- Fixed: `pl.plot_jaccard_box_by_group(save=True)` referenced an undefined
  `BENCHMARK_DIR`; it now requires `fig_dir`.
- Removed: the duplicate `vis_plots.plot_embedding_2d` (use `pl.plot_embedding_2d`).
- Merged duplicate helpers: `tl.peak_association._to_dense_numpy` and `data._numpy`
  now use `_utils.to_numpy`; the two affinity-network plots share
  `_layer_index_from_key` / `_infer_module_count`.
- `pl.plot_selected_multilayer_affinity_network` and
  `pl.plot_all_pairs_affinity_network` are now thin wrappers around one shared
  implementation (`pl.network._plot_affinity_network`); outputs are unchanged.
- `tl.gsea_assoc_matrices`, `tl.cooccurrence_assoc_matrices` and
  `tl.pearson_assoc_matrices` share one layer-pair / module-pair loop; outputs
  are unchanged.
- Removed `c_mode="ot"` and `c_mode="ot_evidence"`. Supported modes are
  `"ot_unbalanced"` (now the default) and `"affinity"`; results for these two
  are unchanged. Loading a checkpoint trained with a removed mode raises an error.
- Renamed `pl.plot_module_ovr_section_with_follicle` to `pl.plot_module_section_with_annot`.

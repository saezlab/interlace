# INTERLACE

INTERLACE finds modules in several feature graphs at once and aligns the
modules across layers using their spatial co-localization. A layer can be any
spatially measured feature set with a graph between its features, for example
gene programmes of different cell lineages, B-cell and T-cell receptor clones,
or annotated metabolites from mass spectrometry imaging (MSI). Each layer is a
graph autoencoder. Modules of different layers are matched with unbalanced
optimal transport on their spatial affinity, and feature-level signed
cross-layer similarities pull co-localized features into corresponding modules
and keep negatively associated ones apart.

<p align="center">
  <img src="docs/image/interlace_overview.png" width="800" alt="INTERLACE overview">
</p>

> Status: `0.1.0`, pre-release. The API may still change.

## Installation

```bash
git clone https://github.com/<user>/interlace.git
cd interlace
pip install -e .            # core
pip install -e ".[plot]"    # + PyComplexHeatmap heatmaps and UMAP
pip install -e ".[msi]"     # + RDKit for MSI fingerprint graphs
```

Python 3.10 or newer. Install PyTorch first if you need a specific CUDA build.

## Quick start

```python
import mudata as md
import interlace as il

mdata = md.read_h5mu("filtered.h5mu")   # one modality per layer, see "Inputs"

# 1-4: build the model inputs (results are stored in mdata)
il.pp.build_adj(mdata, k=60)                                   # feature graphs from varp["association"]
il.pp.build_xsp(mdata, correction="zscore")                    # spatial feature matrices
il.pp.build_xs(mdata, n_components=32)                         # node features
il.pp.build_s_sim(mdata, keep_q=0.5, k=6)                      # cross-layer similarity + spot graph
inputs = il.InterlaceInputs.from_mudata(mdata)

# train
model = il.INTERLACE(
    dims=[[16, 8]] * inputs.n_layers,
    n_clusters=[10, 8, 8, 20, 10],
    x_dim=inputs.x_dim,
    c_mode="ot_unbalanced",
    lam_cross=1, lam_cohesion=1, lam_assign=1, ot_iters=30, detach_ot=False,
    seed=42,
).to("cuda")                      # or leave on CPU
model.fit(inputs)                 # Adam, early stopping

# results
result = model.predict(inputs)
result.labels                     # module label per feature, one array per layer
result.correspondence[0][3]       # module map from layer 0 to layer 3
result.module_ovr                 # spatial module profiles (spots x modules)

model.save("model.pt")
model = il.INTERLACE.load("model.pt")
```

## Inputs

A **filtered MuData**: one modality per INTERLACE layer, all modalities on the same spots in the same
order. Features are already selected.

| Where | What |
|---|---|
| `mdata[layer].X` | spatial abundance of every feature (spots x features) |
| `mdata[layer].varp["association"]` | feature x feature association: correlation, structural similarity, ... (symmetric; positive part used) |
| `mdata[layer].obs["interlace_weight"]` | optional per-spot abundance weight of the layer (e.g. cell-type proportion); 1 if missing |
| `mdata.obsm["spatial"]` | spot coordinates |
| `mdata.obs["section"]` | tissue section of every spot (optional) |

`varp` is subset together with `var`, so the association matrix stays aligned with the features when
a layer is filtered.

**Association matrices** are the user's choice, because they depend on the modality. Helpers for
common cases:

- `il.pp.coexpression(X, genes)`: gene x gene Pearson correlation over single cells (e.g. the scRNA
  cells of one cell type), and `il.pp.add_association(mdata, layer, frame)` to store it aligned to `var`;
- `il.pp.msi`: structural (Tanimoto) similarity of annotated MSI peaks (needs RDKit);
- `il.pp.igh_sequence_similarity`, `il.pp.cdr3_identity_matrix`: receptor sequence similarity.

### The four builders

| Function | Result | Stored in |
|---|---|---|
| `pp.build_adj(mdata, k=, repair_isolates=)` | rank-based mutual top-k feature graph | `mdata[layer].varp["interlace_adj"]` |
| `pp.build_xsp(mdata, correction=, covariates=)` | spatial features; per section `"none"`, `"zscore"`, `"regress"` (covariates from `mdata.obs`) or `"spot_center"` | `mdata[layer].layers["interlace_xsp"]` |
| `pp.build_xs(mdata, n_components=)` | truncated SVD of the spatial profiles | `mdata[layer].varm["interlace_xs"]` |
| `pp.build_s_sim(mdata, keep_q=, scope=, k=, max_dist_factor=)` | signed spatial-lag correlation of every layer pair; section-aware spot graph | `mdata.uns["interlace"]["s_sim"]`, `mdata.obsp["interlace_spot_W"]` |

Every setting can be one value or a `{layer: value}` dict. `il.InterlaceInputs.from_mudata(mdata)`
collects the results.

## Tutorials

| Notebook | Data |
|---|---|
| `docs/tutorials/02_breast_tumour_gex_msi.ipynb` | breast tumour BC_515, Section 2: cell-type gene programmes and MSI lipids; association matrices, the four builders, training, module affinity test, spatial maps |

## Alignment modes (`c_mode`)

| Mode | Correspondence between modules |
|---|---|
| `"ot_unbalanced"` (default) | Sinkhorn optimal transport with relaxed marginals (`unbalanced_tau`); one module may map to several modules of another layer |
| `"affinity"` | no OT, row-normalized affinity (ablation control) |

## Package layout

| Namespace | Contents |
|---|---|
| `il.INTERLACE` | model: `fit`, `predict`, `save`, `load` |
| `il.pp` | MuData builders (`build_adj`, `build_xsp`, `build_xs`, `build_s_sim`), association helpers, spatial graphs |
| `il.tl` | module summaries, GSEA / Pearson / co-occurrence association, HH, MSR (`module_affinity_test`) and clone-set tests |
| `il.pl` | embeddings, spatial module maps, correspondence heatmaps, affinity networks |
| `il.pp.msi`, `il.tl.peak_association` | MSI extensions |

## Tests

```bash
pip install -e ".[dev]"
pytest
```

## Citation

Manuscript in preparation.

## License

To be added before the repository is made public.

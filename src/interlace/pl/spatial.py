"""Spatial plots of module profiles and local Lee statistics."""

from __future__ import annotations

from pathlib import Path
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np
import scanpy as sc
import scipy.sparse as sp
import seaborn as sns


def plot_module_profiles_on_section(
    adata_sp,
    plot_keys,
    section,
    section_col="section",
    follicle_col="Follicle",
    spatial_key="spatial",
    cmap="coolwarm",
    spot_size=19,
    vmin="p0",
    vmax="p100",
    ncols=3,
    follicle_edgecolor="black",
    follicle_linewidth=0.8,
    follicle_circle_size=20,
):
    """Plot module profiles on one section and outline annotated follicles."""
    import scanpy as sc

    if isinstance(plot_keys, str):
        plot_keys = [plot_keys]
    plot_keys = list(plot_keys)
    missing = [
        key
        for key in plot_keys
        if key not in adata_sp.obs.columns
    ]
    if missing:
        raise KeyError(f"Missing spatial profile columns: {missing}")

    keep = (
        adata_sp.obs[section_col].astype(str).to_numpy()
        == str(section)
    )
    if not np.any(keep):
        raise ValueError(f"No spots found for section {section!r}")
    ad_sec = adata_sp[keep].copy()

    fig = sc.pl.spatial(
        ad_sec,
        color=plot_keys,
        cmap=cmap,
        frameon=False,
        ncols=ncols,
        spot_size=spot_size,
        vmin=vmin,
        vmax=vmax,
        show=False,
        return_fig=True,
    )

    if (
        follicle_col is not None
        and follicle_col in ad_sec.obs.columns
    ):
        follicle = ad_sec.obs[follicle_col]
        follicle_text = follicle.astype(str).to_numpy()
        follicle_mask = (
            follicle.notna().to_numpy()
            & ~np.isin(
                follicle_text,
                ["NA", "nan", "None", "non-follicle"],
            )
        )
        coordinates = np.asarray(ad_sec.obsm[spatial_key])
        for ax in fig.axes:
            if ax.get_title() in plot_keys:
                ax.scatter(
                    coordinates[follicle_mask, 0],
                    coordinates[follicle_mask, 1],
                    s=follicle_circle_size,
                    facecolors="none",
                    edgecolors=follicle_edgecolor,
                    linewidths=follicle_linewidth,
                    zorder=20,
                )
    return fig


def build_spatial_knn_graph(adata, n_neighbors=6, coord_key="spatial", out_key="spatial_connectivities"):
    from sklearn.neighbors import NearestNeighbors

    if coord_key not in adata.obsm:
        raise KeyError(f"adata.obsm['{coord_key}'] not found. Cannot build spatial graph.")

    coords = np.asarray(adata.obsm[coord_key], dtype=np.float64)
    n = coords.shape[0]
    k = min(int(n_neighbors), max(n - 1, 1))

    nn = NearestNeighbors(n_neighbors=k + 1, algorithm="auto").fit(coords)
    dists, idx = nn.kneighbors(coords)  # includes self at position 0

    rows = np.repeat(np.arange(n), k)
    cols = idx[:, 1:].reshape(-1)  # drop self
    data = np.ones_like(cols, dtype=np.float32)

    W = sp.csr_matrix((data, (rows, cols)), shape=(n, n))
    W = W.maximum(W.T)
    W.setdiag(0)
    W.eliminate_zeros()

    adata.obsp[out_key] = W
    return W


def plot_module_section_with_annot(
    adata_sp,
    plot_keys=None,
    section=17,
    ct=None,
    module_id=None,
    prefix="ovr",
    cmap="RdBu_r",
    spot_size=18,
    vmin=None,
    vmax=None,
    vcenter=None,
    ncols=4,
    anno_col="Follicle",
    anno_value=None,
    anno_edgecolor="gray",
    anno_linewidth=0.8,
    anno_circle_size=18,
    anno_alpha=0.9,
    section_col="section",
    spatial_key="spatial",
    na_color="lightgray",
    frameon=True,
    show=True,
):
    """
    Plot module profiles on one section and outline annotated spots.

    Supports:
      1. plot_keys=[obs_col1, obs_col2, ...]
      2. ct="B_cells", module_id=3
         -> uses obs column: f"{prefix}:{ct} module {module_id}"

    ``vmin``/``vmax`` accept numbers or percentiles such as ``"p1"``; set
    ``vcenter=0`` for a diverging colormap whose midpoint (white) is exactly 0.
    Spots with NaN values are drawn in ``na_color``.

    Spots are outlined according to the annotation column ``anno_col``
    (e.g. ``"Follicle"``). If ``anno_value`` is None, every spot with a
    non-null annotation other than ``"NA"`` is outlined; otherwise only spots
    where ``adata_sp.obs[anno_col].astype(str) == str(anno_value)``.
    """

    if plot_keys is None:
        if ct is None or module_id is None:
            raise ValueError(
                "Provide either plot_keys, or both ct and module_id."
            )
        plot_keys = [f"{prefix}:{ct} module {module_id}"]

    elif isinstance(plot_keys, str):
        plot_keys = [plot_keys]

    else:
        plot_keys = list(plot_keys)

    missing = [k for k in plot_keys if k not in adata_sp.obs.columns]
    if missing:
        raise KeyError(f"These plot_keys are not in adata_sp.obs: {missing}")

    if section_col not in adata_sp.obs.columns:
        raise KeyError(f"section_col={section_col!r} is not in adata_sp.obs")
    if spatial_key not in adata_sp.obsm:
        raise KeyError(f"spatial_key={spatial_key!r} is not in adata_sp.obsm")

    section_mask = adata_sp.obs[section_col].astype(str).to_numpy() == str(section)
    if section_mask.sum() == 0:
        raise ValueError(f"No spots found for {section_col} == {section!r}")

    ad_sec = adata_sp[section_mask].copy()

    if anno_col in ad_sec.obs.columns:
        vals = ad_sec.obs[anno_col]
        vals_str = vals.astype(str).to_numpy()
        if anno_value is None:
            mask_anno = vals.notna().to_numpy() & (vals_str != "NA")
        else:
            mask_anno = vals.notna().to_numpy() & (vals_str == str(anno_value))
    else:
        mask_anno = np.zeros(ad_sec.n_obs, dtype=bool)

    coords = np.asarray(ad_sec.obsm[spatial_key], dtype=float)
    x = coords[:, 0]
    y = coords[:, 1]

    plot_output = sc.pl.spatial(
        ad_sec,
        color=plot_keys,
        cmap=cmap,
        spot_size=spot_size,
        vmin=vmin,
        vmax=vmax,
        vcenter=vcenter,
        ncols=ncols,
        na_color=na_color,
        frameon=frameon,
        show=False,
        return_fig=True,
    )

    if hasattr(plot_output, "axes"):
        fig = plot_output
        plot_axes = fig.axes
    else:
        plot_axes = np.atleast_1d(plot_output).ravel().tolist()
        if not plot_axes:
            raise RuntimeError("scanpy.pl.spatial returned no axes")
        fig = plot_axes[0].figure

    for ax in plot_axes:
        if ax.get_title() in plot_keys:
            ax.scatter(
                x[mask_anno],
                y[mask_anno],
                s=anno_circle_size,
                facecolors="none",
                edgecolors=anno_edgecolor,
                linewidths=anno_linewidth,
                alpha=anno_alpha,
                zorder=20,
            )

    if show:
        plt.show()
    return fig


def plot_jaccard_box_by_group(
    recovery_df,
    methods=("Leiden_spatial_graph", "MEFISTO_spatial"),
    highlight_modules=None,
    save=True,
    fig_dir=None,
    figsize=None,
    legend_fontsize=12,
):
    """
    Plot module-level Jaccard distributions by cell type with methods shown as colors.

    highlight_modules:
        list of tuples, e.g.
        [("B_cells", 3), ("T_cells", 9), ("IGH", 12)]
    figsize:
        tuple of (width, height). If None, size is inferred from the number of groups.
    legend_fontsize:
        Font size for legend labels.
    """
    if recovery_df.empty:
        print("recovery_df is empty")
        return

    if highlight_modules is None:
        highlight_modules = []

    highlight_set = {(str(g), int(m)) for g, m in highlight_modules}

    df = recovery_df.copy()
    df["group"] = df["group"].astype(str)
    df["our_module"] = df["our_module"].astype(int)
    df["is_highlight"] = [
        (g, m) in highlight_set
        for g, m in zip(df["group"], df["our_module"])
    ]
    df["module_label"] = (
        df["group"]
        + " module "
        + df["our_module"].astype(str)
        + " (n="
        + df["our_module_size"].astype(int).astype(str)
        + ")"
    )

    group_order = (
        df[["group"]]
        .drop_duplicates()
        ["group"]
        .tolist()
    )

    method_order = [method for method in methods if method in set(df["method"])]
    missing_methods = [method for method in methods if method not in set(df["method"])]
    for method in missing_methods:
        print(f"No rows for method={method}")
    if not method_order:
        print("No rows for requested methods")
        return

    sub = df[df["method"].isin(method_order)].copy()
    palette = dict(zip(method_order, sns.color_palette("Set2", n_colors=len(method_order))))

    if figsize is None:
        figsize = (max(3.5, 0.9 * len(group_order)), 3.8)

    plt.figure(figsize=figsize)

    ax = sns.boxplot(
        data=sub,
        x="group",
        y="jaccard",
        hue="method",
        order=group_order,
        hue_order=method_order,
        palette=palette,
        width=0.72,
        fliersize=0,
        linewidth=1.2,
    )

    sns.stripplot(
        data=sub[~sub["is_highlight"]],
        x="group",
        y="jaccard",
        hue="method",
        order=group_order,
        hue_order=method_order,
        palette=palette,
        dodge=True,
        size=3.5,
        alpha=0.55,
        jitter=0.16,
        ax=ax,
    )

    hi = sub[sub["is_highlight"]].copy()
    if not hi.empty:
        group_to_x = {g: i for i, g in enumerate(group_order)}
        method_to_i = {m: i for i, m in enumerate(method_order)}
        hue_width = 0.72
        step = hue_width / max(len(method_order), 1)
        first_offset = -hue_width / 2 + step / 2

        for _, r in hi.iterrows():
            x = group_to_x[r["group"]] + first_offset + step * method_to_i[r["method"]]
            y = r["jaccard"]
            label = f"{int(r['our_module'])}"
            ax.scatter(
                x,
                y,
                color="#d62728",
                edgecolor="black",
                linewidth=0.8,
                s=35,
                zorder=10,
            )
            ax.text(
                x + 0.03,
                y + 0.01,
                label,
                color="#d62728",
                fontsize=10,
                fontweight="bold",
                ha="left",
                va="bottom",
                zorder=11,
            )

    ax.set_xlabel("")
    ax.set_ylabel("Jaccard with best method cluster", fontsize=12)
    ax.set_ylim(-0.02, min(1.02, max(0.2, sub["jaccard"].max() + 0.12)))
    ax.tick_params(axis="x", rotation=0)
    ax.tick_params(axis="both", labelsize=12)
    ax.legend(
        handles=[
            Patch(facecolor=palette[method], edgecolor="black", label=method)
            for method in method_order
        ],
        title="",
        fontsize=legend_fontsize,
        frameon=False,
        loc="best",
    )
    sns.despine()
    plt.tight_layout()

    if save:
        if fig_dir is None:
            raise ValueError("fig_dir is required when save=True")
        out_dir = Path(fig_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / "jaccard_box_by_group_methods.png"
        plt.savefig(out, dpi=300, bbox_inches="tight")
        print("saved:", out)

    plt.show()
    return ax.figure


def _spacing(coords):
    """Median nearest-neighbour distance of the spots (the spot spacing)."""
    from scipy.spatial import cKDTree

    return float(np.median(cKDTree(coords).query(coords, k=2)[0][:, 1]))


def _as_circles(ax, collection, diameter, **kwargs):
    """Replace a scatter collection by circles of a fixed diameter in data units (they keep touching
    whatever the figure size or layout), with the same colours and order."""
    from matplotlib.collections import EllipseCollection

    collection.update_scalarmappable()
    offsets = np.asarray(collection.get_offsets())
    n = len(offsets)
    face = kwargs.pop("facecolors", collection.get_facecolors())
    circles = EllipseCollection(np.full(n, diameter), np.full(n, diameter), np.zeros(n), units="xy",
                                offsets=offsets, offset_transform=ax.transData, facecolors=face,
                                zorder=collection.get_zorder(), **kwargs)
    collection.remove()
    ax.add_collection(circles)
    return circles


def _values(data, color):
    """Per-spot values of ``color``: an obs column, a var name (AnnData) or a 1-D array."""
    if isinstance(color, str):
        if color in data.obs:
            return data.obs[color].to_numpy()
        if hasattr(data, "var_names") and color in data.var_names:
            X = data[:, color].X
            return np.asarray(X.toarray() if sp.issparse(X) else X).ravel()
        raise KeyError(f"{color!r} is neither an obs column nor a var name")
    values = color.to_numpy() if hasattr(color, "to_numpy") else np.asarray(color)
    if values.shape[0] != data.n_obs:
        raise ValueError(f"color has {values.shape[0]} values for {data.n_obs} spots")
    return values


def spot_data(coords, sections=None, section_key="section"):
    """AnnData of spot coordinates (``obsm["spatial"]``) and sections (``obs[section_key]``), for
    ``spatial`` when the values are plain arrays."""
    import anndata as ad
    import pandas as pd

    coords = np.asarray(coords, dtype=float)
    obs = pd.DataFrame(index=pd.RangeIndex(len(coords)).astype(str))
    if sections is not None:
        obs[section_key] = np.asarray(sections).astype(str)
    spots = ad.AnnData(obs=obs)
    spots.obsm["spatial"] = coords
    return spots


def spatial(
    data,
    color,
    *,
    section=None,
    section_key="section",
    basis="spatial",
    ax=None,
    cmap="viridis",
    vmin=None,
    vmax=None,
    vcenter=None,
    palette=None,
    order=None,
    na_color="#d9d8d4",
    outline=None,
    outline_color="#9a9994",
    outline_width=0.6,
    spot_scale=0.8,
    title=None,
    colorbar_label=None,
    legend_loc="right margin",
    fontsize=None,
    figsize=(5, 5),
    invert_y=True,
    **kwargs,
):
    """Spots of one section as circles, coloured by a value or a category (``scanpy.pl.embedding``).

    data
        AnnData or MuData with ``obsm[basis]`` (spot coordinates) and ``obs[section_key]``.
    color
        obs column, var name (AnnData) or one value per spot. Numbers give a colour bar, strings /
        categoricals a legend; NaN spots are drawn in ``na_color`` (use NaN for spots to leave grey).
    section
        Section to draw (all spots if None).
    vmin, vmax, vcenter
        Colour limits as in scanpy (numbers or ``"p99"``-style percentiles); ``vcenter`` (e.g. 0) maps a
        value to the middle colour of a diverging ``cmap``.
    palette, order
        Category colours ({category: colour} or a list) and category order.
    outline
        Boolean per spot: these spots get a hollow ``outline_color`` ring (e.g. tumour or niche spots).
    spot_scale
        Circle diameter as a fraction of the spot spacing.
    colorbar_label
        Label of the colour bar (continuous values).
    **kwargs
        Passed to ``scanpy.pl.embedding`` (e.g. ``legend_fontsize``, ``sort_order``).

    Returns the axes.
    """
    import anndata as ad
    import pandas as pd

    values = _values(data, color)
    coords = np.asarray(data.obsm[basis], dtype=float)[:, :2]
    keep = np.ones(data.n_obs, dtype=bool)
    if section is not None:
        keep = data.obs[section_key].astype(str).to_numpy() == str(section)
        if not keep.any():
            raise ValueError(f"no spots of section {section!r} in obs[{section_key!r}]")
    values, coords = values[keep], coords[keep]
    categorical = isinstance(values.dtype, pd.CategoricalDtype) or values.dtype.kind in "OUSb"
    if categorical:
        series = pd.Series(values, dtype="object").where(pd.notna(values), None).astype("category")
        cats = [c for c in (order if order is not None else series.cat.categories) if c in set(series.dropna())]
        series = series.cat.set_categories(cats)
        if isinstance(palette, dict):
            palette = [palette[c] for c in cats]
        column = series.to_numpy()
        column = pd.Categorical(column, categories=cats)
    else:
        column = np.asarray(values, dtype=float)
    spots = ad.AnnData(obs=pd.DataFrame({"value": column}, index=pd.RangeIndex(len(column)).astype(str)))
    spots.obsm["spatial"] = coords

    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    fig = ax.figure
    pad = np.ptp(coords, axis=0).max() * 0.02
    xlim = (coords[:, 0].min() - pad, coords[:, 0].max() + pad)
    ylim = (coords[:, 1].min() - pad, coords[:, 1].max() + pad)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    before = set(fig.axes)
    sc.pl.embedding(
        spots, basis="spatial", color="value", ax=ax, show=False, size=1.0, cmap=cmap, vmin=vmin, vmax=vmax,
        vcenter=vcenter, palette=palette if categorical else None, na_color=na_color, frameon=False,
        title=title if title is not None else "", legend_loc=legend_loc, marker="o", linewidth=0,
        **({"na_in_legend": False} if categorical else {}), **kwargs,
    )
    ax.set_xlim(*xlim)
    ax.set_ylim(*(ylim[::-1] if invert_y else ylim))
    ax.set_aspect("equal")
    # spots as circles of spot_scale x the spot spacing, in data units
    diameter = spot_scale * _spacing(coords)
    for collection in list(ax.collections):
        _as_circles(ax, collection, diameter, linewidths=0)
    if outline is not None:
        ring = np.asarray(outline, dtype=bool)[keep]
        rings = ax.scatter(coords[ring, 0], coords[ring, 1], s=1, zorder=3)
        _as_circles(ax, rings, diameter, facecolors="none", edgecolors=outline_color, linewidths=outline_width)
    ax.set_xlabel("")
    ax.set_ylabel("")
    cbar_axes = [a for a in fig.axes if a not in before]
    if fontsize is not None:
        ax.title.set_fontsize(fontsize)
        for a in cbar_axes:
            a.tick_params(labelsize=fontsize - 2)
    if colorbar_label and cbar_axes:
        cbar_axes[-1].set_ylabel(colorbar_label, fontsize=None if fontsize is None else fontsize - 1)
    return ax


__all__ = [
    "spatial",
    "spot_data",
    "build_spatial_knn_graph",
    "plot_jaccard_box_by_group",
    "plot_module_section_with_annot",
    "plot_module_profiles_on_section",
]

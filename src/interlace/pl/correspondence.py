"""Cross-layer module correspondence heatmaps."""

from __future__ import annotations

import re
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from interlace._utils import (
    to_numpy,
)
from interlace.tl.modules import (
    module_cell_subset_correlation,
)


def _significance_symbols(
    score,
    nes=None,
    fdr=None,
    thr = 0,
    score_thr = 0
):
    annotation = np.full(score.shape, "", dtype=object)
    if fdr is None:
        return annotation
    keep = score > score_thr
    if nes is not None:
        keep &= nes > thr
    annotation[keep & (fdr < 0.1)] = "+"
    annotation[keep & (fdr < 0.05)] = "*"
    annotation[keep & (fdr < 0.01)] = "**"
    annotation[keep & (fdr < 0.001)] = "***"
    return annotation


def plot_cross_layer_correspondence(
    sim,
    group_names,
    i_list,
    j_list,
    row_modules=None,
    col_modules_by_j=None,
    name_map=None,
    effect=None,
    fdr=None,
    thr = 0,
    nes_thr = 0,
    row_cluster=True,
    col_cluster=True,
    cmap="Vik",
    figsize=(7, 5),
    annotation_fontsize=9,
    annotation_mode="fdr",
    pearson_decimals=2,
    show_fdr_legend=True,
    module_name_map=None,
    column_label_rotation=0,
    column_label_fontsize=10,
    row_label_fontsize=10,
    column_title_position="bottom",
    row_label_side="right",
    row_title_side="left",
    marks=None,
    mark_symbol="●",
    mark_label="main UOT match",
    gsea_nes=None,
    gsea_fdr=None,
):
    """Plot correspondence scores annotated by FDR stars, effect values or marks.

    ``sim``, ``effect``, ``fdr`` and ``marks`` are nested ``[i][j]`` matrices (source layer i x target
    layer j, modules x modules).

    effect
        Effect size per module pair (e.g. ``result.cross_affinity`` or the HH excess). With
        ``annotation_mode="fdr"`` stars are only drawn where ``effect > thr``; with
        ``annotation_mode="effect"`` its values are written in the cells.
    fdr
        FDR per module pair (e.g. ``il.io.read_pairs(hh_fdr, layers)``): ``+`` < 0.1, ``*`` < 0.05,
        ``**`` < 0.01, ``***`` < 0.001, where ``sim > nes_thr`` (and ``effect > thr`` if given).
    marks
        Boolean per module pair (e.g. the main UOT matches of ``result.ot_coupling``); with
        ``annotation_mode="mark"`` the marked cells get ``mark_symbol``, explained by ``mark_label``
        in the title.
    gsea_nes, gsea_fdr
        Deprecated names of ``effect`` and ``fdr``.

    ``module_name_map`` may map each layer name to a mapping from integer
    module IDs to short biological labels, for example::

        {
            "B_cells": {8: "AID/SHM", 4: "G2/M"},
            "T_cells": {0: "Tfh"},
        }

    Named modules are displayed as ``m8: AID/SHM``.  Layer names remain in
    the split headers.  ``column_label_rotation`` controls only the module
    labels at the bottom of the heatmap.  ``column_title_position``
    ("bottom" or "top") places the target-layer titles below the module
    labels or above the heatmap.  ``row_label_side`` ("left" or "right")
    places the row module labels, and ``row_title_side`` the source-layer
    titles (B cell, T cell, ...), on that side of the heatmap.
    """
    import PyComplexHeatmap as pch
    from matplotlib.transforms import Bbox

    for old, new, value in (("gsea_nes", "effect", gsea_nes), ("gsea_fdr", "fdr", gsea_fdr)):
        if value is not None:
            warnings.warn(f"{old} is deprecated; use {new}", DeprecationWarning, stacklevel=2)
    effect = gsea_nes if effect is None else effect
    fdr = gsea_fdr if fdr is None else fdr
    if annotation_mode == "nes":
        annotation_mode = "effect"

    if isinstance(i_list, int):
        i_list = [i_list]
    if isinstance(j_list, int):
        j_list = [j_list]
    name_map = {} if name_map is None else dict(name_map)
    module_name_map = (
        {} if module_name_map is None else dict(module_name_map)
    )
    if annotation_mode not in {"fdr", "effect", "pearson", "mark", None}:
        raise ValueError(
            "annotation_mode must be 'fdr', 'effect', 'pearson', 'mark', or None"
        )
    if annotation_mode == "mark" and marks is None:
        raise ValueError("annotation_mode='mark' requires marks")

    def _full_module_label(group, display_name, module):
        layer_names = module_name_map.get(group, {})
        biological_name = layer_names.get(
            int(module),
            layer_names.get(str(int(module))),
        )
        base = f"{display_name} m{int(module)}"
        if biological_name is None or str(biological_name).strip() == "":
            return base
        return f"{base}: {str(biological_name).strip()}"

    column_indices = {}
    column_names = []
    column_groups = []
    column_group_order = []
    for target in j_list:
        first_source = i_list[0]
        n_columns = to_numpy(sim[first_source][target]).shape[1]
        if (
            col_modules_by_j is None
            or target not in col_modules_by_j
        ):
            indices = np.arange(n_columns, dtype=int)
        else:
            indices = np.asarray(
                col_modules_by_j[target],
                dtype=int,
            )
        column_indices[target] = indices
        display_name = name_map.get(
            group_names[target],
            group_names[target],
        )
        column_group_order.append(display_name)
        column_names.extend(
            [
                _full_module_label(
                    group_names[target],
                    display_name,
                    module,
                )
                for module in indices
            ]
        )
        column_groups.extend([display_name] * len(indices))

    data_blocks = []
    annotation_blocks = []
    row_names = []
    row_groups = []
    row_group_order = []
    for source in i_list:
        n_rows = to_numpy(sim[source][j_list[0]]).shape[0]
        if row_modules is None or source not in row_modules:
            row_indices = np.arange(n_rows, dtype=int)
        else:
            row_indices = np.asarray(
                row_modules[source],
                dtype=int,
            )
        display_name = name_map.get(
            group_names[source],
            group_names[source],
        )
        row_group_order.append(display_name)
        row_names.extend(
            [
                _full_module_label(
                    group_names[source],
                    display_name,
                    module,
                )
                for module in row_indices
            ]
        )
        row_groups.extend([display_name] * len(row_indices))

        source_blocks = []
        source_annotations = []
        for target in j_list:
            target_indices = column_indices[target]
            score = to_numpy(sim[source][target])[
                np.ix_(row_indices, target_indices)
            ]
            source_blocks.append(score)

            def _block(nested, name, dtype=float):
                if nested is None:
                    return None
                if nested[source][target] is None:
                    raise ValueError(
                        f"{name} was not computed for pair ({source}, {target})"
                    )
                return np.asarray(nested[source][target], dtype=dtype)[
                    np.ix_(row_indices, target_indices)
                ]

            effect_block = _block(effect, "effect")
            fdr_block = _block(fdr, "fdr")
            if annotation_mode == "effect":
                if effect_block is None:
                    raise ValueError(
                        "annotation_mode='effect' requires effect"
                    )
                annotation = np.full(
                    effect_block.shape, "", dtype=object
                )
                finite = np.isfinite(effect_block)
                annotation[finite] = [
                    f"{value:.{int(pearson_decimals)}f}"
                    for value in effect_block[finite]
                ]
            elif annotation_mode == "mark":
                annotation = np.where(
                    _block(marks, "marks", dtype=bool), mark_symbol, ""
                ).astype(object)
            elif annotation_mode == "fdr":
                annotation = _significance_symbols(
                    score,
                    nes=effect_block,
                    fdr=fdr_block,
                    thr=thr,
                    score_thr= nes_thr
                )
            else:
                annotation = np.full(score.shape, "", dtype=object)
            source_annotations.append(annotation)

        data_blocks.append(np.concatenate(source_blocks, axis=1))
        annotation_blocks.append(
            np.concatenate(source_annotations, axis=1)
        )

    data = np.concatenate(data_blocks, axis=0)
    annotation = np.concatenate(annotation_blocks, axis=0)
    data_df = pd.DataFrame(
        data,
        index=row_names,
        columns=column_names,
    )
    annotation_df = pd.DataFrame(
        annotation,
        index=row_names,
        columns=column_names,
    )

    row_split = None
    if len(row_group_order) >= 1:
        row_split = pd.Series(
            row_groups,
            index=row_names,
            name="Source layer",
        )
    column_split = None
    if len(column_group_order) >= 1:
        column_split = pd.Series(
            column_groups,
            index=column_names,
            name="Target layer",
        )

    plt.figure(figsize=figsize)
    heatmap = pch.ClusterMapPlotter(
        data=data_df,
        annot=annotation_df,
        fmt="",
        cmap=cmap,
        label="Cross-layer spatial affinity",
        row_cluster=row_cluster,
        col_cluster=col_cluster,
        row_dendrogram=False,
        col_dendrogram=False,
        row_split=row_split,
        col_split=column_split,
        row_split_order=row_group_order if row_split is not None else None,
        col_split_order=(
            column_group_order if column_split is not None else None
        ),
        show_rownames=True,
        show_colnames=True,
        row_names_side=row_label_side,
        linewidths=0.25,
        col_split_gap= 2,
        linecolor="white",
        annot_kws={
            "color": "black",
            "fontsize": annotation_fontsize,
        },
        verbose=0,
    )
    fig = plt.gcf()
    ax = heatmap.ax_heatmap

    def _short_module_label(label):
        match = re.search(r"(m\d+(?::.*)?)$", str(label))
        return match.group(1) if match else str(label)

    column_label_axes = []
    row_label_axes = []
    for label_axis in fig.axes:
        xlabels = [
            label.get_text()
            for label in label_axis.get_xticklabels()
        ]
        if any(
            re.search(r" m\d+(?::.*)?$", label)
            for label in xlabels
        ):
            column_label_axes.append(label_axis)
        short_xlabels = [
            _short_module_label(label)
            for label in xlabels
        ]
        if short_xlabels != xlabels:
            rotation = float(column_label_rotation)
            label_axis.set_xticklabels(
                short_xlabels,
                rotation=rotation,
                fontsize=column_label_fontsize,
                ha="right" if rotation else "center",
                rotation_mode="anchor",
            )
            label_axis.tick_params(axis="x", pad=3)

        ylabels = [
            label.get_text()
            for label in label_axis.get_yticklabels()
        ]
        if any(
            re.search(r" m\d+(?::.*)?$", label)
            for label in ylabels
        ):
            row_label_axes.append(label_axis)
        short_ylabels = [
            _short_module_label(label)
            for label in ylabels
        ]
        if short_ylabels != ylabels:
            label_axis.set_yticklabels(
                short_ylabels,
                rotation=0,
                fontsize=row_label_fontsize,
                va="center",
            )

    # With row_split, every column block has one heatmap axis per row block.
    # Group those axes by column block and keep the bottom-most (for labels
    # below) and top-most (for titles above) before matching block names.
    column_widths = {
        round(label_axis.get_position().x0, 4):
        label_axis.get_position().width
        for label_axis in column_label_axes
    }
    bottom_axis_by_column = {}
    top_axis_by_column = {}
    for label_axis in fig.axes:
        position = label_axis.get_position()
        key = round(position.x0, 4)
        if (
            key not in column_widths
            or abs(position.width - column_widths[key]) > 1e-4
        ):
            continue
        bottom = bottom_axis_by_column.get(key)
        if bottom is None or position.y0 < bottom.get_position().y0:
            bottom_axis_by_column[key] = label_axis
        top = top_axis_by_column.get(key)
        if top is None or position.y1 > top.get_position().y1:
            top_axis_by_column[key] = label_axis
    column_label_axes = [
        bottom_axis_by_column[key] for key in sorted(column_widths)
    ]
    column_top_axes = [
        top_axis_by_column[key] for key in sorted(column_widths)
    ]

    def _below_xticklabels(renderer):
        # Resolved at draw time so every title clears the lowest rotated or
        # long module label and all titles share one baseline.
        extents = [
            label.get_window_extent(renderer)
            for label_axis in column_label_axes
            for label in label_axis.get_xticklabels()
            if label.get_visible() and label.get_text()
        ]
        if not extents:
            extents = [
                label_axis.get_window_extent(renderer)
                for label_axis in column_label_axes
            ]
        return Bbox.union(extents)

    for label_axis, top_axis, group in zip(
        column_label_axes,
        column_top_axes,
        column_group_order,
    ):
        if column_title_position == "top":
            top_axis.text(
                0.5,
                1.02,
                group,
                transform=top_axis.transAxes,
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
                clip_on=False,
            )
        else:
            label_axis.annotate(
                group,
                xy=(0.5, 0.0),
                xycoords=(
                    label_axis.transAxes,
                    _below_xticklabels,
                ),
                xytext=(0, -4),
                textcoords="offset points",
                ha="center",
                va="top",
                fontsize=10,
                fontweight="bold",
                annotation_clip=False,
            )

    # With col_split, every row block may have one labelled axis per column
    # block; keep one per row block, and collect every heatmap axis of the
    # row blocks so the titles can clear both the cells and the labels.
    row_heights = {}
    outer_axis_by_row = {}
    for label_axis in row_label_axes:
        position = label_axis.get_position()
        key = round(position.y0, 4)
        row_heights[key] = position.height
        current = outer_axis_by_row.get(key)
        if current is None or position.x0 < current.get_position().x0:
            outer_axis_by_row[key] = label_axis
    row_label_axes = [
        outer_axis_by_row[key]
        for key in sorted(outer_axis_by_row, reverse=True)
    ]
    row_block_axes = [
        label_axis
        for label_axis in fig.axes
        if round(label_axis.get_position().y0, 4) in row_heights
        and abs(
            label_axis.get_position().height
            - row_heights[round(label_axis.get_position().y0, 4)]
        ) <= 1e-4
    ]
    row_title_left = row_title_side == "left"

    def _row_block_extent(renderer):
        # Resolved at draw time: union of the heatmap cells and the module
        # labels, so every row title clears whichever is outermost on its
        # side and all titles share one vertical line.
        extents = [
            label_axis.get_window_extent(renderer)
            for label_axis in row_block_axes
        ]
        extents.extend(
            label.get_window_extent(renderer)
            for label_axis in row_label_axes
            for label in label_axis.get_yticklabels()
            if label.get_visible() and label.get_text()
        )
        return Bbox.union(extents)

    for label_axis, group in zip(
        row_label_axes,
        row_group_order,
    ):
        label_axis.annotate(
            group,
            xy=(0.0 if row_title_left else 1.0, 0.5),
            xycoords=(_row_block_extent, label_axis.transAxes),
            xytext=(-4 if row_title_left else 4, 0),
            textcoords="offset points",
            ha="right" if row_title_left else "left",
            va="center",
            rotation=90,
            fontsize=10,
            fontweight="bold",
            annotation_clip=False,
        )
    ax.set_xlabel("Target-layer module")
    ax.set_ylabel("Source-layer module")
    if annotation_mode == "pearson":
        ax.set_title("Pearson correlation (r)", fontsize=10, pad=10)
    elif annotation_mode == "effect":
        ax.set_title("Effect size", fontsize=10, pad=10)
    elif annotation_mode == "mark":
        ax.set_title(f"{mark_symbol} {mark_label}", fontsize=10, pad=22)
    elif show_fdr_legend and fdr is not None:
        ax.set_title(
            "FDR: + < 0.1, * < 0.05, ** < 0.01, *** < 0.001 (positive scores only)",
            fontsize=10,
            pad=22,
        )
    return fig, ax, data_df, annotation_df


def plot_module_cell_subset_correlation(
    adata_sp,
    mean_no_pc1_keys_by_group,
    group_names,
    prop_key="prop",
    cell_subset_lineage=None,
    row_split_order=None,
    col_split_order=None,
    min_n=5,
    fdr_method="fdr_bh",
    cmap="Vik",
    figsize=(12, 8),
    annotation_fontsize=8,
):
    """Heatmap of module-vs-cell-subset Pearson r, FDR-starred.

    Rows = every module across ``group_names`` (split by source layer);
    columns = the 30 fine-grained C2L cell subsets in
    ``adata_sp.obsm[prop_key]`` (split by broad lineage via
    ``cell_subset_lineage`` / ``CELL_SUBSET_TO_LINEAGE``). See
    ``module_cell_subset_correlation`` for how the correlation itself is
    computed.
    """
    import PyComplexHeatmap as pch

    correlation_df, pvalue_df, fdr_df, row_split, col_split = (
        module_cell_subset_correlation(
            adata_sp,
            mean_no_pc1_keys_by_group,
            group_names,
            prop_key=prop_key,
            cell_subset_lineage=cell_subset_lineage,
            min_n=min_n,
            fdr_method=fdr_method,
        )
    )

    fdr_values = fdr_df.to_numpy()
    annotation = np.full(correlation_df.shape, "", dtype=object)
    annotation[fdr_values < 0.05] = "*"
    annotation[fdr_values < 0.01] = "**"
    annotation[fdr_values < 0.001] = "***"
    annotation_df = pd.DataFrame(
        annotation,
        index=correlation_df.index,
        columns=correlation_df.columns,
    )

    if row_split_order is None:
        row_split_order = list(dict.fromkeys(row_split))
    if col_split_order is None:
        col_split_order = list(dict.fromkeys(col_split))

    plt.figure(figsize=figsize)
    heatmap = pch.ClusterMapPlotter(
        data=correlation_df,
        annot=annotation_df,
        fmt="",
        cmap=cmap,
        label="Pearson r",
        row_cluster=True,
        col_cluster=True,
        row_dendrogram=False,
        col_dendrogram=False,
        row_split=row_split,
        col_split=col_split,
        row_split_order=row_split_order,
        col_split_order=col_split_order,
        show_rownames=True,
        show_colnames=True,
        linewidths=0.25,
        row_split_gap=2,
        col_split_gap=2,
        linecolor="white",
        annot_kws={
            "color": "black",
            "fontsize": annotation_fontsize,
        },
        verbose=0,
    )
    fig = plt.gcf()
    ax = heatmap.ax_heatmap
    ax.set_xlabel("Fine-grained cell subset")
    ax.set_ylabel("Module")
    ax.set_title(
        "FDR: * < 0.05, ** < 0.01, *** < 0.001",
        fontsize=10,
        pad=22,
    )
    return fig, ax, correlation_df, fdr_df


__all__ = [
    "plot_cross_layer_correspondence",
    "plot_module_cell_subset_correlation",
]

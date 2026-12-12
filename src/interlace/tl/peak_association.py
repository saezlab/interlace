"""Reusable spatial peak-association models and plotting helpers.

The notebook should contain only data/configuration objects and calls into this
module.  In particular, abundance-restricted analyses are performed one focal
cell type at a time; abundances from several cell types are never intersected."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor

from interlace._utils import to_numpy


def _positive_one_sided_p(beta, two_sided_p):
    """Convert a symmetric two-sided P value to H1: beta > 0."""
    if not np.isfinite(two_sided_p):
        return np.nan
    if beta > 0:
        return float(two_sided_p / 2.0)
    return float(1.0 - two_sided_p / 2.0)


def _calculate_vif(X):
    """Calculate VIF for every non-intercept design-matrix column."""
    values = X.to_numpy(dtype=float)
    return {
        column: float(variance_inflation_factor(values, column_index))
        for column_index, column in enumerate(X.columns)
        if column != "const"
    }


def _residualize_against_pc1(values, pc1_score, eps=1e-12):
    """Standardize one peak and regress out the MSI module-profile PC1."""
    values = np.asarray(values, dtype=np.float64)
    pc1_score = np.asarray(pc1_score, dtype=np.float64)
    output = np.full(len(values), np.nan, dtype=np.float64)
    keep = np.isfinite(values) & np.isfinite(pc1_score)
    if keep.sum() < 3:
        return output

    y = values[keep]
    pc1 = pc1_score[keep]
    y_std = np.std(y)
    pc1_std = np.std(pc1)
    if y_std < eps or pc1_std < eps:
        return output

    y_z = (y - np.mean(y)) / y_std
    pc1_z = (pc1 - np.mean(pc1)) / pc1_std
    slope = float(np.dot(pc1_z, y_z) / np.dot(pc1_z, pc1_z))
    output[keep] = y_z - slope * pc1_z
    return output


def _as_numpy_1d(value):
    """Convert an array, tensor, or Series into a 1D float array."""
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float64).reshape(-1)


def _module_label(group, module):
    return f"{group} m{int(module)}"


def _extract_module_profile(adata, profile_mapping, group, module):
    if group not in profile_mapping:
        raise KeyError(
            f"{group!r} is absent from the profile mapping. "
            f"Available groups: {list(profile_mapping)}"
        )
    module = int(module)
    available_keys = profile_mapping[group]
    if module < 0 or module >= len(available_keys):
        raise IndexError(
            f"{group}: module {module} is invalid; "
            f"available range is 0..{len(available_keys) - 1}"
        )
    obs_key = available_keys[module]
    if obs_key not in adata.obs:
        raise KeyError(f"{obs_key!r} is absent from adata.obs")
    values = adata.obs[obs_key].to_numpy(dtype=np.float64)
    return values, obs_key


def _standardize(values, label, eps=1e-12):
    values = np.asarray(values, dtype=np.float64)
    mean = np.nanmean(values)
    std = np.nanstd(values)
    if not np.isfinite(std) or std < eps:
        raise ValueError(f"{label!r} has zero or non-finite variance")
    return (values - mean) / std


def _make_spatial_blocks(coordinates, n_bins=6):
    """Divide two-dimensional tissue coordinates into rectangular blocks."""
    coordinates = np.asarray(coordinates, dtype=np.float64)
    if coordinates.ndim != 2 or coordinates.shape[1] != 2:
        raise ValueError("coordinates must have shape (n_spots, 2)")
    if int(n_bins) < 1:
        raise ValueError("n_bins must be at least 1")

    x_bin = pd.cut(
        coordinates[:, 0],
        bins=int(n_bins),
        labels=False,
        include_lowest=True,
        duplicates="drop",
    )
    y_bin = pd.cut(
        coordinates[:, 1],
        bins=int(n_bins),
        labels=False,
        include_lowest=True,
        duplicates="drop",
    )
    x_bin = np.asarray(x_bin, dtype=int)
    y_bin = np.asarray(y_bin, dtype=int)
    n_y = int(y_bin.max()) + 1
    return x_bin * n_y + y_bin


def _make_abundance_keep_mask(
    abundance,
    eligible_mask,
    keep_q,
):
    """Return a top-quantile abundance mask within the eligible population."""
    abundance = _as_numpy_1d(abundance)
    eligible_mask = np.asarray(eligible_mask, dtype=bool).reshape(-1)

    if abundance.shape[0] != eligible_mask.shape[0]:
        raise ValueError("abundance and eligible_mask must have equal length")

    keep_q = float(keep_q)
    if not 0.0 <= keep_q < 1.0:
        raise ValueError("keep_q must be in [0, 1)")

    finite_eligible = eligible_mask & np.isfinite(abundance)
    if not finite_eligible.any():
        raise ValueError("No finite eligible abundance values are available")

    cutoff = float(np.quantile(abundance[finite_eligible], keep_q))
    keep = finite_eligible & (abundance >= cutoff)
    return keep, cutoff


def _add_peak_association_fdr(
    result_df,
    predictor_names,
    fdr_alpha,
):
    """Add global and predictor-wise FDR columns to association results."""
    result_df = result_df.copy()
    if result_df.empty:
        return result_df

    result_df["fdr_positive_global"] = multipletests(
        result_df["p_positive"].to_numpy(),
        method="fdr_tsbh",
    )[1]
    result_df["fdr_two_sided_global"] = multipletests(
        result_df["p_two_sided"].to_numpy(),
        method="fdr_tsbh",
    )[1]
    result_df["fdr_positive_by_predictor"] = np.nan

    for predictor in predictor_names:
        predictor_mask = result_df["predictor"].eq(predictor)
        if not predictor_mask.any():
            continue
        result_df.loc[
            predictor_mask,
            "fdr_positive_by_predictor",
        ] = multipletests(
            result_df.loc[predictor_mask, "p_positive"].to_numpy(),
            method="fdr_bh",
        )[1]

    result_df["significant_independent_positive"] = (
        result_df["standardized_beta"].gt(0)
        & result_df["fdr_positive_global"].lt(float(fdr_alpha))
    )
    return result_df


def fit_selected_msi_peaks(
    *,
    adata,
    msi_peak_matrix,
    msi_module_table,
    raw_abundance,
    msi_row_total,
    profile_mappings,
    selected_msi_modules,
    predictor_modules,
    profile_kind="mean_noPC1",
    tumor_column="annotation",
    tumor_value="Tumor",
    section_column="sample_id",
    section_value=None,
    tumor_only=True,
    n_spatial_bins=6,
    remove_msi_pc1=False,
    fdr_alpha=0.05,
    q_msi=None,
    abundance_filter_group=None,
    abundance_keep_q=None,
    min_spots=10,
):
    """Fit conditional associations for every peak in selected MSI modules.

    The fitted model is::

        peak ~ selected module profiles
               + corresponding cell-type abundances
               + log(TIC)
               + tumor mask, unless tumor_only=True

    ``abundance_filter_group`` optionally restricts the analysis to the top
    abundance quantile of one focal cell type.  The cutoff is calculated after
    applying the section and tumor filters.  It must not be used to form an
    intersection across several cell types.

    Coefficients are conditional associations, not causal effects.
    """
    if profile_kind not in profile_mappings:
        raise KeyError(
            f"Unknown profile_kind {profile_kind!r}; "
            f"available: {list(profile_mappings)}"
        )
    profile_mapping = profile_mappings[profile_kind]

    n_spots = int(adata.n_obs)
    msi_peak_matrix = to_numpy(msi_peak_matrix).astype(
        np.float64,
        copy=False,
    )
    msi_module_table = msi_module_table.reset_index(drop=True).copy()

    if msi_peak_matrix.shape[0] != n_spots:
        raise ValueError(
            "msi_peak_matrix and adata have different numbers of spots: "
            f"{msi_peak_matrix.shape[0]} vs {n_spots}"
        )
    if msi_peak_matrix.shape[1] != len(msi_module_table):
        raise ValueError(
            "msi_peak_matrix columns do not match msi_module_table rows: "
            f"{msi_peak_matrix.shape[1]} vs {len(msi_module_table)}"
        )

    selected_msi_modules = [int(module) for module in selected_msi_modules]
    module_order = {
        module: order for order, module in enumerate(selected_msi_modules)
    }
    available_modules = set(msi_module_table["module"].astype(int).unique())
    missing_modules = [
        module
        for module in selected_msi_modules
        if module not in available_modules
    ]
    if missing_modules:
        raise ValueError(
            f"MSI modules are absent from msi_module_table: {missing_modules}"
        )

    selected_peak_indices = np.flatnonzero(
        msi_module_table["module"]
        .astype(int)
        .isin(selected_msi_modules)
        .to_numpy()
    )
    selected_peak_indices = sorted(
        selected_peak_indices,
        key=lambda feature_index: (
            module_order[
                int(msi_module_table.iloc[feature_index]["module"])
            ],
            int(feature_index),
        ),
    )

    base_frame = pd.DataFrame(index=adata.obs_names.copy())
    predictor_names = []
    predictor_obs_keys = {}
    predictor_metadata = {}

    for group, module in predictor_modules:
        group = str(group)
        module = int(module)
        values, obs_key = _extract_module_profile(
            adata=adata,
            profile_mapping=profile_mapping,
            group=group,
            module=module,
        )
        label = _module_label(group, module)
        if label in predictor_names:
            raise ValueError(f"Duplicate predictor module: {label}")
        base_frame[label] = values
        predictor_names.append(label)
        predictor_obs_keys[label] = obs_key
        predictor_metadata[label] = (group, module)

    if tumor_column not in adata.obs:
        raise KeyError(f"{tumor_column!r} is absent from adata.obs")
    tumor_mask = (
        adata.obs[tumor_column]
        .astype(str)
        .eq(str(tumor_value))
        .to_numpy()
    )
    base_frame["tumor_mask"] = tumor_mask.astype(float)

    abundance_groups = list(
        dict.fromkeys(
            str(group)
            for group, _ in predictor_modules
            if str(group) != "MSI"
        )
    )
    abundance_names = []
    abundance_arrays = {}
    for group in abundance_groups:
        if group not in raw_abundance:
            raise KeyError(f"{group!r} is absent from raw_abundance")
        abundance = _as_numpy_1d(raw_abundance[group])
        if len(abundance) != n_spots:
            raise ValueError(
                f"{group} abundance contains {len(abundance)} spots; "
                f"expected {n_spots}"
            )
        abundance_name = f"{group} abundance"
        base_frame[abundance_name] = abundance
        abundance_names.append(abundance_name)
        abundance_arrays[group] = abundance

    total_ion_intensity = _as_numpy_1d(msi_row_total)
    if len(total_ion_intensity) != n_spots:
        raise ValueError(
            "msi_row_total and adata have different numbers of spots"
        )
    base_frame["log_TIC"] = np.log1p(
        np.clip(total_ion_intensity, 0.0, None)
    )

    keep = np.ones(n_spots, dtype=bool)
    if section_value is not None:
        if section_column not in adata.obs:
            raise KeyError(f"{section_column!r} is absent from adata.obs")
        keep &= (
            adata.obs[section_column]
            .astype(str)
            .eq(str(section_value))
            .to_numpy()
        )
    if tumor_only:
        keep &= tumor_mask

    abundance_cutoff = np.nan
    if abundance_filter_group is not None:
        abundance_filter_group = str(abundance_filter_group)
        if abundance_filter_group not in abundance_arrays:
            raise KeyError(
                f"{abundance_filter_group!r} is not represented among "
                "predictor-module abundance covariates"
            )
        if abundance_keep_q is None:
            raise ValueError(
                "abundance_keep_q is required when "
                "abundance_filter_group is set"
            )
        keep, abundance_cutoff = _make_abundance_keep_mask(
            abundance_arrays[abundance_filter_group],
            eligible_mask=keep,
            keep_q=abundance_keep_q,
        )
        analysis_scope = (
            f"{abundance_filter_group} top "
            f"{100.0 * (1.0 - float(abundance_keep_q)):.0f}%"
        )
    else:
        if abundance_keep_q is not None:
            raise ValueError(
                "abundance_filter_group is required when "
                "abundance_keep_q is set"
            )
        analysis_scope = "all eligible spots"

    original_spot_indices = np.flatnonzero(keep)
    base_frame = base_frame.iloc[original_spot_indices].copy()
    coordinates = np.asarray(
        adata.obsm["spatial"],
        dtype=np.float64,
    )[original_spot_indices]

    covariate_names = predictor_names + abundance_names + ["log_TIC"]
    if not tumor_only:
        covariate_names.append("tumor_mask")

    finite_covariates = np.isfinite(
        base_frame[covariate_names].to_numpy(dtype=np.float64)
    ).all(axis=1)
    base_frame = base_frame.iloc[np.flatnonzero(finite_covariates)].copy()
    coordinates = coordinates[finite_covariates]
    original_spot_indices = original_spot_indices[finite_covariates]

    constant_covariates = [
        column
        for column in covariate_names
        if base_frame[column].nunique(dropna=True) <= 1
    ]
    covariate_names = [
        column
        for column in covariate_names
        if column not in constant_covariates
    ]
    missing_predictors = [
        predictor
        for predictor in predictor_names
        if predictor not in covariate_names
    ]
    if missing_predictors:
        raise ValueError(
            "Module predictors became constant after filtering: "
            f"{missing_predictors}"
        )

    required_n = max(int(min_spots), len(covariate_names) + 2)
    if len(base_frame) < required_n:
        raise ValueError(
            f"Only {len(base_frame)} spots remain for {analysis_scope}; "
            f"at least {required_n} are required"
        )

    for column in covariate_names:
        if column != "tumor_mask":
            base_frame[column] = _standardize(base_frame[column], column)

    X_base = sm.add_constant(
        base_frame[covariate_names],
        has_constant="add",
    )
    spatial_blocks_base = _make_spatial_blocks(
        coordinates,
        n_bins=n_spatial_bins,
    )

    msi_pc1_score = None
    msi_pc1_explained_variance = np.nan
    if remove_msi_pc1:
        if "mean" not in profile_mappings or "MSI" not in profile_mappings["mean"]:
            raise KeyError(
                "profile_mappings['mean']['MSI'] is required to remove MSI PC1"
            )
        msi_mean_keys = list(profile_mappings["mean"]["MSI"])
        missing_keys = [key for key in msi_mean_keys if key not in adata.obs]
        if missing_keys:
            raise KeyError(f"MSI mean-profile keys absent from adata.obs: {missing_keys}")
        msi_mean_matrix = (
            adata.obs[msi_mean_keys].astype(float).to_numpy()
        )
        msi_mean_matrix = np.nan_to_num(
            msi_mean_matrix,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        scaled_msi_means = StandardScaler().fit_transform(msi_mean_matrix)
        pca = PCA(n_components=1, random_state=0)
        msi_pc1_score = pca.fit_transform(scaled_msi_means).reshape(-1)
        msi_pc1_explained_variance = float(
            pca.explained_variance_ratio_[0]
        )

    q_msi_array = None if q_msi is None else to_numpy(q_msi)
    result_rows = []
    peak_labels_in_order = []

    for feature_index in selected_peak_indices:
        metadata = msi_module_table.iloc[feature_index]
        msi_module = int(metadata["module"])
        peak_values = msi_peak_matrix[:, feature_index]
        if remove_msi_pc1:
            peak_values = _residualize_against_pc1(
                peak_values,
                msi_pc1_score,
            )
        response = peak_values[original_spot_indices]
        finite_response = np.isfinite(response)
        if finite_response.sum() < required_n:
            continue

        X = X_base.iloc[np.flatnonzero(finite_response)].copy()
        spatial_blocks = spatial_blocks_base[finite_response]
        response_z = _standardize(
            response[finite_response],
            f"MSI peak {feature_index}",
        )
        y = pd.Series(response_z, index=X.index, name="peak_response_z")
        model = sm.OLS(y, X)
        n_blocks = len(np.unique(spatial_blocks))
        if n_blocks >= 8:
            fitted = model.fit(
                cov_type="cluster",
                cov_kwds={
                    "groups": spatial_blocks,
                    "use_correction": True,
                },
            )
            covariance_method = "spatial-block cluster robust"
        else:
            fitted = model.fit(cov_type="HC3")
            covariance_method = "HC3"

        confidence_interval = fitted.conf_int()
        vif_lookup = _calculate_vif(X)
        ordinary_full = sm.OLS(y, X).fit()
        full_sse = float(np.sum(ordinary_full.resid ** 2))
        partial_r2 = {}
        for predictor in predictor_names:
            reduced_fit = sm.OLS(y, X.drop(columns=[predictor])).fit()
            reduced_sse = float(np.sum(reduced_fit.resid ** 2))
            partial_r2[predictor] = (
                max(0.0, (reduced_sse - full_sse) / reduced_sse)
                if reduced_sse > 0
                else np.nan
            )

        peak_name = str(metadata.get("Name", "")).strip()
        observed_mz = pd.to_numeric(
            metadata.get("Observed m/z", np.nan),
            errors="coerce",
        )
        if peak_name in {"", "nan", "None"}:
            peak_name = (
                f"m/z {observed_mz:.4f}"
                if np.isfinite(observed_mz)
                else f"feature {feature_index}"
            )
        peak_label = f"m{msi_module} | {peak_name} | {observed_mz:.4f}"
        if peak_label not in peak_labels_in_order:
            peak_labels_in_order.append(peak_label)

        assignment_probability = np.nan
        if (
            q_msi_array is not None
            and feature_index < q_msi_array.shape[0]
            and msi_module < q_msi_array.shape[1]
        ):
            assignment_probability = float(
                q_msi_array[feature_index, msi_module]
            )

        for predictor in predictor_names:
            predictor_group, predictor_module = predictor_metadata[predictor]
            beta = float(fitted.params[predictor])
            p_two_sided = float(fitted.pvalues[predictor])
            result_rows.append({
                "MSI_module": msi_module,
                "feature_index": int(feature_index),
                "peak_name": peak_name,
                "observed_mz": observed_mz,
                "peak_label": peak_label,
                "formula": metadata.get("Formula", ""),
                "annotation": metadata.get("Annotation", ""),
                "structure_resolved": metadata.get(
                    "structure_resolved",
                    np.nan,
                ),
                "assignment_probability": assignment_probability,
                "predictor": predictor,
                "predictor_group": predictor_group,
                "predictor_module": predictor_module,
                "standardized_beta": beta,
                "standard_error": float(fitted.bse[predictor]),
                "ci_low": float(confidence_interval.loc[predictor, 0]),
                "ci_high": float(confidence_interval.loc[predictor, 1]),
                "p_two_sided": p_two_sided,
                "p_positive": _positive_one_sided_p(beta, p_two_sided),
                "partial_R2": partial_r2[predictor],
                "VIF": vif_lookup.get(predictor, np.nan),
                "n_spots": int(finite_response.sum()),
                "n_spatial_blocks": int(n_blocks),
                "full_model_R2": float(fitted.rsquared),
                "adjusted_R2": float(fitted.rsquared_adj),
                "covariance_method": covariance_method,
                "tumor_only": bool(tumor_only),
                "peak_PC1_removed": bool(remove_msi_pc1),
                "analysis_scope": analysis_scope,
                "abundance_filter_group": abundance_filter_group,
                "abundance_keep_q": (
                    np.nan
                    if abundance_keep_q is None
                    else float(abundance_keep_q)
                ),
                "abundance_cutoff": abundance_cutoff,
            })

    result_df = pd.DataFrame(result_rows)
    if result_df.empty:
        raise ValueError("No peak-level models were fitted")
    result_df = _add_peak_association_fdr(
        result_df,
        predictor_names=predictor_names,
        fdr_alpha=fdr_alpha,
    )

    predictor_order = {
        predictor: order for order, predictor in enumerate(predictor_names)
    }
    result_df["_module_order"] = result_df["MSI_module"].map(module_order)
    result_df["_predictor_order"] = result_df["predictor"].map(
        predictor_order
    )
    result_df = (
        result_df.sort_values([
            "_module_order",
            "feature_index",
            "_predictor_order",
        ])
        .drop(columns=["_module_order", "_predictor_order"])
        .reset_index(drop=True)
    )
    positive_hits = (
        result_df.loc[result_df["significant_independent_positive"]]
        .sort_values(
            ["fdr_positive_global", "standardized_beta"],
            ascending=[True, False],
        )
        .reset_index(drop=True)
    )

    return {
        "all_results": result_df,
        "positive_hits": positive_hits,
        "peak_labels_in_order": peak_labels_in_order,
        "predictor_names": predictor_names,
        "predictor_obs_keys": predictor_obs_keys,
        "msi_pc1_explained_variance": msi_pc1_explained_variance,
        "analysis_scope": analysis_scope,
        "abundance_filter_group": abundance_filter_group,
        "abundance_keep_q": abundance_keep_q,
        "abundance_cutoff": abundance_cutoff,
        "n_spots_after_covariates": int(len(base_frame)),
        "constant_covariates_omitted": constant_covariates,
    }


def compare_abundance_matched_peak_associations(
    *,
    predictor_modules,
    abundance_keep_q=0.5,
    include_baseline=True,
    **fit_kwargs,
):
    """Compare all-spots estimates with cell-type-matched top-q estimates.

    One restricted model is fitted for each predictor cell type.  The pooled
    matched table retains only the predictors belonging to the cell type that
    defined that run's abundance filter.  Global FDR is then recalculated once
    across that pooled, pre-specified family of matched tests.
    """
    forbidden = {"abundance_filter_group", "abundance_keep_q"} & set(
        fit_kwargs
    )
    if forbidden:
        raise ValueError(
            "Pass abundance_keep_q to this comparison function; do not pass "
            f"filter arguments through fit_kwargs: {sorted(forbidden)}"
        )

    predictor_modules = [
        (str(group), int(module)) for group, module in predictor_modules
    ]
    predictor_names = [
        _module_label(group, module) for group, module in predictor_modules
    ]
    focal_groups = list(
        dict.fromkeys(
            group for group, _ in predictor_modules if group != "MSI"
        )
    )

    baseline = None
    if include_baseline:
        baseline = fit_selected_msi_peaks(
            predictor_modules=predictor_modules,
            abundance_filter_group=None,
            abundance_keep_q=None,
            **fit_kwargs,
        )

    group_runs = {}
    matched_frames = []
    for group in focal_groups:
        group_result = fit_selected_msi_peaks(
            predictor_modules=predictor_modules,
            abundance_filter_group=group,
            abundance_keep_q=abundance_keep_q,
            **fit_kwargs,
        )
        group_runs[group] = group_result
        focal_rows = group_result["all_results"].loc[
            group_result["all_results"]["predictor_group"].eq(group)
        ].copy()
        focal_rows["fdr_positive_within_filter_run"] = focal_rows[
            "fdr_positive_global"
        ]
        matched_frames.append(focal_rows)

    matched_results = pd.concat(matched_frames, ignore_index=True)
    matched_results = _add_peak_association_fdr(
        matched_results,
        predictor_names=predictor_names,
        fdr_alpha=fit_kwargs.get("fdr_alpha", 0.05),
    )
    matched_positive_hits = (
        matched_results.loc[
            matched_results["significant_independent_positive"]
        ]
        .sort_values(
            ["fdr_positive_global", "standardized_beta"],
            ascending=[True, False],
        )
        .reset_index(drop=True)
    )

    comparison = None
    if baseline is not None:
        keys = ["MSI_module", "feature_index", "peak_label", "predictor"]
        baseline_columns = keys + [
            "standardized_beta",
            "ci_low",
            "ci_high",
            "p_positive",
            "fdr_positive_global",
            "partial_R2",
            "VIF",
            "n_spots",
            "significant_independent_positive",
        ]
        matched_columns = keys + [
            "predictor_group",
            "standardized_beta",
            "ci_low",
            "ci_high",
            "p_positive",
            "fdr_positive_global",
            "partial_R2",
            "VIF",
            "n_spots",
            "abundance_cutoff",
            "significant_independent_positive",
        ]
        comparison = baseline["all_results"][baseline_columns].merge(
            matched_results[matched_columns],
            on=keys,
            how="inner",
            suffixes=("_all", "_top_abundance"),
            validate="one_to_one",
        )
        comparison["beta_change_top_minus_all"] = (
            comparison["standardized_beta_top_abundance"]
            - comparison["standardized_beta_all"]
        )
        comparison["same_beta_direction"] = (
            np.sign(comparison["standardized_beta_top_abundance"])
            == np.sign(comparison["standardized_beta_all"])
        )
        comparison["significant_in_both"] = (
            comparison["significant_independent_positive_all"]
            & comparison["significant_independent_positive_top_abundance"]
        )

    return {
        "baseline": baseline,
        "group_runs": group_runs,
        "matched_results": matched_results,
        "matched_positive_hits": matched_positive_hits,
        "comparison": comparison,
        "abundance_keep_q": float(abundance_keep_q),
    }


def save_peak_association_comparison(
    comparison_result,
    output_dir,
    file_stem,
):
    """Save baseline, matched, positive-hit, and comparison CSV tables."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {}

    baseline = comparison_result.get("baseline")
    if baseline is not None:
        paths["baseline_all"] = output_dir / f"{file_stem}_all_spots.csv"
        paths["baseline_positive"] = (
            output_dir / f"{file_stem}_all_spots_positive.csv"
        )
        baseline["all_results"].to_csv(paths["baseline_all"], index=False)
        baseline["positive_hits"].to_csv(
            paths["baseline_positive"],
            index=False,
        )

    paths["matched_all"] = output_dir / f"{file_stem}_matched_top.csv"
    paths["matched_positive"] = (
        output_dir / f"{file_stem}_matched_top_positive.csv"
    )
    comparison_result["matched_results"].to_csv(
        paths["matched_all"],
        index=False,
    )
    comparison_result["matched_positive_hits"].to_csv(
        paths["matched_positive"],
        index=False,
    )

    if comparison_result.get("comparison") is not None:
        paths["comparison"] = output_dir / f"{file_stem}_comparison.csv"
        comparison_result["comparison"].to_csv(
            paths["comparison"],
            index=False,
        )
    return paths


def plot_peak_association_heatmap(
    result_df,
    *,
    selected_msi_modules,
    predictor_modules,
    title,
    output_path=None,
    annotation_fontsize=9,
    tick_fontsize=10,
    dpi=200,
):
    """Plot a clustered conditional-beta heatmap from a result table."""
    import matplotlib.pyplot as plt
    import seaborn as sns
    from PyComplexHeatmap import ClusterMapPlotter

    predictor_names = [
        _module_label(group, module) for group, module in predictor_modules
    ]
    module_order = {
        int(module): order
        for order, module in enumerate(selected_msi_modules)
    }
    peak_order_frame = (
        result_df[["peak_label", "MSI_module", "feature_index"]]
        .drop_duplicates("peak_label")
        .assign(
            _module_order=lambda frame: frame["MSI_module"].map(module_order)
        )
        .sort_values(["_module_order", "feature_index"])
    )
    peak_labels = peak_order_frame["peak_label"].tolist()

    beta_matrix = result_df.pivot(
        index="peak_label",
        columns="predictor",
        values="standardized_beta",
    ).reindex(index=peak_labels, columns=predictor_names)

    annotation_matrix = pd.DataFrame(
        "",
        index=beta_matrix.index,
        columns=beta_matrix.columns,
    )
    significant_lookup = result_df.set_index([
        "peak_label",
        "predictor",
    ])["significant_independent_positive"]
    for peak_label in beta_matrix.index:
        for predictor in beta_matrix.columns:
            value = beta_matrix.loc[peak_label, predictor]
            if not np.isfinite(value):
                continue
            significant = bool(
                significant_lookup.get((peak_label, predictor), False)
            )
            annotation_matrix.loc[peak_label, predictor] = (
                f"{value:.2f}{'*' if significant else ''}"
            )

    limit = max(
        float(np.nanmax(np.abs(beta_matrix.to_numpy()))),
        1e-6,
    )
    figure_size = (
        max(5, 0.45 * beta_matrix.shape[1] + 1),
        max(5, 0.3 * beta_matrix.shape[0]),
    )
    fig = plt.figure(figsize=figure_size)
    plot_anchor = fig.add_subplot(111)
    plt.sca(plot_anchor)

    row_module_split = (
        peak_order_frame.set_index("peak_label")["MSI_module"]
        .reindex(beta_matrix.index)
        .map(lambda module: f"MSI m{int(module)}")
        .rename("MSI module")
    )
    row_split_order = [
        f"MSI m{int(module)}"
        for module in selected_msi_modules
        if f"MSI m{int(module)}" in set(row_module_split)
    ]

    cluster_map = ClusterMapPlotter(
        data=beta_matrix,
        row_cluster=beta_matrix.shape[0] > 1,
        col_cluster=beta_matrix.shape[1] > 1,
        row_cluster_method="average",
        col_cluster_method="average",
        row_cluster_metric="euclidean",
        col_cluster_metric="euclidean",
        row_dendrogram=False,
        col_dendrogram=False,
        row_split=row_module_split,
        #row_split_order=row_split_order,
        row_split_gap=1.2,
        show_rownames=True,
        show_colnames=True,
        row_names_side="right",
        col_names_side="bottom",
        cmap=sns.color_palette("vlag", as_cmap=True),
        center=0,
        vmin=-limit,
        vmax=limit,
        annot=annotation_matrix,
        fmt=None,
        linewidths=0.5,
        linecolor="white",
        label="Standardized conditional beta",
        xlabel="Conditional module predictor",
        ylabel="Individual MSI peak",
        xticklabels=True,
        yticklabels=True,
        xticklabels_kws={
            "labelrotation": 45,
            "labelsize": tick_fontsize,
        },
        yticklabels_kws={
            "labelrotation": 0,
            "labelsize": tick_fontsize,
        },
        annot_kws={"fontsize": annotation_fontsize},
        legend_side="right",
        verbose=0,
    )
    fig.suptitle(title, y=1.01)
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=dpi, bbox_inches="tight")

    return {
        "figure": fig,
        "cluster_map": cluster_map,
        "beta_matrix": beta_matrix,
        "annotation_matrix": annotation_matrix,
    }


__all__ = [
    "compare_abundance_matched_peak_associations",
    "fit_selected_msi_peaks",
    "plot_peak_association_heatmap",
    "save_peak_association_comparison",
]

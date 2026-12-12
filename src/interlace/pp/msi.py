"""Annotated-MSI fingerprints and molecular graphs (requires RDKit)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from typing import Mapping
from typing import Sequence
import numpy as np
import pandas as pd
from scipy.sparse import csgraph
import scipy.sparse as sp

from interlace.pp.graphs import (
    ensure_min_degree_one,
    mutual_topk,
    positive_tie_aware_ranks,
)


try:
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
except ImportError as exc:  # pragma: no cover - environment-specific message
    raise ImportError(
        "RDKit is required for MSI fingerprint utilities. Install it with: "
        "conda install -n scvi-env -c conda-forge rdkit"
    ) from exc


CANONICAL_STRUCTURE_COLUMNS = [
    "annotation_index",
    "canonical_smiles_rdkit",
    "source_database",
    "source_id",
]


@dataclass(frozen=True)
class FingerprintCandidates:
    """Candidate fingerprints aligned by persistent annotation index."""

    annotation_indices: tuple[int, ...]
    sparse_count: dict[int, list[Any]]
    fixed_count: dict[int, list[Any]]
    canonical_structures: pd.DataFrame

    def subset(self, annotation_indices: Sequence[int]) -> "FingerprintCandidates":
        """Return candidates in the requested annotation-index order."""
        requested = tuple(int(value) for value in annotation_indices)
        missing = [
            value
            for value in requested
            if value not in self.sparse_count or value not in self.fixed_count
        ]
        if missing:
            raise KeyError(
                "Fingerprint candidates are missing annotation indices: "
                f"{missing}"
            )

        keep = set(requested)
        canonical = self.canonical_structures.loc[
            self.canonical_structures["annotation_index"].astype(int).isin(keep)
        ].copy()

        return FingerprintCandidates(
            annotation_indices=requested,
            sparse_count={value: self.sparse_count[value] for value in requested},
            fixed_count={value: self.fixed_count[value] for value in requested},
            canonical_structures=canonical.reset_index(drop=True),
        )


def canonicalize_smiles(smiles: object):
    """Return canonical isomeric SMILES and the parsed RDKit molecule."""
    molecule = Chem.MolFromSmiles(str(smiles))
    if molecule is None:
        return None, None
    canonical = Chem.MolToSmiles(
        molecule,
        canonical=True,
        isomericSmiles=True,
    )
    return canonical, molecule


def _annotation_indices(annotation: pd.DataFrame) -> tuple[int, ...]:
    if "annotation_index" not in annotation:
        raise KeyError("annotation must contain 'annotation_index'")
    values = tuple(annotation["annotation_index"].astype(int))
    if len(values) != len(set(values)):
        raise ValueError("annotation_index must be unique")
    return values


def build_candidate_fingerprints(
    annotation: pd.DataFrame,
    structure_cache: pd.DataFrame,
    *,
    radius: int,
    fp_size: int,
) -> FingerprintCandidates:
    """Build deduplicated sparse and fixed count-Morgan candidates."""
    annotation_indices = _annotation_indices(annotation)
    allowed_indices = set(annotation_indices)
    required_columns = {
        "annotation_index",
        "resolution_status",
        "canonical_smiles",
    }
    missing_columns = required_columns.difference(structure_cache.columns)
    if missing_columns:
        raise KeyError(
            "structure_cache is missing columns: "
            f"{sorted(missing_columns)}"
        )

    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=int(radius),
        fpSize=int(fp_size),
    )
    sparse_count = {value: [] for value in annotation_indices}
    fixed_count = {value: [] for value in annotation_indices}
    seen = {value: set() for value in annotation_indices}
    canonical_rows: list[dict[str, object]] = []

    for _, row in structure_cache.iterrows():
        if row["resolution_status"] != "resolved":
            continue
        if pd.isna(row["canonical_smiles"]):
            continue
        smiles = str(row["canonical_smiles"]).strip()
        if not smiles or pd.isna(row["annotation_index"]):
            continue

        annotation_index = int(row["annotation_index"])
        if annotation_index not in allowed_indices:
            continue

        canonical, molecule = canonicalize_smiles(smiles)
        if molecule is None or canonical in seen[annotation_index]:
            continue
        seen[annotation_index].add(canonical)

        sparse_count[annotation_index].append(
            generator.GetSparseCountFingerprint(molecule)
        )
        fixed_count[annotation_index].append(
            generator.GetCountFingerprint(molecule)
        )
        canonical_rows.append(
            {
                "annotation_index": annotation_index,
                "canonical_smiles_rdkit": canonical,
                "source_database": row.get("source_database", ""),
                "source_id": row.get("source_id", ""),
            }
        )

    canonical_structures = pd.DataFrame(
        canonical_rows,
        columns=CANONICAL_STRUCTURE_COLUMNS,
    )
    return FingerprintCandidates(
        annotation_indices=annotation_indices,
        sparse_count=sparse_count,
        fixed_count=fixed_count,
        canonical_structures=canonical_structures,
    )


def aggregate_candidate_similarity(
    fingerprints_i: Sequence[Any],
    fingerprints_j: Sequence[Any],
    *,
    top_k: int = 3,
) -> float:
    """Return the mean of the top-k candidate-pair Tanimoto similarities."""
    if not fingerprints_i or not fingerprints_j:
        return 0.0
    if int(top_k) < 1:
        raise ValueError("top_k must be at least 1")

    similarities: list[float] = []
    for fingerprint_i in fingerprints_i:
        similarities.extend(
            DataStructs.BulkTanimotoSimilarity(
                fingerprint_i,
                list(fingerprints_j),
            )
        )
    values = np.asarray(similarities, dtype=np.float32)
    if values.size == 0:
        return 0.0
    effective_k = min(int(top_k), values.size)
    # Preserve the notebook's original deterministic floating-point reduction
    # order so refactoring does not change saved similarity values.
    top_values = np.sort(values)[-effective_k:]
    return float(top_values.mean())


def build_candidate_similarity_matrix(
    candidates: FingerprintCandidates,
    *,
    top_k: int = 3,
) -> np.ndarray:
    """Build a symmetric candidate-aggregated count-Tanimoto matrix."""
    annotation_indices = candidates.annotation_indices
    n_features = len(annotation_indices)
    similarity = np.zeros((n_features, n_features), dtype=np.float32)

    for position_i, annotation_index_i in enumerate(annotation_indices):
        fingerprints_i = candidates.sparse_count[annotation_index_i]
        if fingerprints_i:
            similarity[position_i, position_i] = 1.0
        for position_j in range(position_i + 1, n_features):
            annotation_index_j = annotation_indices[position_j]
            value = aggregate_candidate_similarity(
                fingerprints_i,
                candidates.sparse_count[annotation_index_j],
                top_k=top_k,
            )
            similarity[position_i, position_j] = value
            similarity[position_j, position_i] = value

    return similarity


def validate_square_similarity(
    similarity: object,
    *,
    feature_order: Sequence[str] | None = None,
    group: str = "similarity",
) -> np.ndarray:
    """Validate a finite symmetric similarity matrix and optional labels."""
    if isinstance(similarity, pd.DataFrame):
        frame = similarity.copy()
        frame.index = frame.index.astype(str)
        frame.columns = frame.columns.astype(str)
        if frame.index.tolist() != frame.columns.tolist():
            raise ValueError(f"{group}: row and column feature order differ")
        values = frame.to_numpy(dtype=np.float32)
    else:
        values = np.asarray(similarity, dtype=np.float32)

    if values.ndim != 2 or values.shape[0] != values.shape[1]:
        raise ValueError(f"{group}: similarity is not square: {values.shape}")
    if feature_order is not None and len(feature_order) != values.shape[0]:
        raise ValueError(
            f"{group}: {len(feature_order)} feature labels for "
            f"a {values.shape[0]}x{values.shape[1]} matrix"
        )
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{group}: non-finite similarity values")
    if not np.allclose(values, values.T, atol=1e-6):
        raise ValueError(f"{group}: similarity is not symmetric")
    return values


def summarize_graph(
    adjacency: object,
    *,
    group: str,
    k: int,
    rank_transform: bool,
    repair_isolates: bool,
) -> dict[str, object]:
    """Return compact graph-connectivity diagnostics."""
    adjacency = np.asarray(adjacency, dtype=np.float32)
    degree = (adjacency > 0).sum(axis=1)
    n_components = csgraph.connected_components(
        sp.csr_matrix(adjacency > 0),
        directed=False,
        return_labels=False,
    )
    return {
        "group": group,
        "n_features": adjacency.shape[0],
        "k": int(k),
        "rank_transform": bool(rank_transform),
        "repair_isolates": bool(repair_isolates),
        "isolates": int((degree == 0).sum()),
        "connected_components": int(n_components),
        "edges": int(np.count_nonzero(np.triu(adjacency, 1))),
        "degree_min": int(degree.min()),
        "degree_median": float(np.median(degree)),
        "degree_max": int(degree.max()),
    }


def build_ranked_msi_graph(
    similarity: object,
    *,
    k: int,
    repair_isolates: bool,
    group: str = "MSI",
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Build the tie-aware mutual-top-k graph used by INTERLACE."""
    values = validate_square_similarity(similarity, group=group)
    graph_similarity = values.copy()
    np.fill_diagonal(graph_similarity, 0.0)
    ranked_similarity = positive_tie_aware_ranks(graph_similarity)
    adjacency = mutual_topk(ranked_similarity, k=int(k))
    if repair_isolates:
        adjacency = ensure_min_degree_one(adjacency, ranked_similarity)
    graph_qc = summarize_graph(
        adjacency,
        group=group,
        k=k,
        rank_transform=True,
        repair_isolates=repair_isolates,
    )
    return adjacency, ranked_similarity, graph_qc


def find_peak_positions(
    annotation: pd.DataFrame,
    peaks_to_remove: Mapping[str, float],
    *,
    mz_tolerance: float = 1e-5,
) -> tuple[np.ndarray, str]:
    """Find exactly one row for every named target m/z value."""
    mz_column = next(
        (
            column
            for column in ("MSI m/z", "Observed m/z")
            if column in annotation.columns
        ),
        None,
    )
    if mz_column is None:
        raise KeyError("Cannot find an MSI m/z column in annotation")

    mz_values = annotation[mz_column].to_numpy(dtype=np.float64)
    positions: list[int] = []
    for peak_name, target_mz in peaks_to_remove.items():
        matched = np.flatnonzero(
            np.isclose(
                mz_values,
                float(target_mz),
                rtol=0.0,
                atol=float(mz_tolerance),
            )
        )
        if len(matched) != 1:
            raise ValueError(
                f"{peak_name}, m/z={target_mz}: expected exactly one match, "
                f"found {len(matched)}"
            )
        positions.append(int(matched[0]))
    return np.asarray(sorted(set(positions)), dtype=int), mz_column


def fixed_count_fingerprint_matrix(
    annotation: pd.DataFrame,
    fixed_count_candidates: Mapping[int, Sequence[Any]],
    *,
    fp_size: int,
) -> tuple[np.ndarray, list[int]]:
    """Convert first candidates to a row-aligned fixed-length count matrix.

    Matrix rows follow the current annotation row order.  Dictionary access
    uses persistent ``annotation_index`` values, so filtered annotations with
    non-contiguous identifiers remain correctly aligned.
    """
    annotation_indices = _annotation_indices(annotation)
    matrix = np.zeros((len(annotation_indices), int(fp_size)), dtype=np.float32)
    missing: list[int] = []

    for row_position, annotation_index in enumerate(annotation_indices):
        fingerprints = fixed_count_candidates.get(annotation_index, ())
        if not fingerprints:
            missing.append(annotation_index)
            continue
        values = np.zeros(int(fp_size), dtype=np.int32)
        DataStructs.ConvertToNumpyArray(fingerprints[0], values)
        matrix[row_position] = values

    return matrix, missing


def candidate_count_summary(
    candidates: FingerprintCandidates,
) -> tuple[np.ndarray, dict[str, float | int]]:
    """Return per-feature candidate counts and resolved-feature summary."""
    counts = np.asarray(
        [len(candidates.sparse_count[value]) for value in candidates.annotation_indices],
        dtype=int,
    )
    positive = counts[counts > 0]
    summary: dict[str, float | int] = {
        "resolved": int((counts > 0).sum()),
        "total": int(len(counts)),
        "min": int(positive.min()) if positive.size else 0,
        "median": float(np.median(positive)) if positive.size else 0.0,
        "max": int(positive.max()) if positive.size else 0,
    }
    return counts, summary


__all__ = [
    "CANONICAL_STRUCTURE_COLUMNS",
    "FingerprintCandidates",
    "aggregate_candidate_similarity",
    "build_candidate_fingerprints",
    "build_candidate_similarity_matrix",
    "build_ranked_msi_graph",
    "candidate_count_summary",
    "canonicalize_smiles",
    "find_peak_positions",
    "fixed_count_fingerprint_matrix",
    "summarize_graph",
    "validate_square_similarity",
]

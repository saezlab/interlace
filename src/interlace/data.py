"""Containers for INTERLACE model inputs and results."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from interlace._utils import to_numpy


def _move(value, device, dtype=None):
    """Move one array-like to ``device``; ``None`` stays ``None``."""
    if value is None:
        return None
    if torch.is_tensor(value):
        if dtype is not None and not value.is_sparse and value.layout == torch.strided:
            value = value.to(dtype)
        return value.to(device)
    return torch.as_tensor(np.asarray(value), dtype=dtype, device=device)


@dataclass
class InterlaceInputs:
    """Ordered inputs for an ``L``-layer INTERLACE model.

    Every per-layer list has one entry per layer, in the order of
    ``group_names``. ``n_i`` is the number of features (genes, clones, ...)
    of layer ``i`` and ``n_spots`` the number of spatial observations.

    Parameters
    ----------
    adjs
        Within-layer feature graphs, each ``(n_i, n_i)`` (dense or sparse).
    xs
        Node features, each ``(n_i, x_dim)`` with a shared ``x_dim``.
    Xsp
        Spatial abundance of every feature, each ``(n_spots, n_i)``.
    spot_W
        Row-normalized spatial neighbour graph, ``(n_spots, n_spots)``.
    s_sim
        Nested ``L x L`` list of signed feature-level cross-layer
        similarities; ``s_sim[i][j]`` is ``(n_i, n_j)`` or ``None``.
    Xsp_weights
        Optional per-spot layer abundance weights, each ``(n_spots,)``.
    spot_section_ids
        Optional integer section code per spot, one array per layer.
    group_names, feature_names, sample_ids
        Optional labels carried along for downstream analysis.
    """

    adjs: Sequence[Any]
    xs: Sequence[Any]
    Xsp: Sequence[Any]
    spot_W: Any
    s_sim: Sequence[Sequence[Any]]
    Xsp_weights: Sequence[Any] | None = None
    spot_section_ids: Sequence[Any] | None = None
    group_names: list[str] | None = None
    feature_names: list[Any] | None = None
    sample_ids: list[Any] | None = None

    def __post_init__(self):
        n = len(self.adjs)
        if not (len(self.xs) == len(self.Xsp) == n):
            raise ValueError("adjs, xs and Xsp must have one entry per layer")
        if len(self.s_sim) != n or any(len(row) != n for row in self.s_sim):
            raise ValueError("s_sim must be a nested L x L list")
        for name in ("Xsp_weights", "spot_section_ids", "group_names"):
            value = getattr(self, name)
            if value is not None and len(value) != n:
                raise ValueError(f"{name} must have one entry per layer")
        if self.group_names is None:
            self.group_names = [f"layer{i}" for i in range(n)]

    @property
    def n_layers(self) -> int:
        return len(self.adjs)

    @property
    def x_dim(self) -> int:
        return int(self.xs[0].shape[1])

    @classmethod
    def from_dict(cls, inputs: Mapping[str, Any]) -> "InterlaceInputs":
        """Build from a dictionary with the keys ``adjs``, ``xs``, ``Xsp``, ``spot_W`` (or ``spot_W_tensor``),
        ``s_sim`` and optionally ``Xsp_weights``, ``spot_section_ids``, ``group_names``, ``feature_list``."""
        return cls(
            adjs=inputs["adjs"],
            xs=inputs["xs"],
            Xsp=inputs["Xsp"],
            spot_W=inputs.get("spot_W", inputs.get("spot_W_tensor")),
            s_sim=inputs["s_sim"],
            Xsp_weights=inputs.get("Xsp_weights"),
            spot_section_ids=inputs.get("spot_section_ids"),
            group_names=(
                None
                if inputs.get("group_names") is None
                else list(inputs["group_names"])
            ),
            feature_names=inputs.get("feature_names", inputs.get("feature_list")),
            sample_ids=inputs.get("sample_ids"),
        )

    @classmethod
    def from_mudata(cls, mdata, layers=None, **keys) -> "InterlaceInputs":
        """Build from a MuData prepared with ``pp.build_adj``, ``pp.build_xsp``, ``pp.build_xs`` and
        ``pp.build_s_sim`` (see ``interlace.pp.multilayer``). ``layers`` sets the layer order."""
        from interlace.pp.multilayer import inputs_from_mudata

        return inputs_from_mudata(mdata, layers, **keys)

    def to(self, device) -> "InterlaceInputs":
        """Return a copy with every array as a tensor on ``device``."""
        f32 = torch.float32
        return replace(
            self,
            adjs=[_move(A, device, f32) for A in self.adjs],
            xs=[_move(X, device, f32) for X in self.xs],
            Xsp=[_move(X, device, f32) for X in self.Xsp],
            spot_W=_move(self.spot_W, device, f32),
            s_sim=[[_move(S, device, f32) for S in row] for row in self.s_sim],
            Xsp_weights=(
                None
                if self.Xsp_weights is None
                else [_move(w, device, f32) for w in self.Xsp_weights]
            ),
            spot_section_ids=(
                None
                if self.spot_section_ids is None
                else [_move(s, device, torch.long) for s in self.spot_section_ids]
            ),
        )


def _numpy(value):
    return None if value is None else to_numpy(value)


def _nested_numpy(nested):
    if nested is None:
        return None
    return [[_numpy(value) for value in row] for row in nested]


@dataclass
class InterlaceResult:
    """Output of :meth:`interlace.INTERLACE.predict` (NumPy arrays on CPU).

    Attributes
    ----------
    labels
        Hard module label of every feature, one ``(n_i,)`` array per layer.
    q
        Soft module assignments, one ``(n_i, K_i)`` array per layer.
    embeddings
        Encoder embeddings, one ``(n_i, d_i)`` array per layer.
    correspondence
        Nested list; ``correspondence[i][j]`` is the row-normalized
        ``(K_i, K_j)`` module correspondence from layer ``i`` to ``j``.
    cross_affinity
        Nested list of ``(K_i, K_j)`` module affinities: symmetric spatial cross-correlation
        ``0.5 * (corr(x, W y) + corr(W x, y))`` of the module OVR profiles.
    ot_coupling
        Nested list of raw transport couplings.
    module_ovr
        Spatial module profiles, ``(n_spots, K_i)`` per layer: module score
        minus the mean of the layer's other modules (one-versus-rest),
        z-scored. The underlying module score stays available as
        ``model.module_score`` after ``predict``.
    losses
        Loss terms of the evaluation pass.
    """

    labels: list[np.ndarray]
    q: list[np.ndarray]
    embeddings: list[np.ndarray]
    correspondence: list[list[np.ndarray | None]]
    cross_affinity: list[list[np.ndarray | None]]
    ot_coupling: list[list[np.ndarray | None]]
    module_ovr: list[np.ndarray]
    losses: dict[str, float] = field(default_factory=dict)
    group_names: list[str] | None = None
    feature_names: list[Any] | None = None


__all__ = ["InterlaceInputs", "InterlaceResult"]

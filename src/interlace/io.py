"""Reading and writing INTERLACE runs: checkpoints, results in the MuData, small helpers.

Results written by ``write_results`` (read back with ``read_pairs``):

======================================  ==============================================================
``[layer].var["interlace_module"]``     module of each feature
``[layer].varm["interlace_q"]``         soft module assignment (features x modules)
``[layer].varm["interlace_embedding"]`` feature embedding
``[layer].obsm["interlace_ovr"]``       module OVR profile (spots x modules; read with ``ovr``)
``uns["interlace"]["cross_affinity"]``  learned module affinity, ``"A|B"`` for A before B (``[B][A]`` is
                                        the transpose)
``uns["interlace"]["cross_maps"]``      module correspondence, every ordered pair ``"A|B"``
``uns["interlace"]["loss_history"]``    loss per epoch (DataFrame)
``uns["interlace"]["run"]``             run description (dict)
======================================  ==============================================================
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp


def dense(X, dtype=float):
    """Dense numpy array of a sparse or dense matrix."""
    return np.asarray(X.toarray() if sp.issparse(X) else X, dtype=dtype)


def anndata_io():
    """``(read_elem, sparse_dataset)`` of the installed anndata version (for reading parts of an h5ad)."""
    try:
        from anndata.io import read_elem, sparse_dataset
    except ImportError:
        try:
            from anndata import read_elem
            from anndata.experimental import sparse_dataset
        except ImportError:
            from anndata.experimental import read_elem, sparse_dataset
    return read_elem, sparse_dataset


def pairs_to_dict(matrices, layers, ordered=False):
    """``{"A|B": matrix}`` of a nested list of layer-pair matrices; ``ordered=False``: A before B only."""
    out = {}
    for i, a in enumerate(layers):
        for j, b in enumerate(layers):
            if i == j or (not ordered and i > j) or matrices[i][j] is None:
                continue
            out[f"{a}|{b}"] = np.asarray(matrices[i][j], dtype=np.float32)
    return out


def read_pairs(store, layers, transpose=True, dtype=float):
    """Nested list ``[i][j]`` of a ``{"A|B": matrix}`` dict; ``transpose``: fill ``[j][i]`` with the
    transpose when only ``"A|B"`` is stored."""
    layers = list(layers)
    n = len(layers)
    out = [[None] * n for _ in range(n)]
    for key, M in store.items():
        a, b = key.split("|")
        i, j = layers.index(a), layers.index(b)
        out[i][j] = np.asarray(M, dtype=dtype)
    if transpose:
        for i in range(n):
            for j in range(n):
                if out[i][j] is not None and out[j][i] is None:
                    out[j][i] = out[i][j].T.copy()
    return out


def module_usage(result, layers=None):
    """``{layer: {module: number of features}}`` of an ``InterlaceResult``."""
    layers = list(layers if layers is not None else result.group_names)
    return {g: dict(zip(*[a.tolist() for a in np.unique(labels, return_counts=True)]))
            for g, labels in zip(layers, result.labels)}


def ovr(mdata, layer, module=None, *, section_key="section", dtype=float):
    """Module OVR profiles of one layer of a run's MuData: spots x modules, or one module's column.

    Read from ``[layer].obsm["interlace_ovr"]`` (``write_results``). For a MuData written without it, computed
    from ``layers["interlace_xsp"]`` and ``varm["interlace_q"]`` as the model computes it with section ids:
    module score = Xsp @ column-normalised Q, z-scored within each section of ``obs[section_key]``; OVR =
    score minus the mean of the layer's other modules, z-scored over all spots.
    """
    mod = mdata[layer]
    if "interlace_ovr" in mod.obsm:
        profiles = dense(mod.obsm["interlace_ovr"], dtype=dtype)
    else:
        eps = 1e-8
        X = dense(mod.layers["interlace_xsp"], dtype=np.float32).astype(np.float64)
        Q = dense(mod.varm["interlace_q"], dtype=np.float32).astype(np.float64)
        raw = X @ (Q / np.maximum(Q.sum(0, keepdims=True), eps))
        sections = mdata.obs[section_key].astype(str).to_numpy()
        score = np.empty_like(raw)
        for s in np.unique(sections):
            rows = sections == s
            block = raw[rows]
            score[rows] = (block - block.mean(0, keepdims=True)) / np.maximum(block.std(0, keepdims=True), eps)
        k = score.shape[1]
        profiles = score if k <= 1 else score - (score.sum(1, keepdims=True) - score) / (k - 1)
        profiles = (profiles - profiles.mean(0, keepdims=True)) / np.maximum(profiles.std(0, keepdims=True), eps)
        profiles = profiles.astype(np.float32).astype(dtype)
    return profiles if module is None else profiles[:, int(module)]


def write_results(mdata, result, layers=None, *, loss_history=None, run_info=None, module_ovr=True, **extra):
    """Store an ``InterlaceResult`` in the MuData that holds the run's inputs (keys in the module docstring).

    loss_history
        Loss per epoch: floats (column ``total``) or dicts.
    run_info
        Dict describing the run (model file, settings, ...).
    module_ovr
        Also store the module OVR profiles (``obsm["interlace_ovr"]``).
    **extra
        More entries of ``uns["interlace"]`` (e.g. ``hh_fdr={"A|B": matrix}``).
    """
    layers = list(layers if layers is not None else result.group_names)
    for i, g in enumerate(layers):
        mod = mdata[g]
        mod.var["interlace_module"] = np.asarray(result.labels[i]).astype(np.int64)
        mod.varm["interlace_q"] = np.asarray(result.q[i], dtype=np.float32)
        mod.varm["interlace_embedding"] = np.asarray(result.embeddings[i], dtype=np.float32)
        if module_ovr and result.module_ovr is not None:
            mod.obsm["interlace_ovr"] = np.asarray(result.module_ovr[i], dtype=np.float32)
    history = list(loss_history or [])
    history = [v if isinstance(v, dict) else {"epoch": e, "total": float(v)} for e, v in enumerate(history)]
    store = dict(mdata.uns.get("interlace", {}))
    store.update(cross_affinity=pairs_to_dict(result.cross_affinity, layers, ordered=False),
                 cross_maps=pairs_to_dict(result.correspondence, layers, ordered=True),
                 loss_history=pd.DataFrame(history), run=dict(run_info or {}), **extra)
    mdata.uns["interlace"] = store
    mdata.update()
    return mdata


def load_model(path, inputs=None, *, model=None, device="cpu"):
    """Load a trained model; returns ``(model, checkpoint)``.

    Checkpoints with ``model_kwargs`` (``INTERLACE.save``) are loaded with ``INTERLACE.load``. Checkpoints
    with weights only need ``model``: an INTERLACE built with the settings of the run, which receives the
    weights. With ``inputs``, the layers (``group_names``) and features (``feature_names`` or
    ``feature_list``) stored in the checkpoint are checked against them.
    """
    import torch

    from interlace.model import INTERLACE

    path = Path(path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if inputs is not None:
        groups = checkpoint.get("group_names")
        if groups is not None and list(groups) != list(inputs.group_names):
            raise ValueError(f"{path}: layers {list(groups)}, inputs {list(inputs.group_names)}")
        names = checkpoint.get("feature_names", checkpoint.get("feature_list"))
        if names is not None:
            for g, a, b in zip(inputs.group_names, names, inputs.feature_names):
                if list(map(str, a)) != list(map(str, b)):
                    raise ValueError(f"{path}: features of {g} differ from the inputs")
    if "model_kwargs" in checkpoint:
        model = INTERLACE.load(path, map_location="cpu", weights_only=False)
    elif model is not None:
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        model.history_ = list(checkpoint.get("history", []))
    else:
        raise ValueError(f"{path} has no model_kwargs: pass model= (an INTERLACE with the run's settings)")
    return model.to(device).eval(), checkpoint


__all__ = ["anndata_io", "dense", "load_model", "module_usage", "ovr", "pairs_to_dict", "read_pairs", "write_results"]

"""User-facing INTERLACE model: training, prediction and checkpoints."""

from __future__ import annotations

import warnings

import random
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from interlace.data import (
    InterlaceInputs,
    InterlaceResult,
    _nested_numpy,
    _numpy,
)
from interlace.model._core import InterlaceCore

C_MODES = ("ot_unbalanced", "affinity")


def _plain(value):
    """Convert constructor arguments to plain Python for safe checkpoints."""
    if isinstance(value, (set, frozenset)):
        return sorted(_plain(v) for v in value)
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (CPU and CUDA)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _as_inputs(inputs) -> InterlaceInputs:
    if isinstance(inputs, InterlaceInputs):
        return inputs
    if isinstance(inputs, Mapping):
        return InterlaceInputs.from_dict(inputs)
    raise TypeError(
        "inputs must be an InterlaceInputs or a dict of its fields (see InterlaceInputs.from_dict)"
    )


class INTERLACE(InterlaceCore):
    """Multilayer graph autoencoder with signed cross-layer module alignment.

    Parameters
    ----------
    dims
        Encoder hidden dimensions for each layer, e.g. ``[[16, 8]] * L``.
    n_clusters
        Number of modules for each layer.
    x_dim
        Shared node-feature dimension of the ``xs`` matrices.
    c_mode
        How module correspondences are derived from the spatial module
        affinity:

        - ``"ot_unbalanced"`` (default): Sinkhorn optimal transport with
          relaxed marginals (strength ``unbalanced_tau``), so one module may
          correspond to several modules of another layer;
        - ``"affinity"``: no OT, row-normalized positive affinity
          (ablation / separate-training control).
    seed
        If given, seeds Python/NumPy/PyTorch before the parameters are
        initialized, so the same seed always gives the same initial model.
    **kwargs
        Remaining options of :class:`interlace.model.InterlaceCore`
        (``affinity_mode``, ``lam_cross``, ``lam_cohesion``, ``ot_eps``,
        ``ot_iters``, ``detach_ot``, ``unbalanced_tau``, ``protect_layers``,
        ...).
    """

    def __init__(
        self,
        dims,
        n_clusters,
        x_dim=None,
        *,
        c_mode: str = "ot_unbalanced",
        seed: int | None = None,
        **kwargs,
    ):
        if c_mode not in C_MODES:
            raise ValueError(f"c_mode must be one of {C_MODES}")
        if "alpha" in kwargs:
            alpha = kwargs.pop("alpha")
            if alpha is not None:
                warnings.warn(
                    "'alpha' was renamed to 'lam_assign' (weight of the module "
                    "assignment loss); 'alpha' will be removed in a later version",
                    DeprecationWarning,
                    stacklevel=2,
                )
                kwargs.setdefault("lam_assign", alpha)
        if seed is not None:
            seed_everything(int(seed))
        super().__init__(dims, n_clusters, x_dim, **kwargs)
        self.c_mode = c_mode
        self.seed = seed
        self.history_: list[float] = []
        self.metadata_: dict[str, Any] = {}
        self._init_kwargs: dict[str, Any] = _plain(
            dict(
                dims=[list(d) for d in dims],
                n_clusters=list(n_clusters),
                x_dim=self.x_dim,
            )
        )
        self._init_kwargs.update(
            {key: _plain(value) for key, value in kwargs.items()}
        )

    # ------------------------------------------------------------------
    # forward
    # ------------------------------------------------------------------
    def forward(
        self,
        adjs,
        s_sim,
        xs,
        Xsp,
        spot_W,
        Xsp_weights=None,
        spot_section_ids=None,
        c_mode=None,
    ):
        """Same as :meth:`InterlaceCore.forward`; ``c_mode`` defaults to ``self.c_mode``."""
        return super().forward(
            adjs,
            s_sim,
            xs,
            Xsp,
            spot_W,
            Xsp_weights=Xsp_weights,
            spot_section_ids=spot_section_ids,
            c_mode=self.c_mode if c_mode is None else c_mode,
        )

    def _forward_inputs(self, inputs: InterlaceInputs, use_section_ids: bool):
        return self(
            inputs.adjs,
            inputs.s_sim,
            inputs.xs,
            inputs.Xsp,
            inputs.spot_W,
            Xsp_weights=inputs.Xsp_weights,
            spot_section_ids=(
                inputs.spot_section_ids if use_section_ids else None
            ),
        )

    # ------------------------------------------------------------------
    # training
    # ------------------------------------------------------------------
    def fit(
        self,
        inputs,
        *,
        epochs: int = 2500,
        lr: float = 1e-3,
        weight_decay: float = 1e-5,
        rel_tol: float = 2e-4,
        patience: int = 50,
        min_epochs: int = 200,
        use_section_ids: bool = True,
        device=None,
        verbose: int = 50,
    ) -> "INTERLACE":
        """Train with Adam and relative-improvement early stopping.

        Parameters
        ----------
        inputs
            :class:`InterlaceInputs` (e.g. ``InterlaceInputs.from_mudata``) or a dict
            of its fields.
        epochs
            Maximum number of full-batch epochs.
        rel_tol, patience, min_epochs
            Training stops once the loss has not improved by more than a
            relative ``rel_tol`` for ``patience`` consecutive epochs, but
            never before ``min_epochs``.
        use_section_ids
            Standardize module profiles within each tissue section.
        device
            Defaults to the device the model is already on.
        verbose
            Print every ``verbose`` epochs; ``0`` is silent.

        Returns
        -------
        The fitted model. The per-epoch loss is stored in ``history_``.
        """
        if device is not None:
            self.to(device)
        device = next(self.parameters()).device
        data = _as_inputs(inputs).to(device)

        optimizer = torch.optim.Adam(
            self.parameters(), lr=lr, weight_decay=weight_decay
        )
        history: list[float] = []
        best_loss = float("inf")
        no_improvement = 0

        for epoch in range(int(epochs)):
            self.train()
            optimizer.zero_grad(set_to_none=True)
            total_loss = self._forward_inputs(data, use_section_ids)[4]
            total_loss.backward()
            optimizer.step()

            current_loss = float(total_loss.detach().cpu())
            history.append(current_loss)
            relative_improvement = (
                (best_loss - current_loss) / (abs(best_loss) + 1e-12)
                if np.isfinite(best_loss)
                else np.inf
            )
            if relative_improvement > rel_tol:
                best_loss = current_loss
                no_improvement = 0
            else:
                no_improvement += 1

            if verbose and epoch % verbose == 0:
                print(
                    f"[{self.c_mode}] epoch={epoch:4d}",
                    f"loss={current_loss:.4f}",
                    f"active_k={self.active_k}",
                )
            if epoch + 1 >= min_epochs and no_improvement >= patience:
                if verbose:
                    print(f"[{self.c_mode}] early stopping at epoch {epoch}")
                break

        self.history_ = history
        self.clear_input_cache()
        self.eval()
        return self

    # ------------------------------------------------------------------
    # prediction
    # ------------------------------------------------------------------
    @torch.no_grad()
    def predict(
        self,
        inputs,
        *,
        use_section_ids: bool = True,
        device=None,
    ) -> InterlaceResult:
        """Run one evaluation pass and return module assignments and maps.

        After this call the model also holds the evaluation state used by
        the plotting helpers (``model.q``, ``model.sim``,
        ``model.module_ovr``, ``model.module_score``, ...).
        """
        if device is not None:
            self.to(device)
        device = next(self.parameters()).device
        raw = _as_inputs(inputs)
        data = raw.to(device)

        was_training = self.training
        self.eval()
        out = self._forward_inputs(data, use_section_ids)
        self.clear_input_cache()
        if was_training:
            self.train()

        q = [_numpy(value) for value in out[2]]
        return InterlaceResult(
            labels=[value.argmax(axis=1) for value in q],
            q=q,
            embeddings=[_numpy(value) for value in out[0]],
            correspondence=_nested_numpy(self.sim),
            cross_affinity=_nested_numpy(self.cross_affinity),
            ot_coupling=_nested_numpy(self.ot_coupling),
            module_ovr=[_numpy(value) for value in self.module_ovr],
            losses={
                "total": float(out[4]),
                "cluster": float(out[5]),
                "reconstruction": float(out[6]),
                "align": float(out[7]),
                "cohesion": float(out[8]),
            },
            group_names=raw.group_names,
            feature_names=raw.feature_names,
        )

    # ------------------------------------------------------------------
    # checkpoints
    # ------------------------------------------------------------------
    def save(self, path, **extra) -> Path:
        """Save weights and constructor arguments to ``path``.

        ``extra`` key/values (e.g. ``group_names=[...]``) are stored in the
        checkpoint alongside the model.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": self.state_dict(),
                "model_kwargs": self._init_kwargs,
                "c_mode": self.c_mode,
                "seed": self.seed,
                "history": list(self.history_),
                **extra,
            },
            path,
        )
        return path

    @classmethod
    def load(cls, path, *, map_location="cpu", weights_only: bool = True) -> "INTERLACE":
        """Load a model saved with :meth:`save`.

        Checkpoints written by the original demo notebooks (keys
        ``model_state_dict``, ``model_kwargs``, ``c_mode``) load as well.
        Extra key/values passed to :meth:`save` (e.g. ``group_names``) are
        available as ``model.metadata_``.
        Pass ``weights_only=False`` only for checkpoints you trust that
        contain non-tensor Python objects.
        """
        checkpoint = torch.load(
            path, map_location=map_location, weights_only=weights_only
        )
        kwargs = dict(checkpoint["model_kwargs"])
        if "alpha" in kwargs:                      # checkpoints written before the rename
            kwargs["lam_assign"] = kwargs.pop("alpha")
        c_mode = checkpoint.get("c_mode", kwargs.pop("c_mode", "ot_unbalanced"))
        kwargs.pop("c_mode", None)
        if c_mode not in C_MODES:
            raise ValueError(
                f"Checkpoint was trained with c_mode={c_mode!r}, which this "
                f"version no longer supports (supported: {C_MODES})."
            )
        model = cls(**kwargs, c_mode=c_mode)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        model.seed = checkpoint.get("seed")
        model.history_ = list(checkpoint.get("history", []))
        standard = {"model_state_dict", "model_kwargs", "c_mode", "seed", "history"}
        model.metadata_ = {
            key: value for key, value in checkpoint.items() if key not in standard
        }
        if isinstance(map_location, (str, torch.device)):
            model.to(map_location)
        model.eval()
        return model


__all__ = ["INTERLACE", "seed_everything", "C_MODES"]

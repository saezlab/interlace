"""Core INTERLACE network: graph autoencoders with signed cross-layer alignment.

This module is the model implementation moved unchanged from ``INTERLACE.py``
(only the class name differs: ``InterlaceCore``). The user-facing class with
``fit`` / ``predict`` / ``save`` / ``load`` is :class:`interlace.INTERLACE`.

Fixed design choices:

- reconstruction uses the signed GAE decoder directly (lam_mix = 1);
- positive and negative cross-layer losses have equal weight (lam_neg = 1);
- positive and negative reconstruction entries have equal weight
  (neg_weight = 1).
"""

from __future__ import annotations

import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _to_tensor(x, device, dtype=torch.float32):
    if torch.is_tensor(x):
        return x.to(device=device, dtype=dtype)
    return torch.as_tensor(x, device=device, dtype=dtype)


def _row_normalize(matrix, eps=1e-8):
    return matrix / (matrix.sum(dim=1, keepdim=True) + eps)


def _is_sparse(matrix):
    return torch.is_tensor(matrix) and matrix.layout != torch.strided


def _as_sparse_coo(matrix):
    if matrix.layout == torch.sparse_coo:
        return matrix.coalesce()
    return matrix.to_sparse_coo().coalesce()


def _encoder_adjacency(A):
    """Convert a signed graph into normalized absolute encoder adjacency."""
    if _is_sparse(A):
        A = _as_sparse_coo(A)
        indices = A.indices()
        values = A.values()
        if torch.any(values < 0):
            raise ValueError("Encoder adjacency must be nonnegative")

        n_nodes = A.shape[0]
        off_diagonal = indices[0] != indices[1]
        node_index = torch.arange(n_nodes, device=A.device)
        output = torch.sparse_coo_tensor(
            torch.cat(
                [
                    indices[:, off_diagonal],
                    torch.stack([node_index, node_index]),
                ],
                dim=1,
            ),
            torch.cat(
                [
                    values[off_diagonal],
                    torch.ones(n_nodes, device=A.device, dtype=A.dtype),
                ]
            ),
            A.shape,
            device=A.device,
            dtype=A.dtype,
            check_invariants=False,
        ).coalesce()
        output_indices = output.indices()
        output_values = output.values()
        degree = torch.zeros(n_nodes, device=A.device, dtype=A.dtype)
        degree.scatter_add_(0, output_indices[0], output_values)
        degree_inv_sqrt = degree.clamp_min(1e-8).pow(-0.5)
        normalized_values = (
            output_values
            * degree_inv_sqrt[output_indices[0]]
            * degree_inv_sqrt[output_indices[1]]
        )
        return torch.sparse_coo_tensor(
            output_indices,
            normalized_values,
            output.shape,
            device=A.device,
            dtype=A.dtype,
            check_invariants=False,
        ).coalesce()

    if torch.any(A < 0):
        raise ValueError("Encoder adjacency must be nonnegative")

    A_clean = A.clone()
    A_clean.fill_diagonal_(0.0)

    A_tilde = A_clean + torch.eye(
        A_clean.shape[0],
        device=A_clean.device,
        dtype=A_clean.dtype,
    )
    degree = A_tilde.sum(dim=1).clamp_min(1e-8)
    degree_inv_sqrt = degree.pow(-0.5)
    return (
        A_tilde
        * degree_inv_sqrt[:, None]
        * degree_inv_sqrt[None, :]
    )


class _GraphEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dims):
        super().__init__()
        dimensions = [input_dim] + list(hidden_dims)
        self.layers = nn.ModuleList()
        for left, right in zip(dimensions[:-1], dimensions[1:]):
            layer = nn.Linear(left, right)
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
            self.layers.append(layer)

    def forward(self, A_encoder, X):
        hidden = X
        for index, layer in enumerate(self.layers):
            hidden = layer(A_encoder @ hidden)
            if index < len(self.layers) - 1:
                hidden = F.leaky_relu(hidden, negative_slope=0.1)
        return hidden


class InterlaceCore(nn.Module):
    """Graph autoencoder with signed cross-layer propagation and Sinkhorn OT.

    Parameters
    ----------
    dims
        Encoder hidden dimensions for each layer.
    n_clusters
        Number of modules for each layer.
    x_dim
        Shared feature dimension of the ``xs`` matrices.
    affinity_mode
        Module affinity = symmetric spatial cross-correlation of the module
        OVR profiles, ``0.5 * (corr(x, W y) + corr(W x, y))`` (W: row-normalized
        spot graph). ``"weighted"`` weights the spots by the geometric mean of
        the two layers' abundance weights. ``"high_abundance"`` computes it
        unweighted on the spots above the abundance quantile in both layers
        (spot graph restricted to them and re-normalized).
    abundance_keep_q
        Quantile cutoff used only by ``affinity_mode="high_abundance"``.
    abundance_quantile_scope
        ``"pooled"`` (default) computes the ``abundance_keep_q`` cutoff over
        all spots. ``"section"`` computes it within each section given by
        ``spot_section_ids``, so every section keeps its own top spots.
    lam_assign
        Weight of the module-assignment (clustering) loss. Formerly ``alpha``;
        ``alpha=`` still works but is deprecated.
    lam_cohesion
        Weight of the within-layer graph cohesion loss, either one value for
        every layer or one value per layer.
    cohesion_loss_type
        Within-layer graph cohesion objective. ``"log_sigmoid"`` applies the
        original unweighted ``-log(sigmoid(q_u^T q_v))`` loss to positive
        graph edges. ``"laplacian"`` applies the positive-edge-weighted,
        normalized graph Laplacian loss ``Tr(Q^T L Q) / sum(A_positive)``.
    protect_layers
        Optional set of layer indices that must receive zero gradient from
        cross-layer alignment with an unprotected partner. For a pair
        ``(i, j)`` where exactly one side is protected, only the loss term
        that trains the unprotected side is computed; the protected side's
        assignment and the resulting OT/affinity correspondence are both
        detached, so it acts as a frozen teacher and cannot be pulled by a
        noisy partner. Pairs where both or neither side is protected are
        unaffected and keep the original symmetric co-training loss.
    """

    def __init__(
        self,
        dims,
        n_clusters,
        x_dim=None,
        *,
        affinity_mode="weighted",
        abundance_keep_q=0.80,
        abundance_quantile_scope="pooled",
        lam_cross=1.0,
        lam_cohesion=0.0,
        cohesion_loss_type="log_sigmoid",
        #lam_balance=0.1,
        lam_assign=1.0,
        ot_eps=0.05,
        ot_iters=50,
        detach_ot=True,
        unbalanced_tau=0.1,
        cache_static_inputs=True,
        protect_layers=None,
        alpha=None,
    ):
        super().__init__()
        if alpha is not None:
            warnings.warn(
                "'alpha' was renamed to 'lam_assign' (weight of the module "
                "assignment loss); 'alpha' will be removed in a later version",
                DeprecationWarning,
                stacklevel=3,
            )
            lam_assign = alpha

        if affinity_mode not in {"weighted", "high_abundance"}:
            raise ValueError(
                "affinity_mode must be 'weighted' or 'high_abundance'"
            )
        if abundance_keep_q is not None and not (
            0.0 <= float(abundance_keep_q) < 1.0
        ):
            raise ValueError("abundance_keep_q must be in [0, 1) or None")
        if abundance_quantile_scope not in {"pooled", "section"}:
            raise ValueError(
                "abundance_quantile_scope must be 'pooled' or 'section'"
            )

        cohesion_loss_type = str(cohesion_loss_type).lower().replace(
            "-", "_"
        )
        if cohesion_loss_type == "logsigmoid":
            cohesion_loss_type = "log_sigmoid"
        if cohesion_loss_type not in {"log_sigmoid", "laplacian"}:
            raise ValueError(
                "cohesion_loss_type must be 'log_sigmoid' or 'laplacian'"
            )

        self.dims = [list(layer_dims) for layer_dims in dims]
        self.n_networks = len(self.dims)
        self.n_clusters = [int(value) for value in n_clusters]
        if len(self.n_clusters) != self.n_networks:
            raise ValueError("n_clusters must have one value per layer")

        self.affinity_mode = affinity_mode
        self.abundance_keep_q = abundance_keep_q
        self.abundance_quantile_scope = abundance_quantile_scope
        self.lam_cross = float(lam_cross)
        self.cohesion_loss_type = cohesion_loss_type
        #self.lam_balance = float(lam_balance)
        self.lam_assign = float(lam_assign)
        self.ot_eps = float(ot_eps)
        self.ot_iters = int(ot_iters)
        self.detach_ot = bool(detach_ot)
        # Marginal-relaxation strength (Chizat et al. 2018 generalized
        # Sinkhorn) for c_mode="ot_unbalanced": None => exactly the
        # original hard-uniform-marginal balanced OT (unchanged
        # behavior). A finite value lets the coupling's row/column
        # totals deviate from the uniform 1/n quota when the affinity
        # evidence supports it -- e.g. a genuinely irregular many-to-one
        # correspondence (one target module absorbing more source
        # modules than others) no longer gets artificially redistributed
        # the way hard-marginal OT forces it to.
        self.unbalanced_tau = (
            None if unbalanced_tau is None else float(unbalanced_tau)
        )
        self.cache_static_inputs = bool(cache_static_inputs)
        self.protect_layers = (
            set() if protect_layers is None
            else {int(index) for index in protect_layers}
        )
        invalid_protect_layers = self.protect_layers - set(range(self.n_networks))
        if invalid_protect_layers:
            raise ValueError(
                "protect_layers contains out-of-range layer indices: "
                f"{sorted(invalid_protect_layers)}"
            )

        if isinstance(lam_cohesion, (list, tuple, np.ndarray)):
            if len(lam_cohesion) != self.n_networks:
                raise ValueError(
                    "lam_cohesion must have one value per layer"
                )
            self.lam_cohesion = [float(value) for value in lam_cohesion]
        else:
            self.lam_cohesion = [
                float(lam_cohesion)
            ] * self.n_networks

        if x_dim is None:
            x_dim = self.dims[0][0]
        self.x_dim = int(x_dim)

        self.encoders = nn.ModuleList(
            [
                _GraphEncoder(self.x_dim, self.dims[i])
                for i in range(self.n_networks)
            ]
        )
        self.assignments = nn.ModuleList(
            [
                nn.Linear(
                    self.dims[i][-1],
                    self.n_clusters[i],
                )
                for i in range(self.n_networks)
            ]
        )
        for layer in self.assignments:
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

        self.layer_pairs = [
            (i, j)
            for i in range(self.n_networks)
            for j in range(i + 1, self.n_networks)
        ]
        self._adjacency_cache = {}
        self._tensor_cache = {}
        self._signed_cross_cache = {}
        self._spot_graph_cache = {}
        self._positive_edge_cache = {}

    def clear_input_cache(self):
        self._adjacency_cache.clear()
        self._tensor_cache.clear()
        self._signed_cross_cache.clear()
        self._spot_graph_cache.clear()
        self._positive_edge_cache.clear()

    def _cache_key(self, index, value, device):
        if torch.is_tensor(value):
            if _is_sparse(value):
                sparse_value = _as_sparse_coo(value)
                identity = (
                    sparse_value.indices().data_ptr(),
                    sparse_value.values().data_ptr(),
                )
            else:
                identity = value.data_ptr()
            dtype = value.dtype
        else:
            identity = id(value)
            dtype = getattr(value, "dtype", type(value))
        return (
            index,
            tuple(value.shape),
            str(device),
            str(dtype),
            identity,
        )

    def _static_tensor(
        self,
        index,
        value,
        device,
        *,
        dtype=torch.float32,
        kind="input",
    ):
        if not self.cache_static_inputs:
            return _to_tensor(value, device=device, dtype=dtype)
        key = (
            kind,
            *self._cache_key(index, value, device),
            str(dtype),
        )
        if key not in self._tensor_cache:
            self._tensor_cache[key] = _to_tensor(
                value,
                device=device,
                dtype=dtype,
            )
        return self._tensor_cache[key]

    def _encoder_adj(self, A, layer_index):
        key = self._cache_key(layer_index, A, A.device)
        if (
            self.cache_static_inputs
            and key in self._adjacency_cache
        ):
            return self._adjacency_cache[key]
        output = _encoder_adjacency(A)
        if self.cache_static_inputs:
            self._adjacency_cache[key] = output
        return output

    def _cluster_loss(self, Q, n_clusters, device):
        sharpness = -F.logsigmoid((Q * Q).sum(dim=1)).mean()
        mean_assignment = Q.mean(dim=0)
        uniform = torch.full(
            (n_clusters,),
            1.0 / float(n_clusters),
            device=device,
            dtype=Q.dtype,
        )
        balance = torch.sum(
            mean_assignment
            * torch.log(
                (mean_assignment + 1e-12)
                / (uniform + 1e-12)
            )
        )
        # return (
        #     (1.0 - self.lam_balance) * sharpness
        #     + self.lam_balance * balance
        # )
        return (sharpness+ balance)

    @staticmethod
    def _signed_decoder(embedding):
        normalized = F.normalize(embedding, dim=1)
        return normalized @ normalized.T

    def _positive_edges(self, A, layer_index):
        key = self._cache_key(layer_index, A, A.device)
        if self.cache_static_inputs and key in self._positive_edge_cache:
            return self._positive_edge_cache[key]

        if _is_sparse(A):
            sparse_A = _as_sparse_coo(A)
            positive_mask = sparse_A.values() > 0
            edge_index = sparse_A.indices()[:, positive_mask]
            edge_weight = sparse_A.values()[positive_mask]
        else:
            edge_index = torch.nonzero(A > 0, as_tuple=False).T
            edge_weight = A[edge_index[0], edge_index[1]]
        result = (edge_index, edge_weight)
        if self.cache_static_inputs:
            self._positive_edge_cache[key] = result
        return result

    def _log_sigmoid_cohesion_loss(self, Q, A, layer_index):
        edge_index, _ = self._positive_edges(A, layer_index)
        if edge_index.shape[1] == 0:
            return torch.zeros((), device=A.device, dtype=A.dtype)
        assignment_similarity = (
            Q[edge_index[0]] * Q[edge_index[1]]
        ).sum(dim=1)
        return -F.logsigmoid(
            assignment_similarity
        ).mean()

    def _laplacian_cohesion_loss(self, Q, A, layer_index, eps=1e-8):
        edge_index, edge_weight = self._positive_edges(A, layer_index)
        if edge_index.shape[1] == 0:
            return torch.zeros((), device=A.device, dtype=A.dtype)
        assignment_difference = (
            Q[edge_index[0]] - Q[edge_index[1]]
        )
        squared_distance = assignment_difference.square().sum(dim=1)
        # 1/2 sum_uv A_uv ||q_u-q_v||^2 = Tr(Q^T L Q).
        return 0.5 * (
            edge_weight * squared_distance
        ).sum() / edge_weight.sum().clamp_min(eps)

    def _cohesion_loss(self, Q, A, layer_index):
        if self.cohesion_loss_type == "laplacian":
            return self._laplacian_cohesion_loss(Q, A, layer_index)
        return self._log_sigmoid_cohesion_loss(Q, A, layer_index)

    @staticmethod
    def _reconstruction_loss(embedding, A):
        """Exact off-diagonal decoder MSE without forming the dense decoder."""
        normalized = F.normalize(embedding, dim=1)
        n_nodes = normalized.shape[0]
        denominator = n_nodes * (n_nodes - 1)
        if denominator <= 0:
            return torch.zeros((), device=A.device, dtype=A.dtype)

        # ||ZZ' - A||_F^2 = ||Z'Z||_F^2 - 2<ZZ', A> + ||A||_F^2.
        small_gram = normalized.T @ normalized
        prediction_sq_sum = small_gram.square().sum()
        if _is_sparse(A):
            sparse_A = _as_sparse_coo(A)
            target_times_embedding = torch.sparse.mm(sparse_A, normalized)
            target_sq_sum = sparse_A.values().square().sum()
            indices = sparse_A.indices()
            diagonal_mask = indices[0] == indices[1]
            target_diagonal = torch.zeros(
                n_nodes,
                device=A.device,
                dtype=A.dtype,
            )
            if torch.any(diagonal_mask):
                target_diagonal.scatter_add_(
                    0,
                    indices[0, diagonal_mask],
                    sparse_A.values()[diagonal_mask],
                )
        else:
            target_times_embedding = A @ normalized
            target_sq_sum = A.square().sum()
            target_diagonal = torch.diagonal(A)

        cross_term = (normalized * target_times_embedding).sum()
        prediction_diagonal = normalized.square().sum(dim=1)
        diagonal_error = (
            prediction_diagonal - target_diagonal
        ).square().sum()
        off_diagonal_error = (
            prediction_sq_sum
            - 2.0 * cross_term
            + target_sq_sum
            - diagonal_error
        )
        return off_diagonal_error / float(denominator)

    def _signed_cross_parts(self, cache_id, S, eps=1e-8):
        key = (
            cache_id,
            tuple(S.shape),
            str(S.device),
            str(S.dtype),
            S.data_ptr(),
        )
        if self.cache_static_inputs and key in self._signed_cross_cache:
            return self._signed_cross_cache[key]

        positive = torch.clamp(S, min=0.0)
        negative = torch.clamp(-S, min=0.0)
        positive_confidence = positive.max(
            dim=1,
            keepdim=True,
        ).values
        row_mask = (
            positive.sum(dim=1, keepdim=True) > eps
        ).to(S.dtype)
        positive = positive / (
            positive.sum(dim=1, keepdim=True) + eps
        )
        result = (
            positive,
            negative,
            row_mask,
            positive_confidence,
        )
        if self.cache_static_inputs:
            self._signed_cross_cache[key] = result
        return result

    @staticmethod
    def _zscore_columns(X, eps=1e-8):
        mean = X.mean(dim=0, keepdim=True)
        std = X.std(
            dim=0,
            unbiased=False,
            keepdim=True,
        ).clamp_min(eps)
        return (X - mean) / std

    def _zscore_by_section(
        self,
        X,
        section_ids=None,
        eps=1e-8,
    ):
        if section_ids is None:
            return self._zscore_columns(X, eps=eps)
        section_ids = section_ids.reshape(-1)
        if section_ids.shape[0] != X.shape[0]:
            raise ValueError(
                "spot_section_ids length does not match n_spots"
            )
        output = torch.empty_like(X)
        for section in torch.unique(section_ids):
            keep = section_ids == section
            output[keep] = self._zscore_columns(
                X[keep],
                eps=eps,
            )
        return output

    @staticmethod
    def _module_scores(Xsp, Q, eps=1e-8):
        normalized_Q = Q / Q.sum(
            dim=0,
            keepdim=True,
        ).clamp_min(eps)
        return Xsp @ normalized_Q

    @staticmethod
    def _one_vs_rest(profile):
        n_modules = profile.shape[1]
        if n_modules <= 1:
            return profile
        rest_mean = (
            profile.sum(dim=1, keepdim=True) - profile
        ) / float(n_modules - 1)
        return profile - rest_mean

    def _module_profile(self, Xsp, Q, section_ids=None):
        score = self._module_scores(Xsp, Q)
        score = self._zscore_by_section(
            score,
            section_ids=section_ids,
        )
        one_vs_rest = self._zscore_columns(
            self._one_vs_rest(score)
        )
        return score, one_vs_rest

    @staticmethod
    def _prepare_spot_graph(spot_W, eps=1e-8):
        if spot_W is None:
            raise ValueError(
                "spot_W is required for the spatial module affinity"
            )
        if _is_sparse(spot_W):
            output = _as_sparse_coo(spot_W)
            indices = output.indices()
            values = output.values()
            off_diagonal = indices[0] != indices[1]
            indices = indices[:, off_diagonal]
            values = values[off_diagonal]
            row_sum = torch.zeros(
                output.shape[0],
                device=output.device,
                dtype=output.dtype,
            )
            row_sum.scatter_add_(0, indices[0], values)
            values = values / (row_sum[indices[0]] + eps)
            return torch.sparse_coo_tensor(
                indices,
                values,
                output.shape,
                device=output.device,
                dtype=output.dtype,
                check_invariants=False,
            ).coalesce()

        output = spot_W.clone()
        output.fill_diagonal_(0.0)
        return _row_normalize(output, eps=eps)

    def _prepared_spot_graph(self, spot_W):
        key = self._cache_key("spot_W", spot_W, spot_W.device)
        if self.cache_static_inputs and key in self._spot_graph_cache:
            return self._spot_graph_cache[key]
        output = self._prepare_spot_graph(spot_W)
        if self.cache_static_inputs:
            self._spot_graph_cache[key] = output
        return output

    @staticmethod
    def _principal_submatrix(matrix, indices):
        if not _is_sparse(matrix):
            return matrix.index_select(0, indices).index_select(1, indices)

        matrix = _as_sparse_coo(matrix)
        old_indices = matrix.indices()
        remap = torch.full(
            (matrix.shape[0],),
            -1,
            device=matrix.device,
            dtype=torch.long,
        )
        remap[indices] = torch.arange(indices.numel(), device=matrix.device)
        new_rows = remap[old_indices[0]]
        new_cols = remap[old_indices[1]]
        keep = (new_rows >= 0) & (new_cols >= 0)
        new_indices = torch.stack([new_rows[keep], new_cols[keep]])
        return torch.sparse_coo_tensor(
            new_indices,
            matrix.values()[keep],
            (indices.numel(), indices.numel()),
            device=matrix.device,
            dtype=matrix.dtype,
            check_invariants=False,
        ).coalesce()

    def _combine_weights(self, left=None, right=None):
        if left is None and right is None:
            return None
        if left is None:
            return right
        if right is None:
            return left
        return torch.sqrt(
            torch.clamp(left * right, min=0.0)
        )

    def _weighted_correlation(
        self,
        X,
        Y,
        weight=None,
        eps=1e-8,
    ):
        if weight is None:
            Xz = self._zscore_columns(X, eps=eps)
            Yz = self._zscore_columns(Y, eps=eps)
            return Xz.T @ Yz / max(1, X.shape[0])

        weight = weight.reshape(-1, 1).clamp_min(0.0)
        denominator = weight.sum().clamp_min(eps)
        mean_x = (weight * X).sum(
            dim=0,
            keepdim=True,
        ) / denominator
        mean_y = (weight * Y).sum(
            dim=0,
            keepdim=True,
        ) / denominator
        centered_x = X - mean_x
        centered_y = Y - mean_y
        std_x = torch.sqrt(
            (
                weight
                * centered_x
                * centered_x
            ).sum(dim=0, keepdim=True)
            / denominator
        ).clamp_min(eps)
        std_y = torch.sqrt(
            (
                weight
                * centered_y
                * centered_y
            ).sum(dim=0, keepdim=True)
            / denominator
        ).clamp_min(eps)
        Xz = centered_x / std_x
        Yz = centered_y / std_y
        return Xz.T @ (weight * Yz) / denominator

    def _lee_from_lags(
        self,
        X,
        Y,
        lagged_X,
        lagged_Y,
        weight=None,
    ):
        left_to_right = self._weighted_correlation(
            X,
            lagged_Y,
            weight=weight,
        )
        right_to_left = self._weighted_correlation(
            Y,
            lagged_X,
            weight=weight,
        ).T
        return 0.5 * (left_to_right + right_to_left)

    def _lee_from_graph(
        self,
        X,
        Y,
        spot_W,
        weight=None,
    ):
        return self._lee_from_lags(
            X,
            Y,
            spot_W @ X,
            spot_W @ Y,
            weight=weight,
        )

    @property
    def alpha(self):
        """Deprecated name of :attr:`lam_assign`."""
        warnings.warn("'alpha' was renamed to 'lam_assign'", DeprecationWarning, stacklevel=2)
        return self.lam_assign

    def _abundance_cutoff(self, weight, section_ids=None):
        """Per-spot keep_q cutoff: one value overall, or one per section."""
        q = float(self.abundance_keep_q)
        if self.abundance_quantile_scope == "pooled":
            return torch.quantile(weight.detach(), q)
        if section_ids is None:
            raise ValueError(
                "abundance_quantile_scope='section' requires spot_section_ids"
            )
        section_ids = section_ids.reshape(-1)
        if section_ids.shape[0] != weight.shape[0]:
            raise ValueError(
                "spot_section_ids length does not match the abundance weights"
            )
        cutoff = torch.empty_like(weight)
        for section in torch.unique(section_ids):
            in_section = section_ids == section
            cutoff[in_section] = torch.quantile(
                weight[in_section].detach(),
                q,
            )
        return cutoff

    def _high_abundance_mask(
        self,
        left_weight=None,
        right_weight=None,
        section_ids=None,
    ):
        if self.abundance_keep_q is None:
            return None
        masks = []
        for weight in (left_weight, right_weight):
            if weight is None:
                continue
            weight = weight.reshape(-1).clamp_min(0.0)
            cutoff = self._abundance_cutoff(weight, section_ids)
            masks.append(weight >= cutoff)
        if not masks:
            return None

        keep = masks[0]
        for mask in masks[1:]:
            keep = keep & mask
        n_kept = int(keep.sum().item())
        if n_kept < 3:
            raise ValueError(
                f"abundance_keep_q={self.abundance_keep_q} "
                f"leaves only {n_kept} spots; lower the quantile"
            )
        return keep

    def _module_affinity(
        self,
        left_profile,
        right_profile,
        left_lag,
        right_lag,
        spot_W,
        left_weight=None,
        right_weight=None,
        section_ids=None,
    ):
        if self.affinity_mode == "weighted":
            pair_weight = self._combine_weights(
                left_weight,
                right_weight,
            )
            return self._lee_from_lags(
                left_profile,
                right_profile,
                left_lag,
                right_lag,
                weight=pair_weight,
            )

        keep = self._high_abundance_mask(
            left_weight,
            right_weight,
            section_ids=section_ids,
        )
        if keep is None:
            return self._lee_from_graph(
                left_profile,
                right_profile,
                spot_W,
            )
        indices = torch.nonzero(
            keep,
            as_tuple=False,
        ).reshape(-1)
        subset_W = self._principal_submatrix(spot_W, indices)
        subset_W = self._prepare_spot_graph(subset_W)
        return self._lee_from_graph(
            left_profile[keep],
            right_profile[keep],
            subset_W,
        )

    def _sinkhorn(self, cost, tiny=1e-8, marginal_relaxation=None):
        """Entropic-regularized OT via Sinkhorn scaling.

        ``marginal_relaxation=None`` reproduces the original hard-uniform-
        marginal (balanced) OT exactly -- the scaling update is the
        classic ``u = a / (Kv)`` with no exponent. A finite
        ``marginal_relaxation`` (tau) instead runs the generalized
        Sinkhorn update for entropic-regularized UNBALANCED OT (Chizat
        et al. 2018): each scaling update is raised to the power
        ``tau / (tau + ot_eps)`` in (0, 1], which softens (rather than
        hard-enforces) the uniform row/column marginals -- tau -> inf
        recovers exactly the balanced case; smaller tau lets the coupling's
        row/column totals deviate from 1/n when the affinity evidence
        supports an irregular (non-uniform) correspondence.
        """
        n_left, n_right = cost.shape
        left_marginal = torch.full(
            (n_left,),
            1.0 / float(n_left),
            device=cost.device,
            dtype=cost.dtype,
        )
        right_marginal = torch.full(
            (n_right,),
            1.0 / float(n_right),
            device=cost.device,
            dtype=cost.dtype,
        )
        kernel = torch.exp(
            -cost / max(self.ot_eps, tiny)
        ).clamp_min(tiny)
        left_scale = torch.ones_like(left_marginal)
        right_scale = torch.ones_like(right_marginal)
        if marginal_relaxation is None:
            exponent = 1.0
        else:
            tau = float(marginal_relaxation)
            exponent = tau / (tau + max(self.ot_eps, tiny))
        for _ in range(self.ot_iters):
            left_scale = (
                left_marginal / (kernel @ right_scale + tiny)
            ) ** exponent
            right_scale = (
                right_marginal / (kernel.T @ left_scale + tiny)
            ) ** exponent
        return (
            left_scale[:, None]
            * kernel
            * right_scale[None, :]
        )

    def _ot_map(self, affinity, eps=1e-8, marginal_relaxation=None):
        clipped = torch.clamp(affinity, -1.0, 1.0)
        coupling = self._sinkhorn(
            0.5 * (1.0 - clipped),
            marginal_relaxation=marginal_relaxation,
        )
        forward_correspondence = _row_normalize(
            coupling,
            eps=eps,
        )
        reverse_correspondence = _row_normalize(
            coupling.T,
            eps=eps,
        )
        if self.detach_ot:
            forward_correspondence = (
                forward_correspondence.detach()
            )
            reverse_correspondence = (
                reverse_correspondence.detach()
            )
            coupling = coupling.detach()
        return (
            forward_correspondence,
            reverse_correspondence,
            coupling,
        )

    @staticmethod
    def _affinity_map(affinity, eps=1e-8):
        """Build directional maps by row-normalizing positive affinity."""
        positive = torch.clamp(affinity, min=0.0)
        forward_correspondence = _row_normalize(positive, eps=eps)
        reverse_correspondence = _row_normalize(positive.T, eps=eps)
        denominator = positive.sum().clamp_min(eps)
        coupling = positive / denominator
        return (
            forward_correspondence,
            reverse_correspondence,
            coupling,
        )

    @staticmethod
    def _positive_cross_loss(
        Q_source,
        Q_target,
        target_to_source,
        positive,
        row_mask,
        eps=1e-8,
    ):
        """Align one source layer with positive evidence from a target layer."""
        propagated = (
            positive
            @ Q_target
            @ target_to_source
        )
        positive_error = (
            (propagated - Q_source) ** 2
        ) * row_mask
        positive_loss = positive_error.sum() / (
            row_mask.sum() * Q_source.shape[1] + eps
        )
        return positive_loss

    @staticmethod
    def _negative_cross_loss(
        Q_left,
        Q_right,
        reverse_correspondence,
        negative,
        eps=1e-8,
    ):
        """Penalize negative feature pairs assigned to corresponding modules."""
        mapped_right = Q_right @ reverse_correspondence
        assignment_similarity = Q_left @ mapped_right.T
        return (
            negative * assignment_similarity
        ).sum() / (negative.sum() + eps)

    def forward(
        self,
        adjs,
        s_sim,
        xs,
        Xsp,
        spot_W,
        Xsp_weights=None,
        spot_section_ids=None,
        c_mode="ot_unbalanced",
    ):
        if c_mode not in {"ot_unbalanced", "affinity"}:
            raise ValueError(
                "c_mode must be 'ot_unbalanced' or 'affinity'"
            )
        if not (
            len(adjs)
            == len(xs)
            == len(Xsp)
            == self.n_networks
        ):
            raise ValueError("Input lists must match the number of layers")

        device = next(self.parameters()).device
        collect_state = not self.training

        adjacency_tensors = [
            self._static_tensor(
                i,
                value,
                device,
                kind="adj",
            )
            for i, value in enumerate(adjs)
        ]
        feature_tensors = [
            self._static_tensor(
                i,
                value,
                device,
                kind="xs",
            )
            for i, value in enumerate(xs)
        ]
        spatial_tensors = [
            self._static_tensor(
                i,
                value,
                device,
                kind="xsp",
            )
            for i, value in enumerate(Xsp)
        ]
        spot_W_tensor = self._static_tensor(
            "spot_W",
            spot_W,
            device,
            kind="spot_W",
        )
        spot_W_tensor = self._prepared_spot_graph(
            spot_W_tensor
        )

        if Xsp_weights is None:
            weight_tensors = [None] * self.n_networks
        else:
            weight_tensors = [
                None
                if value is None
                else self._static_tensor(
                    i,
                    value,
                    device,
                    kind="xsp_weight",
                )
                for i, value in enumerate(Xsp_weights)
            ]

        if spot_section_ids is None:
            section_tensors = [None] * self.n_networks
        else:
            if isinstance(spot_section_ids, (list, tuple)):
                section_values = list(spot_section_ids)
            else:
                section_values = [
                    spot_section_ids
                ] * self.n_networks
            section_tensors = [
                None
                if value is None
                else self._static_tensor(
                    i,
                    value,
                    device,
                    dtype=torch.long,
                    kind="spot_section",
                )
                for i, value in enumerate(section_values)
            ]

        self.emb = [None] * self.n_networks
        self.q = [None] * self.n_networks
        self.active_k = [0] * self.n_networks
        self.A_pred = (
            [None] * self.n_networks
            if collect_state
            else None
        )
        self.sim = (
            [
                [None] * self.n_networks
                for _ in range(self.n_networks)
            ]
            if collect_state
            else None
        )
        self.cross_affinity = (
            [
                [None] * self.n_networks
                for _ in range(self.n_networks)
            ]
            if collect_state
            else None
        )
        self.ot_coupling = (
            [
                [None] * self.n_networks
                for _ in range(self.n_networks)
            ]
            if collect_state
            else None
        )
        self.cross_evidence = (
            [
                [None] * self.n_networks
                for _ in range(self.n_networks)
            ]
            if collect_state
            else None
        )
        self.module_score = (
            [None] * self.n_networks
            if collect_state
            else None
        )
        self.module_ovr = (
            [None] * self.n_networks
            if collect_state
            else None
        )

        zero = torch.zeros((), device=device)
        self.reconstruction_loss = zero.clone()
        self.cluster_loss = zero.clone()
        self.align_loss = zero.clone()
        self.cross_pos_loss = zero.clone()
        self.cross_neg_loss = zero.clone()
        self.cohesion_loss = zero.clone()
        weighted_cohesion_loss = zero.clone()

        module_profiles = [None] * self.n_networks
        lagged_profiles = [None] * self.n_networks

        for i in range(self.n_networks):
            A = adjacency_tensors[i]
            encoder_A = self._encoder_adj(A, i)
            embedding = self.encoders[i](
                encoder_A,
                feature_tensors[i],
            )
            assignment = torch.softmax(
                self.assignments[i](embedding),
                dim=1,
            )

            self.emb[i] = embedding
            self.q[i] = assignment
            if collect_state:
                # Evaluation and downstream plots retain the same dense A_pred.
                self.A_pred[i] = self._signed_decoder(embedding)

            # Same ordinary MSE over every off-diagonal edge and nonedge,
            # evaluated algebraically without materializing an n-by-n decoder.
            self.reconstruction_loss = (
                self.reconstruction_loss
                + self._reconstruction_loss(embedding, A)
            )
            self.cluster_loss = (
                self.cluster_loss
                + self._cluster_loss(
                    assignment,
                    self.n_clusters[i],
                    device,
                )
            )
            cohesion = self._cohesion_loss(assignment, A, i)
            self.cohesion_loss = (
                self.cohesion_loss + cohesion
            )
            weighted_cohesion_loss = (
                weighted_cohesion_loss
                + self.lam_cohesion[i] * cohesion
            )
            self.active_k[i] = int(
                (
                    assignment.argmax(dim=1)
                    .bincount(
                        minlength=self.n_clusters[i]
                    )
                    > 0
                ).sum().item()
            )

        for i in range(self.n_networks):
            assignment_for_ot = (
                self.q[i].detach()
                if self.detach_ot
                else self.q[i]
            )
            score, profile = self._module_profile(
                spatial_tensors[i],
                assignment_for_ot,
                section_ids=section_tensors[i],
            )
            module_profiles[i] = profile
            lagged_profiles[i] = spot_W_tensor @ profile
            if collect_state:
                self.module_score[i] = score
                self.module_ovr[i] = profile

        for i, j in self.layer_pairs:
            if (
                s_sim[i][j] is None
                and s_sim[j][i] is None
            ):
                continue

            if s_sim[i][j] is not None:
                signed_similarity = self._static_tensor(
                    (i, j),
                    s_sim[i][j],
                    device,
                    kind="s_sim",
                )
                cache_id = (i, j, "direct")
            else:
                signed_similarity = self._static_tensor(
                    (j, i),
                    s_sim[j][i],
                    device,
                    kind="s_sim",
                ).T
                cache_id = (i, j, "transpose")

            (
                positive,
                negative,
                row_mask,
                positive_confidence,
            ) = (
                self._signed_cross_parts(
                    cache_id,
                    signed_similarity,
                )
            )
            (
                reverse_positive,
                reverse_negative,
                reverse_row_mask,
                reverse_positive_confidence,
            ) = self._signed_cross_parts(
                (i, j, "reverse"),
                signed_similarity.T,
            )
            affinity = self._module_affinity(
                module_profiles[i],
                module_profiles[j],
                lagged_profiles[i],
                lagged_profiles[j],
                spot_W_tensor,
                left_weight=weight_tensors[i],
                right_weight=weight_tensors[j],
                section_ids=(
                    section_tensors[i]
                    if section_tensors[i] is not None
                    else section_tensors[j]
                ),
            )
            if c_mode == "affinity":
                (
                    forward_correspondence,
                    reverse_correspondence,
                    coupling,
                ) = self._affinity_map(affinity)
            else:
                (
                    forward_correspondence,
                    reverse_correspondence,
                    coupling,
                ) = self._ot_map(
                    affinity,
                    marginal_relaxation=self.unbalanced_tau,
                )
            i_protected = i in self.protect_layers
            j_protected = j in self.protect_layers
            if j_protected and not i_protected:
                # Only i is trained from this pair. j is a frozen teacher:
                # both its live assignment and the correspondence derived
                # from it are detached, so no gradient from this pair can
                # reach j regardless of how noisy i's evidence is.
                positive_loss = self._positive_cross_loss(
                    self.q[i],
                    self.q[j].detach(),
                    reverse_correspondence.detach(),
                    positive,
                    row_mask,
                )
                negative_loss = self._negative_cross_loss(
                    self.q[i],
                    self.q[j].detach(),
                    reverse_correspondence.detach(),
                    negative,
                )
            elif i_protected and not j_protected:
                # Mirror image: only j is trained, i is the frozen teacher.
                positive_loss = self._positive_cross_loss(
                    self.q[j],
                    self.q[i].detach(),
                    forward_correspondence.detach(),
                    reverse_positive,
                    reverse_row_mask,
                )
                negative_loss = self._negative_cross_loss(
                    self.q[j],
                    self.q[i].detach(),
                    forward_correspondence.detach(),
                    reverse_negative,
                )
            else:
                # Both or neither protected: original symmetric co-training.
                left_positive_loss = self._positive_cross_loss(
                    self.q[i],
                    self.q[j],
                    reverse_correspondence,
                    positive,
                    row_mask,
                )
                right_positive_loss = self._positive_cross_loss(
                    self.q[j],
                    self.q[i],
                    forward_correspondence,
                    reverse_positive,
                    reverse_row_mask,
                )
                positive_loss = 0.5 * (
                    left_positive_loss + right_positive_loss
                )
                left_negative_loss = self._negative_cross_loss(
                    self.q[i],
                    self.q[j],
                    reverse_correspondence,
                    negative,
                )
                right_negative_loss = self._negative_cross_loss(
                    self.q[j],
                    self.q[i],
                    forward_correspondence,
                    reverse_negative,
                )
                negative_loss = 0.5 * (
                    left_negative_loss + right_negative_loss
                )
            loss = positive_loss + negative_loss

            if collect_state:
                self.sim[i][j] = forward_correspondence
                self.sim[j][i] = reverse_correspondence
                self.cross_affinity[i][j] = affinity
                self.cross_affinity[j][i] = affinity.T
                self.ot_coupling[i][j] = coupling
                self.ot_coupling[j][i] = coupling.T
                self.cross_evidence[i][j] = (
                    positive_confidence
                )
                self.cross_evidence[j][i] = (
                    reverse_positive_confidence
                )

            self.align_loss = self.align_loss + loss
            self.cross_pos_loss = (
                self.cross_pos_loss + positive_loss
            )
            self.cross_neg_loss = (
                self.cross_neg_loss + negative_loss
            )

        self.all_loss = (
            self.reconstruction_loss
            + self.lam_assign * self.cluster_loss
            + weighted_cohesion_loss
            + self.lam_cross * self.align_loss
        )
        return (
            self.emb,
            self.A_pred,
            self.q,
            self.sim,
            self.all_loss,
            self.cluster_loss,
            self.reconstruction_loss,
            self.align_loss,
            self.cohesion_loss,
        )


__all__ = ["InterlaceCore"]

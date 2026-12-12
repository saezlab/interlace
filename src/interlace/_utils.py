"""Small array/tensor conversion helpers shared across the package."""

from __future__ import annotations

import pickle

import numpy as np
import scipy.sparse as sp
import torch


def to_dense_float32(X):
    if sp.issparse(X):
        X = X.toarray()
    return np.asarray(X, dtype=np.float32)


def to_nonnegative_float32(X):
    """Convert a matrix to float32 without densifying sparse inputs."""
    if sp.issparse(X):
        output = X.tocsr(copy=True).astype(np.float32, copy=False)
        output.data = np.maximum(output.data, 0.0)
        output.eliminate_zeros()
        return output
    return np.clip(np.asarray(X, dtype=np.float32), 0.0, None)


def to_torch_sparse_float32(X):
    """Convert a SciPy sparse matrix to a coalesced PyTorch COO tensor."""
    if torch.is_tensor(X):
        return X.to(dtype=torch.float32)
    coo = sp.coo_matrix(X, dtype=np.float32)
    indices = torch.from_numpy(
        np.vstack((coo.row, coo.col)).astype(np.int64, copy=False)
    )
    values = torch.from_numpy(coo.data.astype(np.float32, copy=False))
    return torch.sparse_coo_tensor(
        indices,
        values,
        size=coo.shape,
        dtype=torch.float32,
        check_invariants=False,
    ).coalesce()


def to_numpy(value):
    if torch.is_tensor(value):
        value = value.detach().cpu()
        if value.layout != torch.strided:
            value = value.to_dense()
        return value.numpy()
    if sp.issparse(value):
        return value.toarray()
    return np.asarray(value)


class _NumpyCompatUnpickler(pickle.Unpickler):
    """Unpickler that maps ``numpy.core`` <-> ``numpy._core`` module paths."""

    def find_class(self, module, name):
        numpy_major = int(np.__version__.split(".", 1)[0])
        if numpy_major >= 2:
            if module == "numpy.core" or module.startswith("numpy.core."):
                module = module.replace("numpy.core", "numpy._core", 1)
        elif module == "numpy._core" or module.startswith("numpy._core."):
            module = module.replace("numpy._core", "numpy.core", 1)
        return super().find_class(module, name)


def read_pickle(path):
    """Load a pickle written under NumPy 1.x or 2.x with either NumPy version.

    Only open pickle files you trust: unpickling can run arbitrary code.
    """
    with open(path, "rb") as handle:
        return _NumpyCompatUnpickler(handle).load()


__all__ = [
    "read_pickle",
    "to_dense_float32",
    "to_nonnegative_float32",
    "to_numpy",
    "to_torch_sparse_float32",
]

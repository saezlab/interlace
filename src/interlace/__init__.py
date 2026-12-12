"""INTERLACE: joint module discovery across spatial multilayer feature graphs.

Typical use::

    import interlace as il

    il.pp.build_adj(mdata, layers); il.pp.build_xsp(mdata, layers)
    il.pp.build_xs(mdata, layers); il.pp.build_s_sim(mdata, layers)
    inputs = il.InterlaceInputs.from_mudata(mdata, layers)
    model = il.INTERLACE(dims, n_clusters, x_dim=inputs.x_dim,
                         c_mode="ot_unbalanced", seed=42)
    model.fit(inputs)
    result = model.predict(inputs)

Submodules ``pp`` (preprocessing), ``tl`` (downstream tools), ``pl`` (plotting) and
``io`` (checkpoints, results in the MuData) are imported on first access.
"""

from importlib import import_module

from interlace.data import InterlaceInputs, InterlaceResult
from interlace.model import INTERLACE, InterlaceCore, seed_everything

__version__ = "0.1.0"

_LAZY = ("pp", "tl", "pl", "io")


def __getattr__(name):
    if name in _LAZY:
        return import_module(f"interlace.{name}")
    raise AttributeError(f"module 'interlace' has no attribute {name!r}")


def __dir__():
    return sorted(list(globals()) + list(_LAZY))


__all__ = [
    "INTERLACE",
    "InterlaceCore",
    "InterlaceInputs",
    "InterlaceResult",
    "seed_everything",
    "pp",
    "tl",
    "pl",
    "io",
    "__version__",
]

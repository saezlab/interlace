"""Lee's L: bivariate spatial association of two variables at the same spots (Lee 2001).

``lee_local`` computes Lee's L separately in each section. Within a section:

- weights: binary k-nearest-neighbour graph, an edge when either spot is among the other's k nearest neighbours,
  each spot its own neighbour (non-zero diagonal, as in Lee 2001 and ArcGIS), rows standardised to sum 1 (V);
- with x~ = V(x - mean x) and y~ = V(y - mean y), means over the section's spots:

      local   L_i = n * x~_i * y~_i / (sqrt(sum (x - mean x)^2) * sqrt(sum (y - mean y)^2))
      global  L   = mean_i L_i

  L_i = (V z_x)_i (V z_y)_i with z the z-scores in the section (population SD).

Lee, S.-I. (2001) Developing a bivariate spatial association measure: an integration of Pearson's r and
Moran's I. J Geograph Syst 3:369-385.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp


def _weights(coords, k):
    """Row-standardised binary k-NN weights of one section, each spot its own neighbour (sparse)."""
    from sklearn.neighbors import NearestNeighbors

    n = len(coords)
    kk = min(int(k), n - 1)
    _, nbr = NearestNeighbors(n_neighbors=kk + 1).fit(coords).kneighbors(coords)
    W = sp.csr_matrix((np.ones(n * kk), (np.repeat(np.arange(n), kk), nbr[:, 1:].ravel())), shape=(n, n))
    W = W.maximum(W.T).tolil()
    W.setdiag(1.0)
    W = W.tocsr()
    W.eliminate_zeros()
    degree = np.asarray(W.sum(axis=1)).ravel()
    return (sp.diags(1.0 / degree) @ W).tocsr(), degree.astype(int)


def lee_local(x, y, coords, sections=None, k=6):
    """Local and global Lee's L of ``x`` and ``y``, computed separately in each section.

    x, y
        Values per spot (length n). Non-finite values are set to 0.
    coords
        Spot coordinates (n x 2).
    sections
        Section of each spot. Weights, means and the global L are computed within each section.
        None: all spots form one section, named ``"all"``.
    k
        Neighbours per spot (6: the first ring of a Visium grid).

    Returns
    -------
    table
        DataFrame, one row per spot in the input order (index of ``x`` if it is a Series):

        - ``section``;
        - ``local``: local L_i;
        - ``z``: local L_i z-scored within the section;
        - ``x_lag``, ``y_lag``: spatially lagged centred values x~, y~;
        - ``quadrant``: ``"HH"`` (x~ > 0, y~ > 0), ``"LL"`` (both < 0), ``"HL"``, ``"LH"``;
        - ``n_neighbours``: neighbours of the spot including itself.

        Sections with fewer than 3 spots get NaN.
    global_l
        {section: global L}.
    """
    index = x.index if isinstance(x, pd.Series) else None
    x = np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    y = np.nan_to_num(np.asarray(y, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    coords = np.asarray(coords, dtype=np.float64)[:, :2]
    n = len(x)
    if len(y) != n or len(coords) != n:
        raise ValueError("x, y and coords must have one entry per spot.")
    sections = np.full(n, "all", dtype=object) if sections is None else np.asarray(sections).astype(str)

    out = {c: np.full(n, np.nan) for c in ("local", "z", "x_lag", "y_lag")}
    n_neighbours = np.zeros(n, dtype=int)
    global_l = {}
    for s in pd.unique(sections):
        m = np.flatnonzero(sections == s)
        if len(m) < 3:
            global_l[s] = np.nan
            continue
        W, degree = _weights(coords[m], k)
        xc, yc = x[m] - x[m].mean(), y[m] - y[m].mean()
        x_lag, y_lag = W @ xc, W @ yc
        denom = np.sqrt(np.sum(xc ** 2)) * np.sqrt(np.sum(yc ** 2))
        local = len(m) * x_lag * y_lag / max(denom, 1e-12)
        out["local"][m] = local
        out["z"][m] = (local - local.mean()) / max(local.std(), 1e-12)
        out["x_lag"][m] = x_lag
        out["y_lag"][m] = y_lag
        n_neighbours[m] = degree
        global_l[s] = float(local.mean())

    hx, hy = out["x_lag"] > 0, out["y_lag"] > 0
    quadrant = np.select([hx & hy, (out["x_lag"] < 0) & (out["y_lag"] < 0), hx, hy],
                         ["HH", "LL", "HL", "LH"], default="")
    quadrant[np.isnan(out["local"])] = ""
    table = pd.DataFrame({"section": sections, **out, "quadrant": quadrant, "n_neighbours": n_neighbours},
                         index=index)
    return table, global_l


__all__ = ["lee_local"]

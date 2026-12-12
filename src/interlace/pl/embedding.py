"""Embedding and module-density plots."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def plot_module_density(
    density_df,
    layer_name,
    figsize=(5, 3.5),
    color="steelblue",
):
    """Plot within-module graph density for one layer."""
    plot_df = density_df.sort_values(
        "within_density",
        ascending=False,
    ).copy()
    fig, ax = plt.subplots(figsize=figsize)
    sns.barplot(
        data=plot_df,
        x="cluster",
        y="within_density",
        order=plot_df["cluster"],
        color=color,
        ax=ax,
    )
    ax.set_xlabel(f"{layer_name} module")
    ax.set_ylabel("Within-module density")
    sns.despine(ax=ax)
    fig.tight_layout()
    return fig, ax


def plot_embedding_2d(
    coordinates,
    labels,
    layer_name,
    representation,
    point_size=14,
    figsize=(6, 4),
):
    """Plot a two-dimensional feature embedding colored by module label."""
    coordinates = np.asarray(coordinates)
    labels = np.asarray(labels)
    modules = np.unique(labels)
    colors = plt.get_cmap("tab20")(
        np.linspace(0, 1, max(1, modules.size))
    )
    color_map = {
        module: colors[index]
        for index, module in enumerate(modules)
    }

    fig, ax = plt.subplots(figsize=figsize)
    for module in modules:
        keep = labels == module
        ax.scatter(
            coordinates[keep, 0],
            coordinates[keep, 1],
            s=point_size,
            color=color_map[module],
            linewidths=0,
            alpha=0.8,
            label=f"module {module}",
        )
    ax.set_xlabel("UMAP1")
    ax.set_ylabel("UMAP2")
    ax.set_title(f"{layer_name}: {representation}")
    ax.legend(
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        frameon=False,
        fontsize=8,
    )
    sns.despine(ax=ax)
    fig.tight_layout()
    return fig, ax


def _symmetrize(adj):
    """Make adjacency symmetric (safe if already symmetric)."""
    try:
        import scipy.sparse as sp
        if sp.issparse(adj):
            return (adj + adj.T) * 0.5
    except Exception:
        pass
    return (adj + adj.T) * 0.5


def _l2_normalize_rows(X, eps=1e-12):
    """L2-normalize rows (works for dense)."""
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return X / (norms + eps)


def embed_graph(
    adj,
    method="spectral",      # "spectral" or "svd"
    n_components=16,
    random_state=0,
    
):
    """
    Build a node embedding from adjacency matrix.

    Parameters
    ----------
    adj : (n,n) array-like or scipy sparse matrix
    method : str
        "spectral": normalized Laplacian eigenvectors
        "svd": TruncatedSVD on adjacency
    n_components : int
        embedding dimension
    """
    adj = _symmetrize(adj)

    # Keep sparse if big; but spectral will densify some ops if you do it naïvely.
    # We'll rely on sklearn which can handle sparse well for both paths.
    if method == "spectral":
        from sklearn.manifold import SpectralEmbedding
        # SpectralEmbedding expects an affinity matrix (adjacency/similarity)
        emb = SpectralEmbedding(
            n_components=n_components,
            affinity="precomputed",
            random_state=random_state
        ).fit_transform(adj)
        return emb

    if method == "svd":
        from sklearn.decomposition import TruncatedSVD
        # TruncatedSVD works with sparse directly
        svd = TruncatedSVD(n_components=n_components, random_state=random_state)
        emb = svd.fit_transform(adj)
        return emb

    raise ValueError("method must be 'spectral' or 'svd'.")


def reduce_to_2d(
    X,
    reducer="umap",         # "umap", "tsne", or "pca"
    random_state=0,
    n_neighbors=10
):
    """
    Reduce embedding X to 2D for visualization.
    """
    if reducer == "pca":
        from sklearn.decomposition import PCA
        return PCA(n_components=2, random_state=random_state).fit_transform(X)

    if reducer == "tsne":
        from sklearn.manifold import TSNE
        # t-SNE is sensitive; normalize rows often helps
        Xn = _l2_normalize_rows(np.asarray(X))
        return TSNE(
            n_components=2,
            init="pca",
            learning_rate="auto",
            perplexity=min(30, max(5, (Xn.shape[0] - 1) // 10)),
            random_state=random_state
        ).fit_transform(Xn)

    if reducer == "umap":
        # optional dependency
        try:
            import umap
        except ImportError as e:
            raise ImportError(
                "UMAP not installed. Run: pip install umap-learn"
            ) from e
        Xn = _l2_normalize_rows(np.asarray(X))
        return umap.UMAP(
            n_components=2,
            n_neighbors=n_neighbors,
            min_dist=0.1,
            random_state=random_state
        ).fit_transform(Xn)

    raise ValueError("reducer must be 'umap', 'tsne', or 'pca'.")


def plot_embedding_2d_highlight(
    U,
    labels,
    target_labels=None,
    layer_name="",
    cmap="tab20",
    gray_color="lightgray",
    s_bg=12,
    s_fg=20,
    alpha_bg=0.25,
    alpha_fg=0.95,
    wid=6,
    ht=4
):
    """
    Plot 2D embedding, highlighting multiple labels and showing all others in gray.

    Parameters
    ----------
    U : array-like, shape (n_samples, 2)
        2D embedding coordinates.
    labels : array-like, shape (n_samples,)
        Cluster labels.
    target_labels : list-like or None
        Labels to highlight. If None, plot all labels normally.
    layer_name : str
        Title suffix.
    cmap : str
        Matplotlib colormap name.
    """
    U = np.asarray(U)
    labels = np.asarray(labels)

    plt.figure(figsize=(wid,ht))

    if target_labels is None:
        uniq = np.unique(labels)
        colors = plt.get_cmap(cmap)(np.linspace(0, 1, len(uniq)))
        for c, lab in zip(colors, uniq):
            m = labels == lab
            plt.scatter(
                U[m, 0], U[m, 1],
                s=s_fg, alpha=alpha_fg, color=c, linewidths=0, label=str(lab)
            )
    else:
        target_labels = list(target_labels)
        mask_target = np.isin(labels, target_labels)

        # background
        plt.scatter(
            U[~mask_target, 0],
            U[~mask_target, 1],
            c=gray_color,
            s=s_bg,
            alpha=alpha_bg,
            linewidths=0,
            label="Other"
        )

        # highlighted labels
        colors = plt.get_cmap(cmap)(np.linspace(0, 1, len(target_labels)))


        for c, lab in zip(colors, target_labels):
            lab_str = str(lab)
            if "module" in lab_str:
                label = lab_str
            else:
                label = f"{layer_name} module {lab_str}"
            m = labels == lab
            if np.sum(m) == 0:
                continue
            plt.scatter(
                U[m, 0],
                U[m, 1],
                color=c,
                s=s_fg,
                alpha=alpha_fg,
                linewidths=0,
                label=label
            )


    plt.title(layer_name)
    plt.xticks([])
    plt.yticks([])
    plt.legend(frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.show()


def _resolve_limit(value, score):
    if value is None:
        return None
    if isinstance(value, str) and value.startswith("p"):
        return np.percentile(score, float(value[1:]))
    return value  


def plot_embedding_2d_q_label(
    U,
    q,
    target_label,
    layer_name="",
    cmap="Reds",
    gray_color="lightgray",
    s_bg=12,
    s_fg=22,
    alpha_bg=0.25,
    alpha_fg=0.95,
    wid=6,
    ht=4,
    vmin=None,
    vmax=None,
    show_argmax=True,
):
    """
    Plot one module/label from a soft assignment matrix q on a 2D embedding.

    Parameters
    ----------
    U : array-like, shape (n_samples, 2)
        2D embedding coordinates.
    q : array-like or torch.Tensor, shape (n_samples, n_labels)
        Soft assignment matrix, e.g. qs[i].cpu().detach().numpy() or qs[i].
    target_label : int
        Column index in q to visualize.
    layer_name : str
        Title prefix.
    show_argmax : bool
        If True, gray points whose argmax label is not target_label and color
        only points assigned to target_label by argmax. If False, color all
        points by q[:, target_label].
    """
    U = np.asarray(U)
    if hasattr(q, "detach"):
        q = q.detach().cpu().numpy()
    q = np.asarray(q)

    if q.ndim != 2:
        raise ValueError(f"q must be 2D, got shape {q.shape}")
    if target_label < 0 or target_label >= q.shape[1]:
        raise ValueError(f"target_label={target_label} is out of range for q with {q.shape[1]} labels")
    if U.shape[0] != q.shape[0]:
        raise ValueError(f"U and q must have the same number of rows: {U.shape[0]} vs {q.shape[0]}")

    score = q[:, target_label]

    vmin = _resolve_limit(vmin, score)
    vmax = _resolve_limit(vmax, score)
    title = f"{layer_name} module {target_label}" if layer_name else f"module {target_label}"

    plt.figure(figsize=(wid, ht))

    if show_argmax:
        hard_labels = q.argmax(axis=1)
        mask_target = hard_labels == target_label

        plt.scatter(
            U[~mask_target, 0],
            U[~mask_target, 1],
            c=gray_color,
            s=s_bg,
            alpha=alpha_bg,
            linewidths=0,
            label="Others",
        )
        sc = plt.scatter(
            U[mask_target, 0],
            U[mask_target, 1],
            c=score[mask_target],
            cmap=cmap,
            s=s_fg,
            alpha=alpha_fg,
            linewidths=0,
            vmin=vmin,
            vmax=vmax,
            label=title,
        )
    else:
        sc = plt.scatter(
            U[:, 0],
            U[:, 1],
            c=score,
            cmap=cmap,
            s=s_fg,
            alpha=alpha_fg,
            linewidths=0,
            vmin=vmin,
            vmax=vmax,
        )

    plt.title(title)
    plt.xticks([])
    plt.yticks([])
    plt.colorbar(sc, label=f"q[:, {target_label}]")
    if show_argmax:
        plt.legend(frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.show()


__all__ = [
    "embed_graph",
    "plot_embedding_2d",
    "plot_embedding_2d_highlight",
    "plot_embedding_2d_q_label",
    "plot_module_density",
    "reduce_to_2d",
]

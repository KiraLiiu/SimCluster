# src/clustering/edpc/util.py
from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable, Tuple, Dict, Optional, Sequence

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.neighbors import KernelDensity

log = logging.getLogger(__name__)

__all__ = [
    "load_table",
    "choose_kde_bandwidth",
    "kmeans_silhouette_grid",
    "plot_clusters_with_ellipses",
]

# -----------------------------
# IO helpers
# -----------------------------
def load_table(path: str | Path) -> pd.DataFrame:
    """
    Load a table by extension.

    Supports: .csv, .tsv, .parquet, .feather (.ft).
    Gzip compression is auto-detected for CSV/TSV via pandas.

    Raises
    ------
    FileNotFoundError
    ValueError: if unsupported suffix
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)

    suf = p.suffix.lower()
    if suf == ".csv":
        return pd.read_csv(p)
    if suf in (".tsv", ".txt"):
        return pd.read_csv(p, sep="\t")
    if suf == ".parquet":
        # Let pandas pick an engine (pyarrow preferred)
        return pd.read_parquet(p)
    if suf in (".feather", ".ft"):
        return pd.read_feather(p)

    raise ValueError(
        f"Unsupported file type: {p.suffix} (use .csv/.tsv/.parquet/.feather)"
    )


# -----------------------------
# Model selection utilities
# -----------------------------
def choose_kde_bandwidth(
    X: pd.DataFrame,
    bandwidths: Iterable[float],
    seed: int,
) -> float:
    """
    Cross-validated bandwidth selection for Gaussian KDE.

    Notes
    -----
    - Shuffles folds for reproducibility.
    - Logs the chosen bandwidth.
    """
    Xv = X.values
    if Xv.ndim != 2 or len(Xv) < 5:
        log.warning("Very few samples (%d) for KDE bandwidth CV.", len(Xv))

    grid = GridSearchCV(
        KernelDensity(kernel="gaussian"),
        {"bandwidth": list(bandwidths)},
        cv=KFold(5, shuffle=True, random_state=seed),
        n_jobs=-1,
        verbose=0,
    )
    grid.fit(Xv)
    bw = float(grid.best_params_["bandwidth"])
    log.info("Best bandwidth: %.3f", bw)
    return bw


def kmeans_silhouette_grid(
    points: pd.DataFrame,
    k_min: int = 2,
    k_max: int = 15,
    seed: int = 0,
    metric: str = "euclidean",
    n_init: int = 10,
) -> Tuple[int, Dict[int, float]]:
    """
    Fit KMeans for k in [k_min, k_max] and choose k with max silhouette.

    Returns
    -------
    best_k : int
    scores : dict[int, float]  # {k: silhouette}

    Raises
    ------
    ValueError if not enough points for silhouette selection.
    """
    Xp = points.values
    n = len(points)
    if n < 3:
        raise ValueError("Need at least 3 points for silhouette scoring.")

    upper = max(k_min, min(k_max, n - 1))
    if upper < k_min:
        raise ValueError(
            f"Not enough points ({n}) for silhouette selection with k_min={k_min}."
        )

    ks: list[int] = []
    scores: list[float] = []
    for k in range(k_min, upper + 1):
        # Silhouette requires 2 <= k < n_samples
        if k < 2 or k >= n:
            continue
        km = KMeans(n_clusters=k, n_init=n_init, random_state=seed)
        labels = km.fit_predict(Xp)
        # Guard against degenerate solutions (all points in one cluster)
        if len(np.unique(labels)) < 2:
            s = np.nan
        else:
            s = silhouette_score(Xp, labels, metric=metric)
        ks.append(k)
        scores.append(float(s) if np.isfinite(s) else -np.inf)

    if not ks:
        raise ValueError("Failed to compute any silhouette scores.")

    best_k = int(ks[int(np.argmax(scores))])
    return best_k, dict(zip(ks, scores))


# -----------------------------
# Plotting
# -----------------------------
def plot_clusters_with_ellipses(
    df: pd.DataFrame,
    centers: np.ndarray,
    scaler,
    cluster_std: float,
    dims: Sequence[int] = (2, 3),
    palette: Optional[Sequence[str]] = None,
    figsize: Tuple[float, float] = (7, 6),
    ax: Optional[plt.Axes] = None,
    ellipse_scale: float = 2.0,
    label_col_candidates: Sequence[str] = ("label", "y_true", "y"),
):
    """
    Scatterplot of data with ellipses over (transformed) true centers.

    Parameters
    ----------
    df : DataFrame
        Must contain feature columns named like 'x0'...'xN' and a label column
        (one of `label_col_candidates`).
    centers : ndarray (n_clusters, n_features)
        Cluster centers in the *original* (pre-scaler) feature space.
    scaler : fitted transformer (e.g., MinMaxScaler)
        Used to transform centers into the same space as df features.
        Must expose `.transform()` and `.data_range_` (for MinMax scaling).
    cluster_std : float
        Per-feature standard deviation (assumed isotropic) in original space.
    dims : tuple[int, int]
        Which two feature dimensions to display (zero-indexed).
    palette : list[str]
        Colors for clusters; first color may be used for background dots.
    figsize : (w, h)
        Figure size if `ax` is None.
    ax : matplotlib Axes, optional
        Plot onto an existing axes.
    ellipse_scale : float
        Multiplier for std along each axis (2.0 ~ “2σ” radius).
    label_col_candidates : list[str]
        Column names to try for labels.

    Returns
    -------
    (fig, ax)
    """
    if palette is None:
        # first color is light gray for background; then cluster colors
        palette = ["0.8", "#66c2a5", "#fc8d62", "#8da0cb", "#e78ac3"]

    # Find label column
    label_col = next((c for c in label_col_candidates if c in df.columns), None)
    if label_col is None:
        raise KeyError(
            f"No label column found. Tried: {', '.join(label_col_candidates)}"
        )

    xcol, ycol = f"x{dims[0]}", f"x{dims[1]}"
    if xcol not in df.columns or ycol not in df.columns:
        raise KeyError(f"Missing feature columns '{xcol}' and/or '{ycol}' in df.")

    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=figsize)
    else:
        fig = ax.figure

    sns.scatterplot(
        data=df,
        x=xcol,
        y=ycol,
        hue=df[label_col],
        palette=palette,
        legend=False,
        alpha=0.85,
        s=20,
        ax=ax,
    )

    # Transform centers and stds to scaled space
    centers = np.asarray(centers)
    if centers.ndim != 2:
        raise ValueError("centers must be 2D array of shape (k, n_features)")
    center_trans = scaler.transform(centers)
    std_trans = np.full_like(centers, cluster_std) / getattr(
        scaler, "data_range_", 1.0
    )

    for idx in range(centers.shape[0]):
        cx, cy = center_trans[idx, dims[0]], center_trans[idx, dims[1]]
        wx = std_trans[idx, dims[0]] * ellipse_scale
        hy = std_trans[idx, dims[1]] * ellipse_scale

        face = palette[1 + (idx % (len(palette) - 1))] if len(palette) > 1 else "0.7"
        ell = mpl.patches.Ellipse(
            (cx, cy), width=wx, height=hy, edgecolor="black", facecolor=face, alpha=0.30
        )
        ax.add_artist(ell)

    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("Dimension 1", fontsize=20)
    ax.set_ylabel("Dimension 2", fontsize=20)

    return fig, ax

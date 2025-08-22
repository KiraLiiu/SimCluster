# SPDX-License-Identifier: MIT
# Simple synthetic datasets for clustering demos.

from __future__ import annotations
import argparse
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable, List, Tuple, Optional, Dict, Any
import numpy as np
import pandas as pd
from sklearn.datasets import make_blobs, make_moons, make_circles
from sklearn.preprocessing import MinMaxScaler
import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns


@dataclass
class SynthSpec:
    kind: str = "blobs"                 # blobs | moons | circles
    n_features: int = 4                 # used for blobs only
    n_clusters: int = 4                 # used for blobs only
    cluster_std: float = 1.5            # used for blobs only
    n_samples: int = 1000               # total samples
    noise_ratio: float = 0.10           # inject feature noise (0..1)
    label_flip: float = 0.0             # fraction of labels to flip (0..0.5)
    extra_noise_frac: float = 0.0       # fraction of extra uniform noise points (label = -1)
    random_state: Optional[int] = 9     # RNG seed for reproducibility

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _inject_feature_noise(X: np.ndarray, noise_ratio: float, rng: np.random.RandomState) -> np.ndarray:
    """
    Mix uniform noise into features: X <- (1 - r) * X + r * U, where U ~ U(0, 1).
    Assumes X has been MinMax-scaled to [0, 1].
    """
    if noise_ratio <= 0:
        return X
    U = rng.uniform(low=0.0, high=1.0, size=X.shape)
    return (1.0 - noise_ratio) * X + noise_ratio * U


def _maybe_flip_labels(y: np.ndarray, frac: float, n_classes: int, rng: np.random.RandomState) -> np.ndarray:
    if frac <= 0:
        return y
    y = y.copy()
    n_flip = int(frac * y.size)
    if n_flip == 0:
        return y
    idx = rng.choice(y.size, size=n_flip, replace=False)
    for i in idx:
        choices = [c for c in range(n_classes) if c != int(y[i])]
        y[i] = rng.choice(choices)
    return y


def make_synth(spec: SynthSpec) -> Tuple[pd.DataFrame, np.ndarray]:
    """
    Generate a single synthetic dataset and return (X_df, centers).
    For non-blobs datasets, centers will be an empty array.
    """
    rng = np.random.RandomState(spec.random_state)

    if spec.kind == "blobs":
        # Optionally vary cluster sizes while preserving total ~ n_samples
        base = max(30, spec.n_samples // spec.n_clusters // 2)
        sizes = rng.choice(range(base, base * 3), size=spec.n_clusters, replace=True)
        n_total = int(sizes.sum())
        X, y, centers = make_blobs(
            n_samples=n_total,
            n_features=spec.n_features,
            centers=spec.n_clusters,
            cluster_std=spec.cluster_std,
            return_centers=True,
            random_state=spec.random_state,
        )
    elif spec.kind == "moons":
        X, y = make_moons(n_samples=spec.n_samples, noise=0.08, random_state=spec.random_state)
        centers = np.empty((0, X.shape[1]))
    elif spec.kind == "circles":
        X, y = make_circles(n_samples=spec.n_samples, noise=0.06, factor=0.5, random_state=spec.random_state)
        centers = np.empty((0, X.shape[1]))
    else:
        raise ValueError(f"Unknown kind: {spec.kind}")

    # Scale to [0, 1] so noise mixing behaves consistently across settings
    scaler = MinMaxScaler()
    X = scaler.fit_transform(X)

    # Inject feature noise and optional label noise
    X = _inject_feature_noise(X, spec.noise_ratio, rng)
    y = _maybe_flip_labels(y, spec.label_flip, int(np.unique(y).size), rng)

    # Optional: append uniform noise AFTER scaling, labeled -1
    m_noise = int(spec.extra_noise_frac * spec.n_samples)
    if m_noise > 0:
        U = rng.uniform(low=0.0, high=1.0, size=(m_noise, X.shape[1]))
        y = np.concatenate([y, -np.ones(m_noise, dtype=int)], axis=0)
        X = np.vstack([X, U])

    cols = [f"x{i}" for i in range(X.shape[1])]
    df = pd.DataFrame(X, columns=cols)
    df["y_true"] = y.astype(int)

    # Attach metadata as attrs for downstream inspection
    df.attrs["synth_spec"] = spec.to_dict()
    df.attrs["centers"] = centers
    # store the scaler data_range_ so we can transform std properly later
    df.attrs["data_range_"] = getattr(scaler, "data_range_", None)
    
    return df, centers

def _plot(df, centers, cluster_std, dims=(2, 3), out_path=None):
    xcol, ycol = f"x{dims[0]}", f"x{dims[1]}"
    fig, ax = plt.subplots(1, 1, figsize=(7, 6))

    # Split noise vs clusters
    has_noise = ("y_true" in df.columns) and (df["y_true"] == -1).any()
    noise_mask = (df["y_true"] == -1) if has_noise else pd.Series(False, index=df.index)
    clust_mask = ~noise_mask

    # Plot noise first (gray)
    if has_noise:
        sns.scatterplot(
            data=df.loc[noise_mask], x=xcol, y=ycol,
            color="0.7", edgecolor=None, alpha=0.6, s=12, legend=False, ax=ax
        )

    # Plot cluster points with a palette matching number of clusters
    labels = df.loc[clust_mask, "y_true"]
    uniq = np.sort(labels.unique())
    palette = ["#66c2a5", "#fc8d62", "#8da0cb", "#e78ac3", "#a6d854", "#ffd92f"][: len(uniq)]
    sns.scatterplot(
        data=df.loc[clust_mask],
        x=xcol, y=ycol, hue=labels.map({u: i for i, u in enumerate(uniq)}),
        palette=palette, legend=False, alpha=0.9, s=20, ax=ax
    )

    # Transform centers using a scaler fit on cluster points only (re-fit quickly)
    feats = df.loc[clust_mask, [c for c in df.columns if c.startswith("x")]].to_numpy()
    scaler = MinMaxScaler().fit(feats)
    centers_t = scaler.transform(np.asarray(centers))
    std_t = (np.full(centers.shape[1], cluster_std) / scaler.data_range_)

    # Ellipses at generating centers
    for idx in range(centers_t.shape[0]):
        cx, cy = centers_t[idx, dims[0]], centers_t[idx, dims[1]]
        wx, hy = std_t[dims[0]] * 2.0, std_t[dims[1]] * 2.0
        face = palette[idx % len(palette)] if len(palette) else "0.8"
        ell = mpl.patches.Ellipse((cx, cy), width=wx, height=hy,
                                  edgecolor="black", facecolor=face, alpha=0.30)
        ax.add_artist(ell)

    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel("Dimension 1", fontsize=20)
    ax.set_ylabel("Dimension 2", fontsize=20)
    fig.tight_layout()

    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=200)
        plt.close(fig)
    else:
        return fig, ax
    
def generate_grid(
    n_feats: Iterable[int] = (4, 10),
    n_clusters: Iterable[int] = (2, 4, 8),
    noise_ratios: Iterable[float] = (0.10, 0.50),
    seeds: Iterable[int] = (0, 1, 2, 3, 4),
    n_samples: int = 1000,
    cluster_std: float = 1.5,
    kind: str = "blobs",
) -> List[pd.DataFrame]:
    """
    Generate a list of DataFrames across a parameter grid. Each DataFrame
    contains an attached 'synth_spec' in df.attrs for traceability.
    """
    dfs: List[pd.DataFrame] = []
    for rs in seeds:
        if kind != "blobs":
            # For moons/circles, we ignore n_feats/n_clusters and iterate noise only.
            for r in noise_ratios:
                spec = SynthSpec(kind=kind, n_samples=n_samples, noise_ratio=r,
                                 random_state=rs)
                df, _ = make_synth(spec)
                df.attrs["synth_spec"]["seed"] = rs
                dfs.append(df)
            continue

        for nf in n_feats:
            for kc in n_clusters:
                for r in noise_ratios:
                    spec = SynthSpec(
                        kind="blobs",
                        n_features=nf,
                        n_clusters=kc,
                        cluster_std=cluster_std,
                        n_samples=n_samples,
                        noise_ratio=r,
                        random_state=rs,
                    )
                    df, _ = make_synth(spec)
                    df.attrs["synth_spec"]["seed"] = rs
                    dfs.append(df)
    return dfs


def _save(df: pd.DataFrame, out: str):
    if out.lower().endswith(".parquet"):
        df.to_parquet(out, index=False)
    elif out.lower().endswith(".csv"):
        df.to_csv(out, index=False)
    else:
        raise ValueError("Output must end with .csv or .parquet")


def cli():
    p = argparse.ArgumentParser(description="Generate synthetic datasets for clustering demos.")
    p.add_argument("--kind", choices=["blobs", "moons", "circles"], default="blobs")
    p.add_argument("--n-features", type=int, default=4)
    p.add_argument("--n-clusters", type=int, default=4)
    p.add_argument("--cluster-std", type=float, default=1.5)
    p.add_argument("--n-samples", type=int, default=1000)
    p.add_argument("--noise-ratio", type=float, default=0.10)
    p.add_argument("--label-flip", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=str, default="", help="CSV/Parquet path for the dataset")
    p.add_argument("--noise-frac", type=float, default=0.0,
                   help="Fraction of extra uniform noise points (label=-1) to append after scaling.")
    p.add_argument("--plot", type=str, default="", help="PNG path to save a 2D plot")
    p.add_argument("--dims", type=int, nargs=2, default=(2, 3), help="two dims to plot (0-indexed)")
    p.add_argument("--grid", action="store_true", help="Run a small parameter grid and save multiple files.")
    p.add_argument("--out-dir", type=str, default=".", help="Directory to write grid outputs (for --grid).")
    args = p.parse_args()

    if not args.grid:
        spec = SynthSpec(
            kind=args.kind,
            n_features=args.n_features,
            n_clusters=args.n_clusters,
            cluster_std=args.cluster_std,
            n_samples=args.n_samples,
            noise_ratio=args.noise_ratio,
            label_flip=args.label_flip,
            random_state=args.seed,
            extra_noise_frac=args.noise_frac,
        )
        df, centers = make_synth(spec)

        # Save table if requested
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            if args.out.lower().endswith(".parquet"):
                df.to_parquet(args.out, index=False)
            else:
                df.to_csv(args.out, index=False)

        # Plot if requested (only meaningful for >= 2D)
        if args.plot and df.shape[1] >= max(args.dims) + 1:
            _plot(
                df,
                centers,
                args.cluster_std,
                dims=tuple(args.dims),
                out_path=args.plot,
            )

        if not (args.out or args.plot):
            # If nothing saved, just preview
            print(df.head().to_string(index=False))
            print("\nSpec:", spec.to_dict())
    else:
        # (unchanged) grid path...
        seeds = [args.seed + i for i in range(5)]
        dfs = generate_grid(
            n_feats=(args.n_features, max(2, args.n_features * 2)),
            n_clusters=(max(2, args.n_clusters // 2), args.n_clusters, args.n_clusters * 2),
            noise_ratios=(max(0.0, args.noise_ratio), min(0.9, args.noise_ratio * 5)),
            seeds=seeds,
            n_samples=args.n_samples,
            cluster_std=args.cluster_std,
            kind=args.kind,
        )
        for i, df in enumerate(dfs):
            spec = df.attrs.get("synth_spec", {})
            tag = f"{spec.get('kind')}_nf{spec.get('n_features', df.shape[1]-1)}_kc{spec.get('n_clusters', len(np.unique(df['label'])))}_r{spec.get('noise_ratio')}_s{spec.get('random_state')}"
            out = f"{args.out_dir}/synth_{tag}_{i:03d}.parquet"
            Path(out).parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(out, index=False)
        print(f"Wrote {len(dfs)} files to {args.out_dir}")


if __name__ == "__main__":
    cli()

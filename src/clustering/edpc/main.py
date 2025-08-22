

import argparse
import json
import logging
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.neighbors import KernelDensity
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture

# ---- import your package primitives ----
from clustering.edpc.dp import dp
from clustering.edpc.util import load_table, choose_kde_bandwidth, kmeans_silhouette_grid

def run_pipeline(
    data: pd.DataFrame,
    *,
    features: Optional[Sequence[str]],
    n_boot: int,
    dp_mode: str,
    eff: bool,
    seed: int,
    max_k: int = 15,
    bandwidths: Iterable[float] = np.arange(0.1, 2.0, 0.1),
):
    """Full eDPC pipeline returning (labels, centers, meta)."""

    rng = np.random.RandomState(seed)

    # 1) choose bandwidth
    bw = choose_kde_bandwidth(data, bandwidths, seed)

    # 2) run DP once on ALL
    d_all = dp(data, bw, mode=dp_mode, eff=eff)
    d_all = d_all.copy()
    d_all["boot"] = "all"

    # 3) bootstrap + DP
    boots = []
    for _ in range(n_boot):
        Xb = data.sample(frac=1, replace=True, random_state=rng)
        boots.append(Xb)
        
    dfs = [d_all]
    for j, Xb in enumerate(boots):
        d_j = dp(Xb, bw, mode=dp_mode, eff=eff)
        d_j = d_j.copy()
        d_j["boot"] = int(j)
        dfs.append(d_j)

    # 4) stack
    dps = pd.concat(dfs, ignore_index=True)

    # 5) model selection via silhouettes on top-ranked points
    rank_col = "rd"
    feature_cols = list(data.columns)

    # take top (n_boot + 1) * k rows for each candidate k, drop duplicates
    per_k_count = n_boot + 1  # per candidate center, one per boot + 'all'
    sl_curve = {}
    for k in range(2, max_k + 1):
        take_n = k * per_k_count
        cc = (
            dps.sort_values(rank_col, ascending=False)
            .loc[:, feature_cols]
            .drop_duplicates()
            .head(take_n)
        )
        if len(cc) <= k:
            break
        _, curve = kmeans_silhouette_grid(cc, k_min=2, k_max=min(15, len(cc) - 1), seed=seed)
        # use the score at this specific k if computed, otherwise best over curve
        sl_curve[k] = curve.get(k, max(curve.values()) if curve else -1.0)

    if not sl_curve:
        raise RuntimeError("Failed to compute silhouette model selection.")

    # final number of clusters = argmax over the per-k silhouette we tracked
    n_clusters = int(max(sl_curve, key=lambda k: sl_curve[k]))

    # 6) centers from bootstrap-only top points
    top_boot = (
        dps[dps["boot"] != "all"]
        .sort_values(rank_col, ascending=False)
        .loc[:, feature_cols]
        .drop_duplicates()
        .head(n_clusters * per_k_count)
    )
    km = KMeans(n_clusters=n_clusters, n_init=10, random_state=seed).fit(top_boot.values)
    centers_init = km.cluster_centers_

    # 7) fit GMM on ALL-data features using KMeans means as init
    gm = GaussianMixture(
        n_components=n_clusters,
        means_init=centers_init,
        covariance_type="full",
        random_state=seed,
        max_iter=500,
        init_params="kmeans",  # still honors means_init
    ).fit(data.values)
    labels = gm.predict(data.values)
    logprob = gm.score_samples(data.values)

    centers_df = pd.DataFrame(centers_init, columns=feature_cols)

    meta = {
        "bandwidth": bw,
        "n_boot": n_boot,
        "dp_mode": dp_mode,
        "eff": bool(eff),
        "seed": seed,
        "selected_k": n_clusters,
        "silhouette_curve": sl_curve,
        "feature_columns": feature_cols,
    }
    return labels, centers_df, meta, dps


# --------------------------------- CLI --------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="eDPC (Ensemble Density Peak Clustering) runner")
    p.add_argument("--input", required=True, help="Path to CSV/Parquet/Feather")
    p.add_argument("--output", default="edpc_labels.csv", help="Where to write labels CSV")
    p.add_argument("--centers", default=None, help="Optional path to save centers CSV")
    p.add_argument("--meta", default=None, help="Optional path to save meta JSON")
    p.add_argument("--features", nargs="*", help="Optional list of feature columns to use")

    p.add_argument("--dp_mode", choices=["pdist", "nn"], default="pdist", help="DPC mode")
    p.add_argument("--eff", action="store_true", help="Efficient mode for DPC")
    p.add_argument("--seed", type=int, default=9, help="Random seed")
    p.add_argument("--n_boot", type=int, default=100, help="Number of bootstrap samples")
    p.add_argument("--max_k", type=int, default=15, help="Maximum clusters for model selection")
    return p


def main(argv: Optional[Iterable[str]] = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
    args = build_parser().parse_args(argv)

    X = load_table(args.input)
    labels, centers_df, meta, _dps = run_pipeline(
        X_full=X,
        features=args.features,
        n_boot=args.n_boot,
        dp_mode=args.dp_mode,
        eff=bool(args.eff),
        seed=args.seed,
        max_k=args.max_k,
    )

    # Save outputs
    out_df = X.copy()
    out_df["cluster"] = labels.astype(int)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.output, index=False)

    centers_path = args.centers or Path(args.output).with_suffix("").as_posix() + "_centers.csv"
    centers_df.to_csv(centers_path, index=False)

    meta_path = args.meta or Path(args.output).with_suffix("").as_posix() + "_meta.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)


if __name__ == "__main__":
    main()

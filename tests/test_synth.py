import pandas as pd
import numpy as np

from clustering.examples.data import SynthSpec, make_synth


def test_make_synth_basic_shapes():
    spec = SynthSpec(
        kind="blobs",
        n_features=4,
        n_clusters=4,
        cluster_std=0.5,
        n_samples=500,
        random_state=123,
    )
    df, centers = make_synth(spec)

    # Basic DataFrame structure
    assert isinstance(df, pd.DataFrame)
    assert "y_true" in df.columns
    # Should have 4 feature columns (x0..x3)
    feat_cols = [c for c in df.columns if c.startswith("x")]
    assert len(feat_cols) == spec.n_features

    # Centers shape
    assert centers.shape == (spec.n_clusters, spec.n_features)

    # Labels cover exactly k clusters
    uniq = np.unique(df["y_true"])
    assert len(uniq) == spec.n_clusters
    assert all(isinstance(u, (np.integer, int)) for u in uniq)


def test_make_synth_with_noise():
    spec = SynthSpec(
        kind="blobs",
        n_features=3,
        n_clusters=3,
        cluster_std=1.0,
        n_samples=200,
        random_state=42,
        extra_noise_frac=0.2,  # add ~40 noise points
    )
    df, centers = make_synth(spec)

    # Expect some noise points with label -1
    n_noise = (df["y_true"] == -1).sum()
    assert n_noise > 0
    assert df["y_true"].nunique() == spec.n_clusters + 1  # clusters + noise label

    # Still correct number of feature columns
    feat_cols = [c for c in df.columns if c.startswith("x")]
    assert len(feat_cols) == spec.n_features

    # Centers shape still matches n_clusters x n_features
    assert centers.shape == (spec.n_clusters, spec.n_features)

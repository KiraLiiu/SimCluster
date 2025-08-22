# Quick demo: generate one dataset and print a preview.
from .data import SynthSpec, make_synth

def main():
    spec = SynthSpec(kind="blobs", n_features=4, n_clusters=4, n_samples=1200,
                     cluster_std=1.8, noise_ratio=0.2, random_state=9)
    df, centers = make_synth(spec)
    print(df.head().to_string(index=False))
    print("n =", len(df), "d =", df.shape[1]-1, "k =", df["label"].nunique())
    print("centers shape:", centers.shape)

if __name__ == "__main__":
    main()

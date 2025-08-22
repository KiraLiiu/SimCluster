# main.py
"""
Main entry point for the clustering package.

Provides a command-line interface (CLI) to run different clustering algorithms
(e.g., edpc, kmeans, gmm, agglomerative).
"""

import argparse
import sys

# Import submodules
from clustering.edpc.main import main as edpc_main
# from clustering.agglom.main import main as agglom_main   # (future expansion)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Amaral Lab clustering package CLI"
    )

    subparsers = parser.add_subparsers(dest="algorithm", required=True)

    # ---- eDPC ----
    edpc_parser = subparsers.add_parser(
        "edpc", help="Run Ensemble Density Peak Clustering"
    )
    edpc_parser.add_argument(
        "--input", type=str, required=True,
        help="Path to input dataset (CSV)."
    )
    edpc_parser.add_argument(
        "--nboot", type=int, default=100,
        help="Number of bootstrap iterations (default: 100)."
    )
    edpc_parser.add_argument(
        "--output", type=str, default="clusters.csv",
        help="Path to save cluster assignments."
    )

    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    if args.algorithm == "edpc":
        # delegate to edpc.dp.main, passing args
        edpc_main(
            input_path=args.input,
            n_boot=args.nboot,
            output_path=args.output,
        )
    # elif args.algorithm == "agglomerative":
    #     agglom_main(input_path=args.input, n_clusters=args.n_clusters)
    else:
        raise ValueError(f"Unknown algorithm: {args.algorithm}")


if __name__ == "__main__":
    main()

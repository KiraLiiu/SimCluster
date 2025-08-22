# Clustering

Amaral Lab clustering algorithms, including **EDPC** (Enhanced Density Peak Clustering) and supporting utilities.  
The package also provides synthetic data generation and plotting utilities for benchmarking clustering methods.

---

## Installation

Clone the repository and install into a virtual environment:

```bash
git clone https://github.com/amarallab/clustering.git
cd clustering
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

This installs the core package along with the command-line scripts:

- `edpc` — entry point for EDPC clustering  
- `make-synth` — generate synthetic datasets for clustering demos

For development and testing:

```bash
pip install -e .[dev]
```

---

## Quick start

### Generate synthetic data

The `make-synth` CLI creates toy datasets with configurable numbers of features, clusters, and noise.  
It can save both the data table and a 2D plot with ellipses around the generating centers.

**Example:**
```bash
make-synth   --kind blobs   --n-features 4   --n-clusters 4   --cluster-std 0.5   --n-samples 1000   --seed 42   --noise-frac 0.1   --out examples/data.csv   --plot examples/data_plot.png   --dims 2 3
```

This will:

- Save the dataset to `examples/data.csv`
- Save a 2D scatterplot (using feature dimensions 2 and 3) to `examples/data_plot.png`, where:
  - Cluster points are color-coded
  - Noise points (label `-1`) are gray
  - Ellipses mark the true generating cluster centers

### Run EDPC

The `edpc` entry point provides Enhanced Density Peak Clustering.

For help and available options:
```bash
edpc --help
```

---

## Development

Project structure:
```text
src/clustering/
  edpc/        # EDPC algorithm and utilities
  agglom/      # Agglomerative clustering methods
  examples/    # Synthetic data generation and plotting
tests/         # Pytest unit tests
```

### Run tests

```bash
pytest -q
```

The test suite includes unit tests for synthetic data generation and plotting.

---

## Citation

If you use this package in your work, please cite the Amaral Lab.  
(Reference details TBD.)

---

## License

MIT License © 2025 Feihong Xu & Amaral Lab

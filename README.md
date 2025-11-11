
# SimCluster — Simulated Dataset Generator for Benchmarking Clustering Algorithms

SimCluster focuses on high-quality simulated datasets for clustering research and benchmarking, plus an interactive Shiny app for data exploration and generation.

Key goals:
- Provide reproducible, parameterized synthetic datasets covering common clustering challenges.
- Offer an easy-to-use interactive Shiny app for experiment design and quick exports.
- Ship scripts to generate benchmark suites for large-scale evaluation.

## Features

- Advanced synthetic dataset generator with configurable:
	- number of clusters, cluster shapes (spherical/elliptical), dimensionality
	- overlap, noise/background points, class imbalance
	- missing-data mechanisms (MCAR / MAR / MNAR)
- Study generators for benchmarking (dimensionality, overlap, noise, imbalance, shape, missing data)
- Command-line utilities and example scripts to produce reproducible datasets
- Shiny web app for interactive parameter tuning, preview, and export

## Installation

Clone the repository and install into a virtual environment:

```bash
git clone https://github.com/KiraLiiu/clustering.git SimCluster
cd SimCluster
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

For development (tests & dev dependencies):

```bash
pip install -e .[dev]
```

Note: the project is intentionally focused on simulated datasets and the Shiny front-end. Any clustering algorithm code was removed to keep the repository purpose-specific.

## Quick Start

1) Run the Shiny app (interactive):

```bash
cd shiny
./start.sh
```

Open the app in your browser (the script prints the local URL). Use the UI to configure dataset parameters, preview, and export CSVs.

2) Generate datasets from scripts (batch / reproducible runs):

```bash
cd scripts/1_generate_simulated_datasets
python usage_guide.py
```

This script demonstrates how to generate study suites and example datasets. Outputs are placed under `experiments/` by default.

3) Quick programmatic example (use in your Python experiments):

```python
import pandas as pd
from sklearn.metrics import adjusted_rand_score

# Load a generated dataset
df = pd.read_csv('experiments/simulated_data_example/dimensionality/data_d4.csv')
X = df[[c for c in df.columns if c.startswith('x')]]
y_true = df['y_true']

# Use any clustering algorithm (example placeholder)
# y_pred = your_algorithm.fit_predict(X)
# ari_score = adjusted_rand_score(y_true, y_pred)
```

## Project layout

Important folders and files:

- `scripts/1_generate_simulated_datasets/` — example scripts and `usage_guide.py` to generate benchmark suites
- `src/simulated_data/` — core synthetic data generator utilities
- `shiny/` — Shiny application and startup script
	- `shiny/api/` — backend API used by the app
	- `shiny/frontend/` — React front-end for the app (used in paired deployments)
- `experiments/` — (generated) datasets and plots created by the scripts
- `tests/` — unit tests for the simulated-data generator

## Tests

Run the test suite with pytest:

```bash
pytest -q
```

Focus is on fast unit tests for data generator correctness (shapes, sizes, missingness, reproducibility).

## Contributing

If you'd like to contribute:

1. Open an issue describing the feature or dataset study you want to add.
2. Create a feature branch and implement small, tested changes.
3. Add or update tests under `tests/` and ensure `pytest -q` passes.

Please keep changes focused on simulated data generation, study definitions, or the Shiny UI.

## Citation

If you use SimCluster in research, please cite the Amaral Lab. Provide an appropriate citation (TBD) in publications.

## License

MIT License © 2025 Amaral Lab

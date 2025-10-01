# Clustering

Amaral Lab clustering algorithms, including **EDPC** (Enhanced Density Peak Clustering) and comprehensive benchmarking utilities.

## Features

- **EDPC Algorithm**: Enhanced Density Peak Clustering implementation
- **Advanced Synthetic Data Generator**: Comprehensive simulated dataset generation for clustering benchmarks
- **Interactive Web App**: Shiny application for data generation and visualization
- **Benchmark Suite**: 486+ systematically generated datasets for algorithm evaluation
- **Multiple Study Types**: Dimensionality, noise robustness, cluster overlap, imbalance, missing data, and shape studies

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

## Quick Start

### 1. Interactive Web Application

Launch the Shiny app for interactive data generation and visualization:

```bash
cd shiny
./start.sh
```

This starts a web interface where you can:
- Generate synthetic datasets with custom parameters
- Visualize clustering challenges interactively
- Export datasets for algorithm testing

### 2. Comprehensive Benchmark Generation

Generate systematic benchmark datasets:

```bash
cd scripts/1_generate_simulated_datasets
python usage_guide.py
```

This creates:
- **486 benchmark datasets** in `experiments/simulated_data_example/benchmark/`
- **7 study categories**: dimensionality, imbalance, overlap, noise, missing data, shape, quick test
- **Automatic visualizations** in `experiments/simulated_data_example/plots/`

### 3. Basic Synthetic Data

For simple datasets:

```bash
make-synth --kind blobs --n-features 4 --n-clusters 4 --n-samples 1000 --out data.csv --plot data.png
```

### 4. EDPC Clustering

```bash
edpc --help  # See available options
```

---

## Generated Datasets

### Study Types Available

1. **Quick Test**: Single dataset for algorithm testing
2. **Dimensionality Study**: Tests scalability across 2D, 4D, 8D, 16D
3. **Imbalance Study**: Balanced vs. imbalanced cluster sizes
4. **Overlap Study**: Low, medium, high cluster overlap levels
5. **Noise Robustness**: 0%, 10%, 20%, 30% background noise
6. **Missing Data**: MCAR, MAR, MNAR missing mechanisms
7. **Shape Study**: Spherical vs. elliptical clusters

### Usage Example

```python
import pandas as pd
from sklearn.metrics import adjusted_rand_score

# Load any generated dataset
df = pd.read_csv('experiments/simulated_data_example/dimensionality/data_d4.csv')
X = df[[c for c in df.columns if c.startswith('x')]]
y_true = df['y_true']

# Run your clustering algorithm
y_pred = your_algorithm.fit_predict(X)
ari_score = adjusted_rand_score(y_true, y_pred)
```

---

## Project Structure

```text
src/
├── clustering/          # EDPC algorithm and basic utilities
└── simulated_data/      # Enhanced data generation

scripts/
└── 1_generate_simulated_datasets/  # Benchmark generation

shiny/                   # Interactive web application
├── api/                # Backend API
├── frontend/           # React frontend
└── start.sh           # Launch script

experiments/
└── simulated_data_example/  # Generated datasets and plots
```

---

## Development

Run tests:
```bash
pytest -q
```

Generate full documentation:
```bash
cd scripts/1_generate_simulated_datasets
cat quickstart_guide.md
```

---

## Citation

If you use this package in your work, please cite the Amaral Lab.  
(Reference details TBD.)

---

## License

MIT License © 2025 Feihong Xu & Amaral Lab

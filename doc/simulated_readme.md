# Simulated Clustering Data Generator

A comprehensive toolkit for generating **simulated clustering datasets** with fine-grained control over all aspects: dimensionality, cluster properties, overlap, noise, and missing data.

> **Important**: This generates **simulated data** (from known statistical models with specified parameters), not synthetic data (which would mimic real data distributions). We use "simulated" throughout this documentation to emphasize that data comes from explicit probability models with controlled parameters.

---

## 📋 Table of Contents

1. [Installation](#installation)
2. [Quick Start](#quick-start)
3. [Key Features](#key-features)
4. [Usage Modes](#usage-modes)
5. [Parameter Reference](#parameter-reference)
6. [Use Cases & Examples](#use-cases--examples)
7. [Output Format](#output-format)
8. [Tips & Best Practices](#tips--best-practices)

---

## 🚀 Installation

```bash
# Install the clustering package
cd clustering
pip install -e .

# Install additional dependencies for visualization
pip install pyyaml tqdm matplotlib seaborn
```

---

## ⚡ Quick Start

### Generate a single dataset (CLI)

```bash
python -m clustering.examples.enhanced_data \
  --n-samples 1000 \
  --d 4 \
  --K 4 \
  --shape-mode spherical \
  --overlap-level medium \
  --noise-ratio 0.1 \
  --output data.csv
```

### Generate from Python

```python
from clustering.examples.enhanced_data import EnhancedSimSpec, EnhancedSimGenerator

# Create specification
spec = EnhancedSimSpec(
    n_samples=1000,
    d=4,
    K=4,
    random_state=42,
    shape_mode='spherical',
    overlap_level='medium',
    noise_ratio=0.1
)

# Generate dataset
generator = EnhancedSimGenerator(spec)
df, metadata = generator.generate()

# Access components
X = df[[c for c in df.columns if c.startswith('x')]].values
y_true = df['y_true'].values
centers = df.attrs['centers_true']
X_scaled = df.attrs['X_scaled']
```

### Batch generation from YAML

```bash
# Generate example config
python batch_generation_system.py --config my_config.yaml --generate-example

# Edit my_config.yaml to customize parameters

# Run batch generation
python batch_generation_system.py --config my_config.yaml
```

---

## ✨ Key Features

### 1. **Flexible Scaling** (Output Stage Only)
- **During generation**: Data stays in natural scale
- **Output options**: `none`, `zscore` (z-score normalization), `minmax` (scale to [0,1])
- Scaling parameters saved in metadata for reproducibility

### 2. **Dimension Control**
- **PCA-like mode**: Variance decays geometrically across dimensions (realistic)
- **Equal mode**: All dimensions have equal variance (isotropic)
- Optional random rotation to simulate PCA embedding randomness

### 3. **Cluster Size Distribution**
- **Balanced**: Equal size clusters
- **Imbalanced Factor**: Specify max/min ratio (e.g., 3×, 10×)
- **Dirichlet**: Sample from Dirichlet distribution with concentration α

### 4. **Cluster Shapes**
- **Spherical**: Isotropic Gaussians (σ²I)
- **Elliptical**: Anisotropic with elongation ratio κ = σ_max/σ_min
- **Control**: Global (all clusters same shape) or per-cluster variation

### 5. **Cluster Placement**
- **Fixed layouts**: corners, cross, circle, line
- **Random with separation**: Minimum Mahalanobis distance constraint
- **Overlap control**: Low/medium/high separability

### 6. **Background Noise**
- **Types**: Uniform box, t-distribution (heavy-tailed), mixture
- **Ratio**: 0-100% of total samples
- **Optional corridor**: Bridge between clusters (tests linking patterns)

### 7. **Missing Data Mechanisms**
- **MCAR**: Missing Completely At Random
- **MAR**: Missing At Random (depends on observed features)
- **MNAR**: Missing Not At Random (depends on missing value itself)
- **Block**: Entire features missing for subsets (models incomplete tests/surveys)

### 8. **Multi-Seed Support**
- Generate multiple independent datasets with different seeds
- Enables statistical significance testing
- Manifest tracks all parameters for easy analysis

---

## 🎯 Usage Modes

### Mode 1: Single Dataset (Quick Testing)

**When to use**: Testing if your algorithm works, quick prototyping

```python
from clustering.examples.enhanced_data import EnhancedSimSpec, EnhancedSimGenerator

spec = EnhancedSimSpec(
    n_samples=500,
    d=4,
    K=3,
    random_state=42
)
generator = EnhancedSimGenerator(spec)
df, metadata = generator.generate()
```

### Mode 2: Systematic Study (Python Loop)

**When to use**: Exploring one parameter dimension (e.g., effect of dimensionality)

See `complete_usage_guide.py` for 8 complete examples:
- Dimensionality study (curse of dimensionality)
- Imbalance study
- Overlap study
- Noise robustness
- Missing data handling
- Shape assumptions
- Full benchmark suite

### Mode 3: Batch Generation (YAML Config)

**When to use**: Large-scale experiments, reproducible research, thesis/paper benchmarks

```bash
# Step 1: Create config
python batch_generation_system.py --config benchmark.yaml --generate-example

# Step 2: Edit benchmark.yaml to define parameter grid

# Step 3: Generate all datasets
python batch_generation_system.py --config benchmark.yaml

# Output: experiments/simulated_datasets/manifest.csv
#         Lists all generated datasets with parameters
```

---

## 📖 Parameter Reference

### Basic Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `n_samples` | int | 1000 | Total number of samples |
| `d` | int | 4 | Number of dimensions/features |
| `K` | int | 4 | Number of clusters |
| `random_state` | int | 42 | Random seed for reproducibility |

### Scaling (Output Only)

| Parameter | Options | Default | Description |
|-----------|---------|---------|-------------|
| `scale_method` | none/zscore/minmax | zscore | Output scaling method |

### Dimension Structure

| Parameter | Options | Default | Description |
|-----------|---------|---------|-------------|
| `dim_mode` | pca_like/equal | pca_like | Variance structure |
| `pca_decay_rate` | float | 0.7 | Geometric decay rate (for pca_like) |
| `random_rotation` | bool | False | Apply random orthogonal rotation |

### Cluster Size

| Parameter | Options | Default | Description |
|-----------|---------|---------|-------------|
| `size_mode` | balanced/imbalanced_factor/imbalanced_dirichlet | balanced | Size distribution |
| `imbalance_factor` | float | 3.0 | Max/min ratio (for imbalanced_factor) |
| `dirichlet_alpha` | float | 1.0 | Concentration (for imbalanced_dirichlet) |
| `min_cluster_size` | int | 50 | Minimum samples per cluster |

### Cluster Shape

| Parameter | Options | Default | Description |
|-----------|---------|---------|-------------|
| `shape_mode` | spherical/elliptical | spherical | Covariance structure |
| `shape_control` | global/per_cluster | global | Same shape for all or vary |
| `elongation_ratio` | float | 3.0 | κ = σ_max/σ_min (for elliptical) |
| `base_variance` | float | 1.0 | Base scale for covariances |

### Cluster Placement

| Parameter | Options | Default | Description |
|-----------|---------|---------|-------------|
| `placement` | corners/cross/circle/line/random_minsep | random_minsep | Layout pattern |
| `overlap_level` | low/medium/high | medium | Separability |
| `min_mahalanobis_dist` | float | 3.0 | Min separation (for random_minsep) |

### Background Noise

| Parameter | Options | Default | Description |
|-----------|---------|---------|-------------|
| `noise_ratio` | float [0,1] | 0.1 | Fraction of total samples |
| `noise_type` | uniform_box/t_df/mixture | uniform_box | Distribution type |
| `noise_t_df` | int | 3 | Degrees of freedom (for t_df) |
| `add_corridor` | bool | False | Add bridge between clusters |

### Missing Data

| Parameter | Options | Default | Description |
|-----------|---------|---------|-------------|
| `missing_mechanism` | none/MCAR/MAR/MNAR/block | none | Missingness type |
| `missing_rate` | float [0,1] | 0.1 | Fraction of missing values |
| `mar_feature_idx` | int | 0 | Feature determining MAR |
| `mnar_threshold` | float | 0.0 | Threshold for MNAR |
| `block_features` | list[int] | [] | Features with block missingness |

---

## 💡 Use Cases & Examples

### Use Case 1: Test Clustering Algorithm

**Scenario**: You implemented a new clustering algorithm and want to verify it works.

```python
# Generate simple well-separated clusters
spec = EnhancedSimSpec(
    n_samples=500,
    d=2,
    K=3,
    overlap_level='low',
    noise_ratio=0.05
)
df, _ = EnhancedSimGenerator(spec).generate()

# Run your algorithm
from your_package import YourClusteringAlgorithm
X = df[[c for c in df.columns if c.startswith('x')]].values
y_pred = YourClusteringAlgorithm().fit_predict(X)

# Evaluate
from sklearn.metrics import adjusted_rand_score
y_true = df['y_true'].values
print(f"ARI: {adjusted_rand_score(y_true, y_pred):.3f}")
```

### Use Case 2: Compare Multiple Algorithms

**Scenario**: Compare K-means, GMM, DBSCAN, and your method.

```python
from sklearn.cluster import KMeans, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

# Generate test dataset
spec = EnhancedSimSpec(d=4, K=5, overlap_level='medium')
df, _ = EnhancedSimGenerator(spec).generate()
X = df[[c for c in df.columns if c.startswith('x')]].values
y_true = df['y_true'].values

# Run algorithms
algorithms = {
    'K-means': KMeans(n_clusters=5),
    'GMM': GaussianMixture(n_components=5),
    'DBSCAN': DBSCAN(eps=0.5, min_samples=10),
}

for name, algo in algorithms.items():
    y_pred = algo.fit_predict(X)
    ari = adjusted_rand_score(y_true, y_pred)
    nmi = normalized_mutual_info_score(y_true, y_pred)
    print(f"{name:12s}: ARI={ari:.3f}, NMI={nmi:.3f}")
```

### Use Case 3: Hyperparameter Tuning

**Scenario**: Find optimal parameters for your algorithm across different data characteristics.

```bash
# Run the complete usage guide
python complete_usage_guide.py
```

This generates datasets for:
- Different dimensionalities (2, 4, 8, 16)
- Different cluster counts (3, 5, 10)
- Different overlap levels (low, medium, high)
- Different noise levels (0%, 10%, 20%, 30%)

Then tune hyperparameters on each category.

### Use Case 4: Robustness Testing

**Scenario**: Test if your algorithm degrades gracefully under adverse conditions.

```python
# Test robustness to noise
for noise_ratio in [0.0, 0.1, 0.2, 0.3, 0.4]:
    spec = EnhancedSimSpec(
        d=4, K=4,
        noise_ratio=noise_ratio,
        noise_type='t_df'  # Heavy-tailed noise (harder)
    )
    df, _ = EnhancedSimGenerator(spec).generate()
    # ... run algorithm and record performance
```

### Use Case 5: Thesis/Paper Benchmark

**Scenario**: Comprehensive evaluation for publication.

```yaml
# config_paper_benchmark.yaml
output_dir: "paper_experiments"
seeds:
  mode: "list"
  values: [42, 123, 456, 789, 1024]  # 5 replicates

parameter_grid:
  d: [2, 4, 8, 16]
  K: [3, 5, 8, 12]
  overlap_level: ["low", "medium", "high"]
  shape_mode: ["spherical", "elliptical"]
  noise_ratio: [0.0, 0.1, 0.2]
```

```bash
python batch_generation_system.py --config config_paper_benchmark.yaml
# Generates: 4×4×3×2×3×5 = 1440 datasets
```

---

## 📦 Output Format

Each dataset consists of:

### 1. Data CSV (`data.csv`)
```csv
x0,x1,x2,x3,y_true
0.123,0.456,0.789,0.012,0
0.234,0.567,0.890,0.123,0
...
-0.456,-0.789,-0.012,-0.345,-1  # Noise point
```

- **Feature columns**: `x0, x1, ..., x{d-1}`
- **Label column**: `y_true` (clusters: 0, 1, ..., K-1; noise: -1)

### 2. Scaled Data CSV (`data_scaled.csv`)
Same structure, but features are scaled according to `scale_method`.

### 3. Metadata JSON (`data.json`)
```json
{
  "n_samples": 1000,
  "d": 4,
  "K": 4,
  "random_state": 42,
  "scale_method": "zscore",
  "scale_params": {
    "method": "zscore",
    "mean": [0.01, 0.02, -0.01, 0.00],
    "std": [1.05, 0.98, 1.02, 1.01]
  },
  "cluster_configs": [
    {
      "size": 250,
      "mean": [1.5, 2.0, -0.5, 1.0],
      "covariance": [[1.0, 0.0, 0.0, 0.0], ...]
    },
    ...
  ],
  ...
}
```

### 4. Missing Mask (if applicable, `data_mask.npy`)
Binary numpy array indicating which values are missing.

### 5. Manifest CSV (`manifest.csv`)
For batch generation, lists all datasets with their parameters:
```csv
experiment_name,seed,d,K,overlap_level,...
d4_K3_n1000_med_sph_noise10_seed42,42,4,3,medium,...
```

---

## 💡 Tips & Best Practices

### Sample Size Guidelines

Maintain adequate sample density to avoid KDE instability:

| Dimensionality | Min Samples/Cluster | Recommended Total |
|----------------|---------------------|-------------------|
| d=2 | 150 | 600+ (for K=4) |
| d=4 | 300 | 1200+ |
| d=8 | 500 | 2000+ |
| d=16 | 800 | 3200+ |

### Choosing Overlap Levels

- **Low overlap** (well-separated): Easy datasets, most algorithms work
- **Medium overlap**: Moderate difficulty, differentiates methods
- **High overlap**: Hard datasets, only sophisticated methods work

### Noise Considerations

- Start with 10% noise (realistic)
- 20-30% noise tests robustness
- >40% noise is extreme (may not represent real scenarios)

### Missing Data Best Practices

- Always test MCAR first (baseline)
- MAR is most common in practice
- MNAR is hardest but important for sensitive applications
- Missing rates >30% require specialized imputation methods

### Computational Efficiency

Generating 1000 datasets with seeds=[1..5]:
- **Sequential**: ~30-60 minutes
- **Parallel** (recommended): ~5-10 minutes

```python
from joblib import Parallel, delayed

def generate_one(spec):
    return EnhancedSimGenerator(spec).generate()

results = Parallel(n_jobs=-1)(
    delayed(generate_one)(spec) for spec in spec_list
)
```

### Reproducibility Checklist

✅ Always set `random_state`  
✅ Save metadata with every dataset  
✅ Use version control for config files  
✅ Document algorithm versions used  
✅ Report results as mean±std over seeds  

---

## 🔍 Troubleshooting

### Issue: "Failed to find separated centers"

**Cause**: Too many clusters for given dimensionality + separation constraint

**Solution**: 
- Reduce K
- Increase d
- Lower `min_mahalanobis_dist`
- Use higher `overlap_level`

### Issue: Poor clustering performance on all algorithms

**Check**:
- Is overlap_level='high'? (Clusters may be inseparable)
- Is noise_ratio>0.3? (Too much noise)
- Is missing_rate>0.3? (Try better imputation)
- Is d very high? (Curse of dimensionality)

### Issue: Generated dataset looks unrealistic

**Remember**: This is **simulated** data (ideal models), not **synthetic** data (mimicking real data). For realistic benchmarks:
- Use `dim_mode='pca_like'` (not all dims equally important)
- Set `random_rotation=True` (arbitrary axes)
- Include noise and missingness
- Use imbalanced clusters
- Test on real data too!

---

## 📚 Citation

If you use this generator in your research, please cite:

```bibtex
@software{simulated_clustering_data,
  author = {Amaral Lab},
  title = {Simulated Clustering Data Generator},
  year = {2025},
  url = {https://github.com/amarallab/clustering}
}
```

---

## 📞 Support

For questions, issues, or feature requests:
- Open an issue on GitHub
- Contact: amaral-lab@northwestern.edu

---

**Happy Clustering! 🎯**

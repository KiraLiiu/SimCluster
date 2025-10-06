# Simulated Clustering Data Generator

**Version**: 2.0 (Updated October 2025)  
**Status**: Production Ready

A comprehensive toolkit for generating **simulated clustering datasets** with precise control over all data characteristics. Perfect for algorithm benchmarking, robustness testing, and reproducible research.

---

## 📌 Quick Links

- [Installation](#-installation)
- [5-Minute Quickstart](#-5-minute-quickstart)
- [Key Features](#-key-features)
- [Complete Parameter Guide](#-parameter-reference)
- [Usage Examples](#-usage-examples)
- [Troubleshooting](#-troubleshooting)

---

## 🚀 Installation

```bash
# Clone and install
cd clustering
pip install -e .

# Additional dependencies for examples
pip install pyyaml tqdm matplotlib seaborn
```

**Requirements**: Python 3.8+, NumPy, Pandas, SciPy, scikit-learn

---

## ⚡ 5-Minute Quickstart

### Option 1: Command Line (Fastest)

```bash
# Generate dataset with 1000 samples, 4 dimensions, 4 clusters
python -m src.simulated_data.simulated_data_generator \
  --n-samples 1000 --d 4 --K 4 \
  --overlap-level medium \
  --noise-ratio 0.1 --noise-mode add \
  --output my_data.csv
```

**Output Files**:
- `my_data.csv` - Main dataset (features x0, x1, ..., label y_true)
- `my_data_scaled.csv` - Z-score normalized version
- `my_data.json` - Complete metadata

### Option 2: Python Script (Most Flexible)

```python
from src.simulated_data.simulated_data_generator import EnhancedSimSpec, EnhancedSimGenerator

# Define dataset specification
spec = EnhancedSimSpec(
    n_samples=1000,      # Number of cluster samples
    d=4,                 # Dimensions
    K=4,                 # Number of clusters
    random_state=42,     # For reproducibility
    overlap_level='medium',
    noise_ratio=0.1,     # 10% noise
    noise_mode='add'     # Add noise on top (not replace)
)

# Generate
generator = EnhancedSimGenerator(spec)
df, metadata = generator.generate()

# Use the data
X = df[[f'x{i}' for i in range(4)]].values
y_true = df['y_true'].values

print(f"Total samples: {len(df)}")
print(f"Cluster samples: {(y_true >= 0).sum()}")
print(f"Noise samples: {(y_true == -1).sum()}")
```

### Option 3: Batch Generation with YAML

```bash
# Step 1: Generate template
python scripts/1_generate_simulated_datasets/batch_generation_system.py \
  --config my_experiment.yaml --generate-example

# Step 2: Edit my_experiment.yaml (customize parameters)

# Step 3: Run batch generation
python scripts/1_generate_simulated_datasets/batch_generation_system.py \
  --config my_experiment.yaml
```

---

## ✨ Key Features

### 1. **Flexible Noise Handling** 🆕

Control how noise is added to your dataset:

| Mode | `n_samples` Meaning | Behavior | Total Samples | Use Case |
|------|---------------------|----------|---------------|----------|
| **`replace`** | Total dataset size | Noise replaces cluster samples | Fixed = `n_samples` | Fixed dataset size |
| **`add`** | Cluster samples only | Noise added on top | Variable > `n_samples` | Fixed cluster structure |

**Example**:
```python
# Replace mode: 900 cluster + 100 noise = 1000 total
spec1 = EnhancedSimSpec(n_samples=1000, noise_ratio=0.1, noise_mode='replace')

# Add mode: 1000 cluster + 111 noise ≈ 1111 total (10% noise)
spec2 = EnhancedSimSpec(n_samples=1000, noise_ratio=0.1, noise_mode='add')
```

### 2. **Realistic Dimension Structures**

- **`pca_like`**: Variance decays geometrically (σ² ∝ decay^d) - mimics real data
- **`equal`**: All dimensions have equal variance (isotropic)
- **Random rotation**: Simulates arbitrary coordinate systems

### 3. **Cluster Size Control**

| Mode | Description | Parameters |
|------|-------------|------------|
| `balanced` | Equal-sized clusters | - |
| `imbalanced_factor` | Geometric progression | `imbalance_factor` (e.g., 10.0 = 10× ratio) |
| `imbalanced_dirichlet` | Dirichlet distribution | `dirichlet_alpha` (lower = more imbalance) |

### 4. **Cluster Shape Flexibility**

- **Spherical**: Isotropic Gaussians (σ²I)
- **Elliptical**: Anisotropic with elongation κ = σ_max/σ_min
- **Per-cluster variation**: Each cluster gets random shape

### 5. **Strategic Cluster Placement**

| Mode | Description | Best For |
|------|-------------|----------|
| `random_minsep` | Random with minimum separation | Realistic scenarios |
| `circle` | Arranged in a circle | Symmetry testing |
| `line` | Along a line | Density-based methods |
| `corners` | Hypercube corners | High-dimensional testing |
| `cross` | Along coordinate axes | Axis-aligned methods |

### 6. **Background Noise Types**

- **`uniform_box`**: Uniform in bounding box (tests outlier detection)
- **`t_df`**: Heavy-tailed t-distribution (tests robustness)
- **`mixture`**: Combination of uniform + t (realistic noise)

### 7. **Missing Data Mechanisms**

| Mechanism | Description | Parameters |
|-----------|-------------|------------|
| `MCAR` | Missing Completely At Random | `missing_rate` |
| `MAR` | Missing At Random (depends on observed) | `mar_feature_idx` |
| `MNAR` | Missing Not At Random (depends on missing value) | `mnar_threshold` |
| `block` | Entire features missing for subsets | `block_features` |

### 8. **Complete Metadata Tracking**

Every dataset includes:
- All generation parameters
- Cluster centers and covariances (raw + scaled)
- Scaling parameters (mean, std, min, max)
- Actual sample counts
- JSON format for easy parsing

---

## 📖 Parameter Reference

### Core Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `n_samples` | int | 1000 | Cluster samples (or total if `noise_mode='replace'`) |
| `d` | int | 4 | Number of dimensions |
| `K` | int | 4 | Number of clusters |
| `random_state` | int | 42 | Random seed |

### Noise Parameters 🆕

| Parameter | Options | Default | Description |
|-----------|---------|---------|-------------|
| `noise_ratio` | float [0,1) | 0.1 | Fraction of noise |
| **`noise_mode`** | **replace / add** | **replace** | **How noise is added** |
| `noise_type` | uniform_box / t_df / mixture | uniform_box | Noise distribution |
| `noise_t_df` | int | 3 | Degrees of freedom for t |

### Dimension Structure

| Parameter | Options | Default | Description |
|-----------|---------|---------|-------------|
| `dim_mode` | pca_like / equal | pca_like | Variance structure |
| `pca_decay_rate` | float | 0.7 | Decay rate (for pca_like) |
| `random_rotation` | bool | False | Apply random rotation |

### Cluster Size

| Parameter | Options | Default | Description |
|-----------|---------|---------|-------------|
| `size_mode` | balanced / imbalanced_factor / imbalanced_dirichlet | balanced | Size distribution |
| `imbalance_factor` | float | 3.0 | Max/min ratio |
| `dirichlet_alpha` | float | 1.0 | Concentration |
| `min_cluster_size` | int | 50 | Minimum size |

### Cluster Shape

| Parameter | Options | Default | Description |
|-----------|---------|---------|-------------|
| `shape_mode` | spherical / elliptical | spherical | Covariance type |
| `shape_control` | global / per_cluster | global | Variation control |
| `elongation_ratio` | float | 3.0 | κ = σ_max/σ_min |
| `base_variance` | float | 1.0 | Base scale |

### Cluster Placement

| Parameter | Options | Default | Description |
|-----------|---------|---------|-------------|
| `placement` | random_minsep / corners / cross / circle / line | random_minsep | Layout pattern |
| `overlap_level` | low / medium / high | medium | Separability |
| `min_mahalanobis_dist` | float | 3.0 | Min separation |

### Scaling (Output Only)

| Parameter | Options | Default | Description |
|-----------|---------|---------|-------------|
| `scale_method` | none / zscore / minmax | zscore | Output scaling |
| `return_scaled` | bool | False | Return scaled in main DataFrame |

### Missing Data

| Parameter | Options | Default | Description |
|-----------|---------|---------|-------------|
| `missing_mechanism` | none / MCAR / MAR / MNAR / block | none | Missingness type |
| `missing_rate` | float [0,1] | 0.1 | Fraction missing |
| `mar_feature_idx` | int | 0 | Feature for MAR |
| `mnar_threshold` | float | 0.0 | Threshold for MNAR |
| `block_features` | list[int] | [] | Block features |

---

## 💡 Usage Examples

### Example 1: Test Your Algorithm (Basic)

```python
from src.simulated_data.simulated_data_generator import EnhancedSimSpec, EnhancedSimGenerator
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

# Generate simple test data
spec = EnhancedSimSpec(
    n_samples=500, d=2, K=3,
    overlap_level='low',
    noise_ratio=0.05,
    noise_mode='add'
)

df, _ = EnhancedSimGenerator(spec).generate()

# Extract features and labels
X = df[[f'x{i}' for i in range(spec.d)]].values
y_true = df['y_true'].values

# Filter out noise for fair evaluation
mask = y_true >= 0
X_clean = X[mask]
y_clean = y_true[mask]

# Run your algorithm
kmeans = KMeans(n_clusters=3, random_state=42)
y_pred = kmeans.fit_predict(X_clean)

# Evaluate
ari = adjusted_rand_score(y_clean, y_pred)
print(f"ARI: {ari:.3f}")
```

### Example 2: Compare Noise Modes

```python
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

for idx, mode in enumerate(['replace', 'add']):
    spec = EnhancedSimSpec(
        n_samples=1000, d=2, K=3,
        noise_ratio=0.15,
        noise_mode=mode
    )
    
    df, _ = EnhancedSimGenerator(spec).generate()
    
    # Plot clusters
    for k in range(3):
        mask = df['y_true'] == k
        axes[idx].scatter(df.loc[mask, 'x0'], df.loc[mask, 'x1'], 
                         s=30, alpha=0.6, label=f'Cluster {k}')
    
    # Plot noise
    noise_mask = df['y_true'] == -1
    axes[idx].scatter(df.loc[noise_mask, 'x0'], df.loc[noise_mask, 'x1'],
                     s=10, alpha=0.3, c='gray', marker='x', label='Noise')
    
    n_cluster = (df['y_true'] >= 0).sum()
    n_noise = (df['y_true'] == -1).sum()
    axes[idx].set_title(f"noise_mode='{mode}'\n"
                        f"Cluster: {n_cluster}, Noise: {n_noise}, Total: {len(df)}")
    axes[idx].legend()

plt.tight_layout()
plt.savefig('noise_mode_comparison.png', dpi=150)
```

### Example 3: Imbalanced Clusters Study

```python
# Test algorithm robustness to cluster imbalance
results = []

for imbalance in [1.0, 3.0, 10.0, 20.0]:
    spec = EnhancedSimSpec(
        n_samples=1000, d=4, K=5,
        size_mode='imbalanced_factor',
        imbalance_factor=imbalance,
        noise_ratio=0.1,
        noise_mode='add'
    )
    
    df, metadata = EnhancedSimGenerator(spec).generate()
    
    # Get cluster sizes
    sizes = df[df['y_true'] >= 0]['y_true'].value_counts().sort_index()
    actual_imbalance = sizes.max() / sizes.min()
    
    results.append({
        'target_imbalance': imbalance,
        'actual_imbalance': actual_imbalance,
        'sizes': sizes.tolist()
    })
    
    print(f"IF={imbalance:.1f}: sizes={sizes.tolist()}, "
          f"actual IF={actual_imbalance:.2f}")
```

### Example 4: Dimensionality Study (Curse of Dimensionality)

```python
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import adjusted_rand_score

results = []

for d in [2, 4, 8, 16, 32]:
    spec = EnhancedSimSpec(
        n_samples=1000, d=d, K=5,
        dim_mode='pca_like',
        overlap_level='medium',
        noise_ratio=0.1,
        noise_mode='add'
    )
    
    df, _ = EnhancedSimGenerator(spec).generate()
    X = df[[f'x{i}' for i in range(d)]].values
    y_true = df['y_true'].values
    
    # Filter noise
    mask = y_true >= 0
    X_clean, y_clean = X[mask], y_true[mask]
    
    # Test algorithms
    kmeans_pred = KMeans(n_clusters=5).fit_predict(X_clean)
    
    ari = adjusted_rand_score(y_clean, kmeans_pred)
    results.append({'d': d, 'ARI': ari})
    
    print(f"d={d:2d}: ARI={ari:.3f}")
```

### Example 5: Robustness to Noise

```python
# Test algorithm performance at different noise levels
noise_levels = [0.0, 0.05, 0.1, 0.2, 0.3]
results = []

for noise_ratio in noise_levels:
    spec = EnhancedSimSpec(
        n_samples=1000, d=4, K=4,
        noise_ratio=noise_ratio,
        noise_mode='add',  # Keep cluster structure constant
        noise_type='t_df'  # Heavy-tailed noise
    )
    
    df, _ = EnhancedSimGenerator(spec).generate()
    
    # Your algorithm here
    # results.append(...)
```

### Example 6: Missing Data Handling

```python
from sklearn.impute import SimpleImputer

# Generate data with different missing mechanisms
for mechanism in ['MCAR', 'MAR', 'MNAR']:
    spec = EnhancedSimSpec(
        n_samples=1000, d=4, K=4,
        missing_mechanism=mechanism,
        missing_rate=0.2
    )
    
    df, _ = EnhancedSimGenerator(spec).generate()
    
    # Check missing pattern
    missing_count = df.isna().sum().sum()
    print(f"{mechanism}: {missing_count} missing values")
    
    # Impute and cluster
    X = df[[f'x{i}' for i in range(4)]].values
    X_imputed = SimpleImputer().fit_transform(X)
    
    # Run clustering on imputed data
    # ...
```

### Example 7: Shape Assumptions Test

```python
# Compare spherical vs elliptical clusters
for shape in ['spherical', 'elliptical']:
    spec = EnhancedSimSpec(
        n_samples=1000, d=4, K=4,
        shape_mode=shape,
        shape_control='per_cluster',  # Vary across clusters
        elongation_ratio=5.0  # For elliptical
    )
    
    df, metadata = EnhancedSimGenerator(spec).generate()
    
    # Gaussian Mixture Model should work better on elliptical
    # K-means should struggle with elongated clusters
```

### Example 8: Batch Generation for Paper

```yaml
# benchmark_config.yaml
output_dir: "paper_experiments"

seeds:
  values: [42, 123, 456, 789, 1024]  # 5 replicates

base_config:
  n_samples: 1000
  scale_method: "zscore"
  noise_mode: "add"

parameter_grid:
  d: [2, 4, 8, 16]
  K: [3, 5, 8]
  overlap_level: ["low", "medium", "high"]
  shape_mode: ["spherical", "elliptical"]
  noise_ratio: [0.0, 0.1, 0.2]
```

```bash
# Generate: 4×3×3×2×3×5 = 1080 datasets
python scripts/1_generate_simulated_datasets/batch_generation_system.py \
  --config benchmark_config.yaml
```

---

## 📦 Output Format

### DataFrame Structure

```python
df.head()
#       x0      x1      x2      x3  y_true
# 0   1.23    0.45   -0.67    1.89       0
# 1   0.12   -1.34    0.56   -0.78       0
# 2  -2.34    1.56   -0.89    0.12       1
# ...
# 998  5.67   -2.34    1.23   -0.45      -1  # Noise point
```

### Stored Attributes

```python
# Access stored data
df.attrs['centers_true']        # Original cluster centers
df.attrs['covariances_true']    # Original covariances
df.attrs['X_scaled']            # Scaled features (if not main)
df.attrs['X_raw']               # Raw features (if not main)
df.attrs['mask_missing']        # Boolean mask of missing values
df.attrs['metadata']            # Complete metadata dict
```

### Metadata JSON

```json
{
  "n_samples": 1000,
  "d": 4,
  "K": 4,
  "noise_mode": "add",
  "noise_ratio": 0.1,
  "n_samples_actual": 1111,
  "cluster_configs": [
    {
      "size": 250,
      "mean": [0.0, 0.0, 0.0, 0.0],
      "covariance": [[1.0, ...], ...]
    },
    ...
  ],
  "scale_params": {
    "method": "zscore",
    "mean": [0.01, -0.02, 0.03, -0.01],
    "std": [1.42, 1.38, 1.45, 1.40]
  }
}
```

---

## 🎯 Best Practices

### ✅ DO

- **Set `random_state`** for reproducibility
- **Use multiple seeds** (≥5) for statistical significance
- **Start simple** (low overlap, no noise) then increase difficulty
- **Filter noise points** (`y_true >= 0`) when evaluating against ground truth
- **Use `noise_mode='add'`** when comparing noise robustness
- **Check `n_samples_actual`** in metadata for actual dataset size
- **Save metadata** with every dataset

### ❌ DON'T

- Use only 1 seed (not statistically robust)
- Ignore noise points in evaluation (include them or filter consistently)
- Use `noise_ratio > 0.5` (unrealistic)
- Use `missing_rate > 0.5` (unrealistic)
- Forget to check if `d << n_samples` (need ~100×d samples minimum)

---

## 🆘 Troubleshooting

### Problem: Clusters look identical despite changing noise_ratio

**Cause**: Using `noise_mode='replace'` (default) changes cluster sizes  
**Solution**: Use `noise_mode='add'` to keep cluster structure constant

```python
# Wrong: cluster size changes with noise
spec = EnhancedSimSpec(noise_ratio=0.2, noise_mode='replace')  

# Right: cluster size stays constant
spec = EnhancedSimSpec(noise_ratio=0.2, noise_mode='add')
```

### Problem: Algorithm performs poorly on all datasets

**Check**:
1. Is `overlap_level='high'`? → Clusters may be truly inseparable
2. Is `noise_ratio > 0.3`? → Too much noise
3. Is `d > 16` without enough samples? → Curse of dimensionality
4. Are you including noise points in evaluation? → Filter with `y_true >= 0`

### Problem: "ValueError: noise_ratio must be < 1.0"

**Cause**: Using `noise_mode='add'` with `noise_ratio ≥ 1.0`  
**Solution**: Use lower noise_ratio (e.g., 0.1-0.3)

### Problem: Clusters too easy to separate

**Solution**: Increase difficulty
```python
spec = EnhancedSimSpec(
    overlap_level='high',      # Lower separation
    noise_ratio=0.2,           # More noise
    noise_mode='add',
    shape_mode='elliptical',   # Non-spherical
    size_mode='imbalanced_factor',  # Unequal sizes
    imbalance_factor=10.0
)
```

### Problem: Generated data looks unrealistic

**Remember**: This is **simulated** data from ideal statistical models, not real-world data.

**For more realism**:
```python
spec = EnhancedSimSpec(
    dim_mode='pca_like',           # Realistic variance decay
    pca_decay_rate=0.6,
    random_rotation=True,          # Arbitrary coordinates
    shape_mode='elliptical',       # Non-spherical
    shape_control='per_cluster',   # Varying shapes
    size_mode='imbalanced_dirichlet',  # Natural variation
    dirichlet_alpha=0.5,
    noise_ratio=0.15,
    noise_type='mixture'           # Realistic noise
)
```

### Problem: Too slow for large experiments

**Solution**: Parallel processing
```python
from joblib import Parallel, delayed

specs = [...]  # List of EnhancedSimSpec objects

results = Parallel(n_jobs=-1)(
    delayed(lambda s: EnhancedSimGenerator(s).generate())(spec)
    for spec in specs
)
```

---

## 📚 Additional Resources

- **Complete Examples**: `scripts/1_generate_simulated_datasets/usage_guide.py`
- **Batch Generation**: `scripts/1_generate_simulated_datasets/batch_generation_system.py`
- **Quick Reference**: `scripts/1_generate_simulated_datasets/quickstart_guide.md`
- **Config Template**: `scripts/1_generate_simulated_datasets/config.yaml`

---

## 🔖 Version History

- **v2.0 (Oct 2025)**: Added `noise_mode` parameter, updated docs
- **v1.5**: Added missing data mechanisms
- **v1.0**: Initial release

---

## 📄 Citation

If you use this generator in your research, please cite:

```bibtex
@software{simulated_clustering_generator,
  title={Enhanced Simulated Clustering Data Generator},
  author={Research Team},
  year={2025},
  version={2.0}
}
```

---

## 📞 Support

For issues or questions:
1. Check this README
2. See examples in `usage_guide.py`
3. Open an issue on the repository

---

**Happy Clustering!** 🎯
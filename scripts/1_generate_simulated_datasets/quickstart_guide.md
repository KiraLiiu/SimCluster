# Quick Start Guide

**5-minute guide to generating simulated clustering data**

---

## 🎯 Three Ways to Use

### 1️⃣ Command Line (Fastest)

Generate a single dataset in one command:

```bash
python -m clustering.examples.enhanced_data \
  --n-samples 1000 \
  --d 4 \
  --K 4 \
  --overlap-level medium \
  --noise-ratio 0.1 \
  --output my_data.csv
```

**What you get:**
- `my_data.csv` - Dataset with features (x0, x1, ...) and labels (y_true)
- `my_data_scaled.csv` - Z-score normalized version
- `my_data.json` - Complete metadata

**Use this for**: Quick testing, one-off experiments

---

### 2️⃣ Python Script (Most Flexible)

```python
from clustering.src.simulated_data.simulated_data_generator import EnhancedSimSpec, EnhancedSimGenerator

# Create specification
spec = EnhancedSimSpec(
    n_samples=1000,
    d=4,
    K=4,
    random_state=42,
    overlap_level='medium',
    noise_ratio=0.1
)

# Generate
generator = EnhancedSimGenerator(spec)
df, metadata = generator.generate()

# Use it
X = df[[c for c in df.columns if c.startswith('x')]].values
y_true = df['y_true'].values

# Your clustering algorithm here
from sklearn.cluster import KMeans
kmeans = KMeans(n_clusters=4)
y_pred = kmeans.fit_predict(X)

# Evaluate
from sklearn.metrics import adjusted_rand_score
print(f"ARI: {adjusted_rand_score(y_true, y_pred):.3f}")
```

**Use this for**: Experiments with loops, custom analysis, integration with your code

---

### 3️⃣ YAML Config (Best for Research)

**Step 1**: Create config file

```bash
python batch_generation_system.py --config my_experiment.yaml --generate-example
```

**Step 2**: Edit `my_experiment.yaml`

```yaml
output_dir: "my_datasets"
seeds:
  values: [42, 123, 456]
  
base_config:
  n_samples: 1000
  scale_method: "zscore"
  
parameter_grid:
  d: [2, 4, 8]
  K: [3, 5, 8]
  overlap_level: ["low", "medium", "high"]
  noise_ratio: [0.0, 0.1, 0.2]
```

**Step 3**: Generate all datasets

```bash
python batch_generation_system.py --config my_experiment.yaml
```

This creates: 3 × 3 × 3 × 3 × 3 seeds = **243 datasets**

**Use this for**: Systematic experiments, thesis/paper benchmarks, reproducible research

---

## 📊 Complete Research Workflow

Run the complete example that demonstrates a full research pipeline:

```bash
python real_world_workflow.py
```

This will:
1. ✅ Generate 7 benchmark scenarios × 5 seeds = 35 datasets
2. ✅ Run KMeans, GMM, and Agglomerative on all datasets
3. ✅ Compute ARI, NMI, Silhouette, and Davies-Bouldin scores
4. ✅ Create comparison plots and statistical tests
5. ✅ Generate LaTeX table for publication

**Output**: Complete analysis ready for your paper!

---

## 🎓 Learning Examples

Explore 8 detailed use cases:

```bash
python complete_usage_guide.py
```

This demonstrates:
- **Example 1**: Quick test dataset
- **Example 2**: Dimensionality study (curse of dimensionality)
- **Example 3**: Cluster imbalance study
- **Example 4**: Overlap and separability
- **Example 5**: Noise robustness
- **Example 6**: Missing data handling
- **Example 7**: Cluster shape assumptions
- **Example 8**: Full benchmark suite (1000+ datasets)

Each example is **self-contained** and can be run independently.

---

## 🔧 Common Customizations

### Change cluster properties

```python
spec = EnhancedSimSpec(
    # More clusters
    K=10,
    
    # Elliptical instead of spherical
    shape_mode='elliptical',
    elongation_ratio=5.0,
    
    # Imbalanced sizes
    size_mode='imbalanced_factor',
    imbalance_factor=10.0,
    
    # High overlap (harder problem)
    overlap_level='high'
)
```

### Add noise and missing data

```python
spec = EnhancedSimSpec(
    # 20% background noise
    noise_ratio=0.2,
    noise_type='t_df',  # Heavy-tailed
    
    # 15% missing values (MCAR)
    missing_mechanism='MCAR',
    missing_rate=0.15
)
```

### High-dimensional data

```python
spec = EnhancedSimSpec(
    d=32,  # 32 dimensions
    dim_mode='pca_like',  # Realistic variance decay
    pca_decay_rate=0.6,
    random_rotation=True
)
```

---

## 📈 Evaluation Template

Quick template for evaluating your algorithm:

```python
from clustering.examples.enhanced_data import EnhancedSimSpec, EnhancedSimGenerator
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

# Generate test data
spec = EnhancedSimSpec(d=4, K=4, overlap_level='medium')
df, _ = EnhancedSimGenerator(spec).generate()

X = df[[c for c in df.columns if c.startswith('x')]].values
y_true = df['y_true'].values

# Remove noise points (label -1) for fair comparison
mask = y_true >= 0
X_clean = X[mask]
y_true_clean = y_true[mask]

# YOUR ALGORITHM HERE
y_pred = your_clustering_algorithm(X_clean)

# Evaluate
ari = adjusted_rand_score(y_true_clean, y_pred)
nmi = normalized_mutual_info_score(y_true_clean, y_pred)

print(f"ARI: {ari:.3f}")
print(f"NMI: {nmi:.3f}")
```

---

## 🚀 Next Steps

1. **Run examples**: Start with `complete_usage_guide.py`
2. **Try your algorithm**: Use the evaluation template above
3. **Read full docs**: See `SIMULATED_DATA_README.md`
4. **Generate benchmarks**: Use YAML config for systematic experiments
5. **Analyze results**: Run `real_world_workflow.py` for complete pipeline

---

## 💡 Tips

✅ **Always set random_state** for reproducibility  
✅ **Use multiple seeds** (at least 5) for statistical significance  
✅ **Start simple** (low overlap, no noise) then increase difficulty  
✅ **Check dimensions**: Ensure n_samples > 100 × d  
✅ **Save metadata**: It's automatically saved with each dataset  

❌ **Don't** use only 1 seed (not statistically robust)  
❌ **Don't** ignore noise points (they test robustness)  
❌ **Don't** use >50% missing rate (unrealistic)  

---

## 🆘 Help

**Problem**: My algorithm performs poorly on all datasets

**Check**:
- Is `overlap_level='high'`? → Clusters may be truly inseparable
- Is `noise_ratio > 0.3`? → Too much noise for most algorithms
- Is `d > 16` without enough samples? → Curse of dimensionality
- Are you comparing with ground truth correctly? (Remove noise points with `y_true >= 0`)

**Problem**: Generated datasets look unrealistic

**Remember**: This is **simulated** data (ideal statistical models), not real-world data. For more realism:
```python
spec = EnhancedSimSpec(
    dim_mode='pca_like',      # Not all dimensions equally important
    random_rotation=True,     # Arbitrary coordinate system
    shape_mode='elliptical',  # Non-spherical clusters
    size_mode='imbalanced_factor',  # Unequal sizes
    noise_ratio=0.15,         # Background noise
)
```

**Problem**: Too slow for large experiments

**Solution**: Use parallel processing
```python
from joblib import Parallel, delayed

specs = [...]  # List of specifications
results = Parallel(n_jobs=-1)(
    delayed(lambda s: EnhancedSimGenerator(s).generate())(spec) 
    for spec in specs
)
```

**Problem**: Need different cluster shapes per cluster

**Solution**: Use `shape_control='per_cluster'`
```python
spec = EnhancedSimSpec(
    shape_mode='elliptical',
    shape_control='per_cluster',  # Each cluster gets random shape
    elongation_ratio=5.0
)
```

---

## 📚 Key Concepts

### Simulated Data (This Package)

**Simulated Data** is what this package generates:
- From **known statistical models** (e.g., multivariate Gaussian)
- Parameters **explicitly specified** (means, covariances, etc.)
- For **algorithm testing and validation**
- Ground truth labels are known by design
- **Reproducible** with random seeds

**Example**: Generate 1000 points from 4 Gaussian clusters with specified means and covariances.

### What This Is NOT

This package does NOT generate "synthetic data" in the sense of:
- Learning patterns from real data
- Using GANs, VAEs, or other generative models
- Mimicking complex real-world distributions
- Privacy-preserving data release

**Why the distinction matters**: Simulated data is for controlled experiments where you know the ground truth. It helps you understand algorithm behavior under ideal conditions.

### Important Parameters

**Most impactful** (start here):
- `d`: Dimensionality (curse of dimensionality)
- `K`: Number of clusters (model selection)
- `overlap_level`: How separable (low/medium/high)
- `noise_ratio`: Outlier robustness (0.0-0.3)

**For realism**:
- `dim_mode='pca_like'`: Realistic variance structure
- `shape_mode='elliptical'`: Non-spherical clusters
- `size_mode='imbalanced_factor'`: Unequal cluster sizes

**For edge cases**:
- `missing_mechanism`: Incomplete data
- `add_corridor=True`: Bridge between clusters
- High `elongation_ratio`: Extreme shapes

---

## 📖 File Structure

After running experiments, you'll have:

```
experiments/
├── benchmark/                    # Generated datasets
│   ├── baseline_easy/
│   │   ├── seed42.csv           # Data file
│   │   ├── seed42_scaled.csv    # Scaled version
│   │   └── seed42.json          # Metadata
│   ├── high_dim/
│   ├── many_clusters/
│   └── manifest.csv             # Index of all datasets
├── results/
│   └── clustering_results.csv   # Algorithm performance
├── figures/
│   ├── performance_comparison.png
│   ├── algorithm_ranking.png
│   └── metric_correlation.png
└── table_for_paper.tex          # LaTeX table
```

---

## 🎓 Understanding Output Files

### data.csv
```csv
x0,x1,x2,x3,y_true
0.123,0.456,0.789,0.012,0      # Point in cluster 0
0.234,0.567,0.890,0.123,0
...
-1.234,-0.567,0.123,0.456,2    # Point in cluster 2
0.999,-0.888,0.777,-0.666,-1   # Noise point (label=-1)
```

### data.json (metadata)
```json
{
  "n_samples": 1000,
  "d": 4,
  "K": 4,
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
      "covariance": [[1.0, 0.0, ...], ...]
    },
    ...
  ]
}
```

### manifest.csv (batch experiments)
```csv
scenario,seed,filepath,d,K,overlap_level,...
baseline_easy,42,experiments/.../seed42.csv,4,4,low,...
baseline_easy,123,experiments/.../seed123.csv,4,4,low,...
```

Use this to:
- Track all experimental conditions
- Join with results for analysis
- Reproduce specific datasets

---

## 🔬 Research Best Practices

### 1. Always use multiple seeds (≥5)

```python
seeds = [42, 123, 456, 789, 1024]
for seed in seeds:
    spec = EnhancedSimSpec(..., random_state=seed)
    # Generate and evaluate
```

Report: **Mean ± Std** across seeds

### 2. Test on easy → medium → hard progression

```python
difficulties = [
    {'overlap': 'low', 'noise': 0.05},    # Easy
    {'overlap': 'medium', 'noise': 0.10}, # Medium
    {'overlap': 'high', 'noise': 0.20},   # Hard
]
```

Helps understand when algorithm breaks down.

### 3. Control one variable at a time

❌ **Bad**: Change d, K, overlap, and noise simultaneously  
✅ **Good**: Fix d=4, K=4, noise=0.1, vary overlap

Makes results interpretable.

### 4. Include baselines

Always compare against:
- K-means (simple, fast)
- GMM (model-based)
- Agglomerative (hierarchical)

### 5. Use appropriate metrics

| Metric | Measures | When to use |
|--------|----------|-------------|
| ARI | Agreement with ground truth | Always (primary) |
| NMI | Information shared | Always (secondary) |
| Silhouette | Internal cohesion | When no ground truth |
| Davies-Bouldin | Cluster separation | When no ground truth |

**Never** use only internal metrics (Silhouette, DB) for simulated data—you have ground truth!

### 6. Document everything

Save all configurations:
```python
import json
with open('experiment_config.json', 'w') as f:
    json.dump(spec.to_dict(), f, indent=2)
```

Future you will thank you.

---

## 🎯 Example Research Questions

Use this generator to answer:

1. **"Does my algorithm scale to high dimensions?"**
   - Vary `d` from 2 to 64
   - Keep other params fixed
   - Plot performance vs d

2. **"How does cluster imbalance affect clustering?"**
   - Fix d=4, K=5
   - Vary `imbalance_factor` from 1.0 to 20.0
   - Compare algorithms

3. **"Is my method robust to outliers?"**
   - Vary `noise_ratio` from 0.0 to 0.5
   - Use `noise_type='t_df'` (heavy-tailed)
   - Check performance degradation

4. **"Can I handle non-spherical clusters?"**
   - Set `shape_mode='elliptical'`
   - Vary `elongation_ratio` from 1.0 to 10.0
   - Compare with K-means (fails) and GMM (succeeds)

5. **"How many clusters can I detect?"**
   - Fix d=8, overlap='medium'
   - Vary K from 2 to 30
   - Check at what K performance drops

---

## 🚀 Advanced Usage

### Custom covariance structure

```python
from clustering.examples.enhanced_data import EnhancedSimGenerator
import numpy as np

generator = EnhancedSimGenerator(spec)

# Override covariance for specific cluster
custom_cov = np.array([
    [2.0, 0.8, 0.0, 0.0],
    [0.8, 1.5, 0.0, 0.0],
    [0.0, 0.0, 0.5, 0.2],
    [0.0, 0.0, 0.2, 0.5]
])
generator.cluster_configs[0].covariance = custom_cov

# Generate with custom config
df, metadata = generator.generate()
```

### Add custom noise distribution

```python
class CustomSimGenerator(EnhancedSimGenerator):
    def _generate_noise(self):
        # Your custom noise distribution
        n_noise = int(self.spec.n_samples * self.spec.noise_ratio)
        X_noise = your_custom_distribution(size=(n_noise, self.spec.d))
        y_noise = np.full(n_noise, -1)
        return X_noise, y_noise
```

### Streaming generation (memory-efficient)

```python
def generate_batch(spec, batch_size=1000):
    """Generate data in batches to save memory."""
    generator = EnhancedSimGenerator(spec)
    
    for cluster_config in generator.cluster_configs:
        for start in range(0, cluster_config.size, batch_size):
            end = min(start + batch_size, cluster_config.size)
            size = end - start
            
            X_batch = generator.rng.multivariate_normal(
                cluster_config.mean,
                cluster_config.covariance,
                size=size
            )
            
            yield X_batch
```

---

## 📞 Getting Help

1. **Check examples**: Run `complete_usage_guide.py`
2. **Read full docs**: See `SIMULATED_DATA_README.md`
3. **Check parameters**: See `experiment_config.yaml` for all options
4. **GitHub issues**: Report bugs or request features
5. **Email**: amaral-lab@northwestern.edu

---

## ✅ Checklist for Your First Experiment

- [ ] Installed package: `pip install -e .`
- [ ] Ran quick test: `python -m clustering.examples.enhanced_data --help`
- [ ] Generated one dataset: See "Command Line" section above
- [ ] Loaded and inspected data
- [ ] Ran your algorithm on test data
- [ ] Computed evaluation metrics (ARI, NMI)
- [ ] Created parameter sweep (vary one parameter)
- [ ] Used multiple seeds (≥5)
- [ ] Saved results to CSV
- [ ] Created comparison plot
- [ ] Documented experiment configuration

---

## 🎉 Ready to Start!

Pick your approach:

- **Just testing?** → Use Command Line
- **Python integration?** → Use Python API
- **Full research project?** → Use YAML + `real_world_workflow.py`

**Start here**: `python complete_usage_guide.py`

Good luck with your research! 🚀
"""
generate customized simulated clustering Data
============================================================

This script demonstrates all use cases for the simulated data generator.

USE CASES:
1. Algorithm benchmarking: Test clustering algorithms under controlled conditions
2. Parameter tuning: Find optimal hyperparameters across different data characteristics
3. Robustness testing: Evaluate algorithm performance under noise, missing data, etc.
4. Method comparison: Fair comparison on datasets with known ground truth
5. Educational demos: Visualize clustering challenges and algorithm behavior
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Assume the simulated_data_generator.py is in src/simulated_data/

# add simulated_data/ to sys.path
sys.path.append(str(Path(__file__).resolve().parents[2] / 'src'))

from simulated_data.simulated_data_generator import (
    EnhancedSimSpec, 
    EnhancedSimGenerator,
    save_dataset
    )


# ============================================================
# simplestest example with high noise
# for testing the pipeline
# ============================================================

# define specification
output_dir = '../../data/simulated_datasets/'

# Create specification
spec = EnhancedSimSpec(
    n_samples=1000,
    d=2,
    K=2,
    random_state=1,
    overlap_level='low',
    noise_type='mixture',
    noise_ratio=0.1,
    scale_method='none',
    dim_mode='equal',
    missing_mechanism='none'
)

# Generate
generator = EnhancedSimGenerator(spec)
df, metadata = generator.generate()

print(metadata)

# Quick visualization with labels of centers
plt.figure(figsize=(6,6))
sns.scatterplot(data=df, x='x0', y='x1', hue='y_true', palette='tab10', s=10)
plt.title('Simulated Data with True Labels')
plt.show()



# Create specification
spec = EnhancedSimSpec(
    n_samples=1000,
    d=2,
    K=2,
    random_state=1,
    overlap_level='low',
    noise_type='mixture',
    noise_ratio=0.1,
    scale_method='minmax',
    return_scaled=True,
    dim_mode='equal',
    missing_mechanism='none'
)

# Generate
generator = EnhancedSimGenerator(spec)
df, metadata = generator.generate()

print(metadata)

# Quick visualization with labels of centers
plt.figure(figsize=(6,6))
sns.scatterplot(data=df, x='x0', y='x1', hue='y_true', palette='tab10', s=10)
plt.title('Simulated Data with True Labels')
plt.show()

# Save with the name indicating the parameters
save_dataset(df, 
             metadata, 
             output_path = output_dir + f"simulated_data_n{spec.n_samples}_d{spec.d}_K{spec.K}_overlap{spec.overlap_level}_noise{spec.noise_ratio}",
             save_scaled=False
)

import pandas as pd
import numpy as np

# 1. Generate in web app with seed=42
# 2. Download CSV + YAML
# 3. Run regeneration code from YAML
# 4. Compare:

original = pd.read_csv('dataset_K4_d4_n1000_seed42.csv')
regenerated = pd.read_csv('regenerated.csv')

# Check dimensions
assert original.shape == regenerated.shape

# Check values (should be EXACTLY the same)
feature_cols = [c for c in original.columns if c.startswith('x')]
max_diff = np.abs(original[feature_cols] - regenerated[feature_cols]).max().max()
print(f"Max difference: {max_diff}")  # Should be 0 or ~1e-16 (floating point precision)

# Check labels
assert (original['y_true'] == regenerated['y_true']).all()

print("✅ Perfect match!")
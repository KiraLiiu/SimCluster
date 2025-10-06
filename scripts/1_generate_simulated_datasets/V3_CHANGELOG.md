# Version 3.0 Changelog

**Release Date**: October 2025  
**Status**: Production Ready  
**Priority**: 🔴 CRITICAL BUG FIX + New Features

---

## 🚨 CRITICAL BUG FIX

### Missing Data Now Works!

**Problem**: Missing data was generated but NEVER applied to the DataFrame. The bug was in the `generate()` method where `X_with_missing` was created but then ignored.

**Fixed**: Missing values are now correctly applied to the DataFrame.

```python
# Before (v2.0) - BUG!
X_with_missing = X_raw.copy()
X_with_missing[mask_missing] = np.nan
# ... but then used X_raw for DataFrame (no missing values!)

# After (v3.0) - FIXED!
X_with_missing = X_raw.copy()
X_with_missing[mask_missing] = np.nan
df = pd.DataFrame(X_with_missing, columns=feature_cols)  # ✅ Correct!
```

**Impact**: Anyone using `missing_mechanism != 'none'` was getting datasets with NO missing values despite the parameter being set.

---

## 🆕 New Features

### 1. Fine-Grained Cluster Size Control

**Feature**: `cluster_size_base` parameter

**Purpose**: Set a base size for all clusters instead of relying on `n_samples`

**Usage**:
```python
# Before: Hard to control individual cluster sizes
spec = EnhancedSimSpec(n_samples=1000, K=4)
# Result: ~250 per cluster, but depends on noise_ratio

# After: Precise control
spec = EnhancedSimSpec(
    cluster_size_base=300,  # Each cluster has 300 samples
    K=4,
    noise_ratio=0.1,
    noise_mode='add'
)
# Result: EXACTLY 300 per cluster + 133 noise = 1333 total
```

**Benefits**:
- Precise control over cluster sizes
- Independent of `n_samples`
- Better for controlled experiments

---

### 2. Flexible Overlap Control (Percentage)

**Feature**: `overlap_level` now accepts float (0.0-1.0) OR string

**Purpose**: Fine-grained control over cluster separation

**Usage**:
```python
# Old way (still works)
spec = EnhancedSimSpec(overlap_level='low')    # predefined
spec = EnhancedSimSpec(overlap_level='medium')
spec = EnhancedSimSpec(overlap_level='high')

# New way (precise control)
spec = EnhancedSimSpec(overlap_level=0.0)   # Maximum overlap
spec = EnhancedSimSpec(overlap_level=0.3)   # 30% overlap
spec = EnhancedSimSpec(overlap_level=0.5)   # 50% overlap
spec = EnhancedSimSpec(overlap_level=1.0)   # No overlap
```

**Interpretation**:
- `0.0` = clusters very close (high overlap)
- `0.5` = moderate separation
- `1.0` = clusters far apart (no overlap)

**Conversion**:
- Old: `'low'` ≈ New: `0.8-1.0` (low overlap = high separation)
- Old: `'medium'` ≈ New: `0.4-0.6`
- Old: `'high'` ≈ New: `0.0-0.3` (high overlap = low separation)

---

### 3. Pair-Specific Overlap

**Feature**: `overlap_pairs` parameter

**Purpose**: Make specific cluster pairs overlap while keeping others separated

**Usage**:
```python
# Create 4 clusters where only 0-1 and 2-3 overlap
spec = EnhancedSimSpec(
    K=4,
    overlap_level=0.9,  # Generally separated
    overlap_pairs=[(0, 1), (2, 3)]  # But these pairs overlap!
)
```

**Use Cases**:
- Test algorithms on hierarchical structures
- Create realistic scenarios (e.g., overlapping diseases vs distinct ones)
- Study specific cluster interaction patterns

---

## 📋 Complete Example: All New Features

```python
from src.simulated_data.simulated_data_generator import EnhancedSimSpec, EnhancedSimGenerator

# Using all v3.0 features
spec = EnhancedSimSpec(
    # Basic
    d=5,
    K=4,
    random_state=42,
    
    # NEW: Precise cluster size
    cluster_size_base=400,  # Each cluster has exactly 400 samples
    
    # NEW: Percentage overlap
    overlap_level=0.25,  # 25% overlap (mostly separated)
    
    # NEW: Specific pairs overlap
    overlap_pairs=[(0, 1)],  # Only clusters 0-1 overlap
    
    # FIXED: Missing data now works!
    missing_mechanism='MCAR',
    missing_rate=0.15,
    
    # Existing features
    noise_ratio=0.1,
    noise_mode='add',
    shape_mode='elliptical',
    scale_method='zscore'
)

generator = EnhancedSimGenerator(spec)
df, metadata = generator.generate()

# Verify results
print(f"Total samples: {len(df)}")
print(f"Cluster samples: {(df['y_true'] >= 0).sum()}")  # 1600
print(f"Noise samples: {(df['y_true'] == -1).sum()}")    # ~178
print(f"Missing values: {df.isna().sum().sum()}")        # NOW WORKS!

# Check cluster sizes
sizes = df[df['y_true'] >= 0]['y_true'].value_counts().sort_index()
print(f"Cluster sizes: {sizes.values}")  # [400, 400, 400, 400]
```

---

## 🔄 Migration from v2.0

### What Breaks?

**Nothing!** v3.0 is fully backward compatible.

### What's Fixed?

**Missing data**: If you were using `missing_mechanism != 'none'`, you now get actual missing values.

### What's New?

Three optional parameters:
- `cluster_size_base` (optional, int)
- `overlap_level` (now accepts float 0.0-1.0)
- `overlap_pairs` (optional, list of tuples)

### Should You Update?

**YES if**:
- You use missing data (critical fix!)
- You want precise cluster size control
- You want fine-grained overlap control

**No rush if**:
- You don't use missing data
- Current overlap levels work for you
- You're happy with current cluster size behavior

---

## 🧪 Testing

Run the test suite to verify everything works:

```bash
python test_v3_features.py
```

Expected output:
```
✅ TEST 1: Missing Data Bug Fix (CRITICAL) - PASS
✅ TEST 2: Missing Data + Scaling - PASS
✅ TEST 3: Cluster Size Base Parameter - PASS
✅ TEST 4: Overlap Percentage Control - PASS
✅ TEST 5: Pair-Specific Overlap - PASS
✅ TEST 6: Integration Test - PASS

🎉 ALL TESTS PASSED! 🎉
```

---

## 📊 Comparison Table

| Feature | v2.0 | v3.0 |
|---------|------|------|
| **Missing Data** | ❌ Broken (never applied) | ✅ Fixed |
| **Cluster Size Control** | Via `n_samples` only | ➕ `cluster_size_base` |
| **Overlap Control** | 3 levels (str) | ➕ Percentage (float) |
| **Pair-Specific Overlap** | ❌ Not available | ✅ `overlap_pairs` |
| **Backward Compatible** | N/A | ✅ 100% |

---

## 🎯 Use Case Examples

### Research Scenario 1: Missing Data Study

```python
# Now works correctly!
for rate in [0.1, 0.2, 0.3]:
    spec = EnhancedSimSpec(
        missing_mechanism='MCAR',
        missing_rate=rate  # Actually creates missing values!
    )
```

### Research Scenario 2: Controlled Cluster Sizes

```python
# Ensure each cluster has exactly 200 samples
spec = EnhancedSimSpec(
    cluster_size_base=200,
    K=5,
    noise_mode='add'  # Noise added on top
)
# Result: 1000 cluster samples + noise
```

### Research Scenario 3: Gradual Overlap Study

```python
# Fine-grained overlap control
for overlap in np.linspace(0, 1, 11):  # 0%, 10%, ..., 100%
    spec = EnhancedSimSpec(
        overlap_level=overlap,
        K=3
    )
```

### Research Scenario 4: Hierarchical Structure

```python
# Clusters 0-1 close, 2-3 close, but these groups far apart
spec = EnhancedSimSpec(
    K=4,
    overlap_level=0.8,  # Generally separated
    overlap_pairs=[(0, 1), (2, 3)]  # Local overlaps
)
```

---

## 🐛 Known Issues (Fixed)

1. ✅ **Missing data not applied** → FIXED in v3.0
2. ✅ **No fine control over cluster sizes** → Added `cluster_size_base`
3. ✅ **Overlap only 3 levels** → Now accepts 0.0-1.0
4. ✅ **Can't make specific pairs overlap** → Added `overlap_pairs`

---

## 📝 Updated Documentation

See the updated README for:
- Complete parameter reference
- Usage examples with new features
- Best practices for v3.0

---

## 💡 Tips for v3.0

1. **Always test missing data**: Run a quick check to verify missing values appear
   ```python
   assert df.isna().any().any(), "No missing values!"
   ```

2. **Use `cluster_size_base` for precise control**: Better than adjusting `n_samples`

3. **Start with percentage overlap**: More intuitive than 'low/medium/high'

4. **Combine features**: All new features work together seamlessly

---

## 🎓 Learning Resources

- **Test script**: `test_v3_features.py` - Demonstrates all features
- **Examples**: See artifact for usage patterns
- **README**: Updated with v3.0 features

---

**Questions?** See the test script for working examples of every feature!

**Version**: 3.0  
**Last Updated**: October 2025  
**Status**: ✅ Production Ready
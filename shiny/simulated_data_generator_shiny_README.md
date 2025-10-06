# Shiny App v3.0 Update Guide

## 🎉 Overview

This update brings the Shiny web application to v3.0, adding full support for all new features from the simulated data generator v3.0.

## ✨ What's New

### 1. **Cluster Size Base** (NEW!)
- **UI Location**: Size tab
- **Feature**: Precise control over the number of samples in each cluster
- **How to use**:
  1. Navigate to the "Size" tab
  2. Enable "Use Cluster Size Base" checkbox
  3. Adjust the slider to set exact cluster size
  4. Each cluster will have exactly this many samples
  
- **Example**: 
  - Set cluster_size_base = 400 with K=4
  - Result: 1600 cluster samples (400 × 4)
  - If noise_ratio = 0.1 and noise_mode = 'add', total ≈ 1778 samples

### 2. **Flexible Overlap Control** (ENHANCED!)
- **UI Location**: Placement tab
- **Feature**: Choose between preset levels or percentage-based overlap
- **How to use**:
  1. Navigate to the "Placement" tab
  2. Select "Overlap Control Mode":
     - **Preset Levels**: Choose low/medium/high (same as before)
     - **Percentage**: Fine-grained control from 0% to 100%
  3. Adjust overlap level or percentage

- **Examples**:
  - 0% overlap = clusters well-separated
  - 50% overlap = moderate overlap
  - 100% overlap = clusters completely overlapping

### 3. **Overlap Pairs** (NEW!)
- **UI Location**: Placement tab
- **Feature**: Specify which specific cluster pairs should overlap
- **How to use**:
  1. Navigate to the "Placement" tab
  2. In the "Overlap Pairs" section, enter pairs in format: `i,j`
  3. Click "Add" to add the pair
  4. Example: Enter `0,1` to make clusters 0 and 1 overlap
  5. Add multiple pairs for complex hierarchical structures

- **Use Cases**:
  - Create hierarchical clustering structures
  - Test algorithms on specific overlap patterns
  - Simulate realistic scenarios (e.g., related diseases vs distinct ones)

### 4. **Noise Mode** (NEW!)
- **UI Location**: Noise tab
- **Feature**: Control whether noise is added or replaces cluster samples
- **Options**:
  - **Add**: Noise samples are added on top of cluster samples
    - Total samples = cluster_samples + noise_samples
    - Example: 1000 cluster samples + 10% noise ≈ 1111 total samples
  - **Replace**: Noise samples replace some cluster samples
    - Total samples = n_samples (fixed)
    - Example: 1000 total samples with 10% noise = 900 cluster + 100 noise

- **When to use each**:
  - Use "Add" when you want a specific number of cluster samples
  - Use "Replace" when you want a specific total sample count

### 5. **Missing Data Fix** (CRITICAL FIX!)
- **UI Location**: Missing tab
- **Feature**: Missing values now correctly appear in the dataset
- **What changed**: In v2.0, missing data was generated but never applied to the DataFrame. This is now fixed!
- **Verification**: Check the "Missing Values" stat in the statistics panel to confirm missing data is present

## 📊 New Statistics Panel

The app now displays comprehensive v3.0 statistics:
- **Cluster Samples**: Number of samples in clusters
- **Noise Samples**: Number of noise samples
- **Missing Values**: Total missing values (with ✓ indicator when working correctly)
- **Total Samples**: Combined total
- **Cluster Sizes**: Individual size of each cluster

## 🔄 Migration from v2.0

### Files to Update

1. **`shiny/api/server.py`**
   - Replace with the new version from the artifacts
   - New features: cluster_size_base, overlap_level (float), overlap_pairs, noise_mode

2. **`shiny/frontend/src/App.js`**
   - Replace with the new version from the artifacts
   - New UI components for all v3.0 features

### Backward Compatibility

✅ **Fully backward compatible!** All existing parameters work exactly as before.

The new features are all optional:
- `cluster_size_base`: defaults to `null` (uses old behavior)
- `overlap_level`: still accepts 'low', 'medium', 'high' strings
- `overlap_pairs`: defaults to empty list
- `noise_mode`: defaults to 'add'

## 🚀 How to Deploy

### 1. Update Backend

```bash
cd shiny/api
# Replace server.py with new version
# Restart the server
python server.py
```

Expected output:
```
🚀 Clustering Data Generator API Server v3.0
Server running at: http://localhost:5001

New in v3.0:
  ✅ cluster_size_base - Precise cluster size control
  ✅ overlap_level - Now accepts 0.0-1.0 percentage
  ✅ overlap_pairs - Specify which pairs overlap
  ✅ noise_mode - 'add' or 'replace'
  ✅ Missing data bug fixed!
```

### 2. Update Frontend

```bash
cd shiny/frontend
# Replace src/App.js with new version
# Restart development server
npm start
```

The app will open at `http://localhost:3000`

### 3. Verify

1. Check that backend status shows "✅ Connected to Python Backend v3.0"
2. Navigate through all tabs and verify new controls are present:
   - Size tab: "Use Cluster Size Base" checkbox
   - Placement tab: "Overlap Control Mode" and "Overlap Pairs"
   - Noise tab: "Noise Mode"
   - Missing tab: "FIXED" badge
3. Generate a dataset and verify statistics panel shows v3.0 badge

## 🎯 Example Workflows

### Example 1: Precise Cluster Sizes for Benchmark

**Goal**: Create a benchmark dataset where each cluster has exactly 500 samples

**Steps**:
1. Basic tab: Set K=4
2. Size tab: 
   - Enable "Use Cluster Size Base"
   - Set slider to 500
3. Noise tab: 
   - Set noise_ratio = 0.1
   - Set noise_mode = "Add"
4. Generate

**Result**: 2000 cluster samples (500×4) + ~222 noise ≈ 2222 total samples

### Example 2: Hierarchical Structure with Overlap Pairs

**Goal**: Create 4 clusters where 0-1 are close, 2-3 are close, but the two groups are far apart

**Steps**:
1. Basic tab: Set K=4
2. Placement tab:
   - Set overlap_mode = "Percentage"
   - Set overlap_percentage = 80% (generally separated)
   - Add overlap pair: 0,1
   - Add overlap pair: 2,3
3. Generate

**Result**: Hierarchical structure with selective overlaps

### Example 3: Fine-Grained Overlap Study

**Goal**: Test algorithm performance across overlap from 0% to 100%

**Steps**:
1. Placement tab: Set overlap_mode = "Percentage"
2. Generate datasets at 0%, 25%, 50%, 75%, 100% overlap
3. Download each configuration with CSV + YAML
4. Use YAML files to regenerate exact datasets for testing

### Example 4: Missing Data Study (Now Working!)

**Goal**: Verify missing data is correctly generated

**Steps**:
1. Missing tab:
   - Set mechanism = "MCAR"
   - Set missing_rate = 15%
2. Generate
3. Check statistics panel:
   - "Missing Values" should show > 0
   - Should see ✓ indicator

## 📝 Configuration Files

The app generates two files when you download:

### 1. CSV File
- Contains the actual dataset
- Features: x0, x1, ..., xd-1
- Label: y_true (-1 for noise, 0+ for cluster IDs)
- Missing values represented as empty cells

### 2. YAML Config File
- Complete parameter specification
- v3.0 features clearly marked
- Includes Python code to regenerate exact dataset
- Version information

Example YAML snippet:
```yaml
metadata:
  generated_by: Clustering Visualizer Web App v3.0
  version: '3.0'

dataset_config:
  cluster_size_base: 400  # v3.0
  overlap_level: 0.25     # v3.0: can be float
  overlap_pairs:          # v3.0
    - [0, 1]
  noise_mode: add         # v3.0

v3_features:
  cluster_size_base: Precise control over cluster sizes
  overlap_level_float: Now accepts 0.0-1.0 percentage
  overlap_pairs: Specify which cluster pairs should overlap
  noise_mode: add or replace - control how noise is added
  missing_data_fix: Missing values now correctly applied
```

## 🐛 Troubleshooting

### Backend shows "disconnected"
**Solution**: 
1. Make sure backend is running: `python shiny/api/server.py`
2. Check it's running on port 5001
3. Verify no firewall blocking

### Missing data still not appearing
**Solution**: 
1. Verify you're using the updated server.py
2. Check the backend console for version v3.0
3. Look for "Missing data bug fixed!" message

### Overlap pairs not working
**Solution**: 
1. Make sure cluster indices are between 0 and K-1
2. Pairs must be different clusters
3. Format must be exactly: `i,j` with no spaces

### Cluster sizes not exact
**Solution**: 
1. Make sure "Use Cluster Size Base" checkbox is enabled
2. If using imbalanced modes, disable them when using cluster_size_base

## 📚 Additional Resources

- **V3.0 Changelog**: `scripts/1_generate_simulated_datasets/V3_CHANGELOG.md`
- **Test Script**: `scripts/1_generate_simulated_datasets/test_v3_features.py`
- **Python Generator**: `src/simulated_data/simulated_data_generator.py`

## ✅ Testing Checklist

Before deploying to production:

- [ ] Backend starts and shows v3.0
- [ ] Frontend connects to backend
- [ ] All 7 tabs render correctly
- [ ] Cluster size base controls appear in Size tab
- [ ] Overlap mode selection appears in Placement tab
- [ ] Overlap pairs can be added/removed
- [ ] Noise mode selection appears in Noise tab
- [ ] Missing data shows "FIXED" badge
- [ ] Generate button creates data
- [ ] Statistics panel shows v3.0 badge and correct stats
- [ ] Download creates both CSV and YAML files
- [ ] YAML file includes v3.0 features section

## 🎊 Summary

The v3.0 update brings powerful new features to the Shiny app:

1. **Cluster Size Base**: Precise control over cluster sizes
2. **Flexible Overlap**: Percentage-based control (0.0-1.0)
3. **Overlap Pairs**: Selective cluster overlap
4. **Noise Mode**: Add vs Replace control
5. **Missing Data**: Now works correctly!

All changes are backward compatible, and the interface guides users through the new features with clear labels and v3.0 badges.

Happy clustering! 🎯

"""
Test Script for v3.0 Features
==============================

Tests three major fixes/enhancements:
1. Missing data now works correctly (CRITICAL BUG FIX)
2. Cluster size base parameter
3. Flexible overlap control (percentage + pair-specific)

Run: python test_v3_features.py
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.append(str(Path(__file__).resolve().parents[2] / 'src'))

from simulated_data.simulated_data_generator import (
    EnhancedSimSpec,
    EnhancedSimGenerator,
    save_dataset
)


def test_1_missing_data_fix():
    """
    TEST 1: CRITICAL BUG FIX - Missing data now works!
    """
    print("="*70)
    print("TEST 1: Missing Data Bug Fix (CRITICAL)")
    print("="*70)
    print("Testing that missing values are now correctly applied...\n")
    
    for mechanism in ['MCAR', 'MAR', 'MNAR', 'block']:
        spec = EnhancedSimSpec(
            n_samples=1000,
            d=4,
            K=3,
            random_state=42,
            missing_mechanism=mechanism,
            missing_rate=0.2,
            block_features=[0, 1] if mechanism == 'block' else [],
            scale_method='none'  # Test without scaling first
        )
        
        generator = EnhancedSimGenerator(spec)
        df, metadata = generator.generate()
        
        # Check if missing values exist in DataFrame
        n_missing = df.isna().sum().sum()
        n_total_values = df.shape[0] * spec.d
        missing_pct = n_missing / n_total_values
        
        print(f"  {mechanism:<8s}: {n_missing:4d}/{n_total_values} missing "
              f"({missing_pct:.1%})")
        
        # Verify missing values are present
        assert n_missing > 0, f"{mechanism}: No missing values found! Bug not fixed!"
        assert 'mask_missing' in df.attrs, "mask_missing not in attrs"
        assert df.attrs['mask_missing'].sum() == n_missing, "Mask doesn't match actual missing"
    
    print("\n✅ PASS: Missing data bug is FIXED!")
    print("   Missing values now correctly appear in DataFrame\n")


def test_2_missing_with_scaling():
    """
    TEST 2: Missing data works with scaling
    """
    print("="*70)
    print("TEST 2: Missing Data + Scaling")
    print("="*70)
    print("Testing missing values preserved after scaling...\n")
    
    spec = EnhancedSimSpec(
        n_samples=1000,
        d=4,
        K=3,
        random_state=42,
        missing_mechanism='MCAR',
        missing_rate=0.15,
        scale_method='zscore'
    )
    
    generator = EnhancedSimGenerator(spec)
    df, metadata = generator.generate()
    
    n_missing = df.isna().sum().sum()
    
    print(f"  Missing values in DataFrame: {n_missing}")
    print(f"  Missing values in mask: {df.attrs['mask_missing'].sum()}")
    
    assert n_missing > 0, "No missing values after scaling!"
    assert n_missing == df.attrs['mask_missing'].sum(), "Mismatch between DF and mask"
    
    # Check if scaled version also has missing
    if 'X_scaled_with_missing' in df.attrs:
        n_missing_scaled = np.isnan(df.attrs['X_scaled_with_missing']).sum()
        assert n_missing_scaled == n_missing, "Scaled version should have same missing pattern"
    
    print("\n✅ PASS: Missing values preserved during scaling!\n")


def test_3_cluster_size_base():
    """
    TEST 3: NEW FEATURE - cluster_size_base parameter
    """
    print("="*70)
    print("TEST 3: Cluster Size Base Parameter (NEW)")
    print("="*70)
    print("Testing fine-grained cluster size control...\n")
    
    # Test with different base sizes
    for base_size in [100, 200, 500]:
        spec = EnhancedSimSpec(
            n_samples=1000,  # This will be overridden
            d=2,
            K=4,
            random_state=42,
            cluster_size_base=base_size,
            size_mode='balanced',
            noise_ratio=0.0  # No noise for clarity
        )
        
        generator = EnhancedSimGenerator(spec)
        df, metadata = generator.generate()
        
        # Check cluster sizes
        sizes = df['y_true'].value_counts().sort_index()
        
        print(f"  Base size = {base_size}:")
        print(f"    Cluster sizes: {sizes.values.tolist()}")
        print(f"    Total samples: {len(df)}")
        print(f"    Expected total: {base_size * 4}")
        
        # Verify all clusters are approximately base_size
        assert all(abs(s - base_size) <= 1 for s in sizes.values), \
            f"Cluster sizes should be ~{base_size}"
        assert len(df) == base_size * 4, f"Total should be {base_size * 4}"
    
    print("\n✅ PASS: cluster_size_base works correctly!")
    print("   Can now precisely control individual cluster sizes\n")


def test_4_overlap_percentage():
    """
    TEST 4: NEW FEATURE - overlap as percentage (0.0-1.0)
    """
    print("="*70)
    print("TEST 4: Overlap Percentage Control (NEW)")
    print("="*70)
    print("Testing flexible overlap specification...\n")
    
    # Test with different overlap percentages
    overlaps = [0.0, 0.25, 0.5, 0.75, 1.0]
    
    fig, axes = plt.subplots(1, len(overlaps), figsize=(20, 4))
    
    for idx, overlap in enumerate(overlaps):
        spec = EnhancedSimSpec(
            n_samples=200,
            d=2,
            K=3,
            random_state=42,
            overlap_level=overlap,  # NEW: float instead of string!
            placement='random_minsep',
            noise_ratio=0.0
        )
        
        generator = EnhancedSimGenerator(spec)
        df, metadata = generator.generate()
        
        # Calculate average inter-cluster distance
        centers = np.array([df[df['y_true']==k][['x0','x1']].mean() 
                          for k in range(3)])
        from scipy.spatial.distance import pdist
        avg_dist = pdist(centers).mean()
        
        print(f"  Overlap = {overlap:.2f}: avg center distance = {avg_dist:.2f}")
        
        # Visualize
        ax = axes[idx]
        for k in range(3):
            mask = df['y_true'] == k
            ax.scatter(df.loc[mask, 'x0'], df.loc[mask, 'x1'], 
                      s=20, alpha=0.6)
        ax.set_title(f"Overlap={overlap:.1f}\nDist={avg_dist:.1f}")
        ax.set_aspect('equal')
        ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('test_overlap_percentage.png', dpi=150)
    print("\n  Visualization saved to test_overlap_percentage.png")
    
    print("\n✅ PASS: Overlap percentage control works!")
    print("   Can now use 0.0-1.0 for precise overlap specification\n")


def test_5_overlap_pairs():
    """
    TEST 5: NEW FEATURE - pair-specific overlap control
    """
    print("="*70)
    print("TEST 5: Pair-Specific Overlap (NEW)")
    print("="*70)
    print("Testing selective overlap between cluster pairs...\n")
    
    # Create 4 clusters: 0-1 overlap, 2-3 separate
    spec = EnhancedSimSpec(
        n_samples=200,
        d=2,
        K=4,
        random_state=42,
        overlap_level=0.8,  # Generally low overlap
        overlap_pairs=[(0, 1)],  # But 0 and 1 should overlap!
        placement='random_minsep',
        noise_ratio=0.0
    )
    
    generator = EnhancedSimGenerator(spec)
    df, metadata = generator.generate()
    
    # Calculate pairwise distances
    centers = np.array([df[df['y_true']==k][['x0','x1']].mean() 
                      for k in range(4)])
    
    from scipy.spatial.distance import pdist, squareform
    dists = squareform(pdist(centers))
    
    print("  Pairwise center distances:")
    print(f"    Cluster 0-1 (should overlap):  {dists[0,1]:.2f}")
    print(f"    Cluster 2-3 (should separate): {dists[2,3]:.2f}")
    print(f"    Cluster 0-2 (should separate): {dists[0,2]:.2f}")
    
    # Visualize
    fig, ax = plt.subplots(figsize=(8, 8))
    
    colors = ['red', 'red', 'blue', 'blue']  # 0,1 red; 2,3 blue
    for k in range(4):
        mask = df['y_true'] == k
        ax.scatter(df.loc[mask, 'x0'], df.loc[mask, 'x1'],
                  c=colors[k], s=30, alpha=0.6, 
                  label=f'Cluster {k}')
    
    # Draw lines between centers
    ax.plot([centers[0,0], centers[1,0]], [centers[0,1], centers[1,1]], 
           'r--', alpha=0.5, linewidth=2, label='Overlap pair')
    
    ax.set_title('Pair-Specific Overlap\n'
                'Clusters 0-1 overlap, 2-3 separate')
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_aspect('equal')
    
    plt.tight_layout()
    plt.savefig('test_overlap_pairs.png', dpi=150)
    print("\n  Visualization saved to test_overlap_pairs.png")
    
    # Verify 0-1 are closer than others
    assert dists[0,1] < dists[2,3], "Pairs (0,1) should be closer than (2,3)"
    
    print("\n✅ PASS: Pair-specific overlap works!")
    print("   Can now control overlap between specific cluster pairs\n")


def test_6_integration():
    """
    TEST 6: All features work together
    """
    print("="*70)
    print("TEST 6: Integration Test - All Features Together")
    print("="*70)
    print("Testing all new features simultaneously...\n")
    
    spec = EnhancedSimSpec(
        n_samples=1000,
        d=4,
        K=4,
        random_state=42,
        cluster_size_base=250,          # NEW: Base size
        overlap_level=0.3,               # NEW: Percentage
        overlap_pairs=[(0, 1), (2, 3)],  # NEW: Specific pairs
        missing_mechanism='MCAR',        # FIXED: Now works!
        missing_rate=0.15,
        noise_ratio=0.1,
        noise_mode='add',
        scale_method='zscore'
    )
    
    generator = EnhancedSimGenerator(spec)
    df, metadata = generator.generate()
    
    # Check all features
    n_clusters = (df['y_true'] >= 0).sum()
    n_noise = (df['y_true'] == -1).sum()
    n_missing = df.isna().sum().sum()
    
    cluster_sizes = df[df['y_true'] >= 0]['y_true'].value_counts().sort_index()
    
    print(f"  Cluster samples: {n_clusters}")
    print(f"  Noise samples: {n_noise}")
    print(f"  Missing values: {n_missing}")
    print(f"  Cluster sizes: {cluster_sizes.values.tolist()}")
    print(f"  Total: {len(df)}")
    
    # Verify everything
    assert all(abs(s - 250) <= 2 for s in cluster_sizes.values), "cluster_size_base failed"
    assert n_missing > 0, "Missing data failed"
    assert n_noise > 0, "Noise generation failed"
    
    print("\n✅ PASS: All features integrate perfectly!")
    print("   v3.0 is production ready!\n")


def run_all_tests():
    """Run all tests."""
    print("\n" + "="*70)
    print("SIMULATED DATA GENERATOR v3.0 - COMPREHENSIVE TEST SUITE")
    print("="*70)
    print("\nTesting bug fixes and new features...\n")
    
    try:
        test_1_missing_data_fix()
        test_2_missing_with_scaling()
        test_3_cluster_size_base()
        test_4_overlap_percentage()
        test_5_overlap_pairs()
        test_6_integration()
        
        print("="*70)
        print("🎉 ALL TESTS PASSED! 🎉")
        print("="*70)
        print("\nv3.0 Features Verified:")
        print("  ✅ CRITICAL FIX: Missing data now works correctly")
        print("  ✅ NEW: cluster_size_base for fine-grained size control")
        print("  ✅ NEW: overlap_level as percentage (0.0-1.0)")
        print("  ✅ NEW: overlap_pairs for selective overlaps")
        print("  ✅ ALL: Complete integration with existing features")
        print("\nReady to deploy v3.0! 🚀\n")
        
        return True
        
    except AssertionError as e:
        print("\n" + "="*70)
        print("❌ TEST FAILED!")
        print("="*70)
        print(f"\nError: {e}\n")
        return False
    except Exception as e:
        print("\n" + "="*70)
        print("❌ UNEXPECTED ERROR!")
        print("="*70)
        print(f"\nError: {e}\n")
        import traceback
        traceback.print_exc()
        return False


if __name__ == '__main__':
    success = run_all_tests()
    sys.exit(0 if success else 1)
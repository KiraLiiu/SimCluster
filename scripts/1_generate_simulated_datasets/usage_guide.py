"""
Complete Usage Guide for Simulated Clustering Data Generator
=============================================================

Last Updated: October 2025 (v2.0)

This script demonstrates all use cases for the simulated data generator,
including the new noise_mode parameter.

USE CASES:
1. Quick Testing: Verify your algorithm works
2. Noise Mode Comparison: Understand 'replace' vs 'add'
3. Dimensionality Study: Test curse of dimensionality
4. Cluster Imbalance: Robustness to size variations
5. Overlap Study: Performance at different separabilities
6. Noise Robustness: Algorithm resilience to background noise
7. Missing Data: Handling incomplete observations
8. Shape Assumptions: Spherical vs elliptical clusters
9. Full Benchmark: Complete evaluation suite

Run individual examples:
    python usage_guide.py --example 1
    
Run all examples:
    python usage_guide.py --all
"""

import sys
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List

# Add path
sys.path.append(str(Path(__file__).resolve().parents[2] / 'src'))

from simulated_data.simulated_data_generator import (
    EnhancedSimSpec, 
    EnhancedSimGenerator,
    save_dataset
)

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# Output directory
OUTPUT_DIR = Path('experiments/simulated_data_examples')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# EXAMPLE 1: Quick Test Dataset
# =============================================================================

def example_1_quick_test():
    """Generate a single dataset for quick algorithm testing."""
    print("\n" + "="*70)
    print("EXAMPLE 1: Quick Test Dataset")
    print("="*70)
    print("Purpose: Generate simple well-separated data to verify algorithm works\n")
    
    spec = EnhancedSimSpec(
        n_samples=500,
        d=2,
        K=3,
        random_state=42,
        overlap_level='low',  # Easy to separate
        noise_ratio=0.05,
        noise_mode='add',     # Keep cluster structure constant
        shape_mode='spherical'
    )
    
    generator = EnhancedSimGenerator(spec)
    df, metadata = generator.generate()
    
    # Save
    save_dataset(df, metadata, OUTPUT_DIR / 'example1_quick_test')
    
    # Visualize
    fig, ax = plt.subplots(figsize=(8, 6))
    
    for k in range(spec.K):
        mask = df['y_true'] == k
        ax.scatter(df.loc[mask, 'x0'], df.loc[mask, 'x1'],
                  s=50, alpha=0.6, label=f'Cluster {k}')
    
    noise_mask = df['y_true'] == -1
    if noise_mask.sum() > 0:
        ax.scatter(df.loc[noise_mask, 'x0'], df.loc[noise_mask, 'x1'],
                  s=20, alpha=0.3, c='gray', marker='x', label='Noise')
    
    ax.set_title('Example 1: Simple Test Dataset\n'
                'Low Overlap, Few Noise Points')
    ax.set_xlabel('Feature 0')
    ax.set_ylabel('Feature 1')
    ax.legend()
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'plots' / 'example1_quick_test.png', dpi=150)
    plt.close()
    
    n_cluster = (df['y_true'] >= 0).sum()
    n_noise = (df['y_true'] == -1).sum()
    print(f"Generated: {n_cluster} cluster samples + {n_noise} noise = {len(df)} total")
    print(f"Output: {OUTPUT_DIR / 'example1_quick_test.csv'}")
    print("\nNext: Run your clustering algorithm on this data!")


# =============================================================================
# EXAMPLE 2: Noise Mode Comparison (NEW!)
# =============================================================================

def example_2_noise_mode_comparison():
    """Compare 'replace' vs 'add' noise modes."""
    print("\n" + "="*70)
    print("EXAMPLE 2: Noise Mode Comparison (NEW FEATURE)")
    print("="*70)
    print("Purpose: Understand the difference between 'replace' and 'add' modes\n")
    
    noise_levels = [0.0, 0.1, 0.2, 0.3]
    modes = ['replace', 'add']
    
    fig, axes = plt.subplots(len(noise_levels), 2, figsize=(14, 16))
    
    results = []
    
    for row_idx, noise_ratio in enumerate(noise_levels):
        for col_idx, mode in enumerate(modes):
            spec = EnhancedSimSpec(
                n_samples=1000,
                d=2,
                K=3,
                random_state=42,
                overlap_level='medium',
                noise_ratio=noise_ratio,
                noise_mode=mode,
                shape_mode='spherical'
            )
            
            generator = EnhancedSimGenerator(spec)
            df, metadata = generator.generate()
            
            # Count samples
            n_cluster = (df['y_true'] >= 0).sum()
            n_noise = (df['y_true'] == -1).sum()
            n_total = len(df)
            
            results.append({
                'noise_ratio': noise_ratio,
                'mode': mode,
                'n_cluster': n_cluster,
                'n_noise': n_noise,
                'n_total': n_total
            })
            
            # Plot
            ax = axes[row_idx, col_idx]
            
            for k in range(spec.K):
                mask = df['y_true'] == k
                ax.scatter(df.loc[mask, 'x0'], df.loc[mask, 'x1'],
                          s=20, alpha=0.6)
            
            if n_noise > 0:
                noise_mask = df['y_true'] == -1
                ax.scatter(df.loc[noise_mask, 'x0'], df.loc[noise_mask, 'x1'],
                          s=10, alpha=0.3, c='gray', marker='x')
            
            ax.set_title(f"noise_ratio={noise_ratio}, mode='{mode}'\n"
                        f"Cluster: {n_cluster}, Noise: {n_noise}, Total: {n_total}",
                        fontsize=10)
            ax.set_xlabel('x0')
            ax.set_ylabel('x1')
            ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'plots' / 'example2_noise_mode_comparison.png', dpi=150)
    plt.close()
    
    # Print summary table
    print("\nSummary Table:")
    print(f"{'Noise Ratio':<12} {'Mode':<10} {'Cluster':<10} {'Noise':<10} {'Total':<10}")
    print("-" * 60)
    for r in results:
        print(f"{r['noise_ratio']:<12.1f} {r['mode']:<10} "
              f"{r['n_cluster']:<10} {r['n_noise']:<10} {r['n_total']:<10}")
    
    print("\nKey Insights:")
    print("  • 'replace' mode: Total samples = 1000 (fixed)")
    print("  • 'add' mode: Cluster samples = 1000, total varies")
    print("  • Use 'add' when you want to keep cluster structure constant!")


# =============================================================================
# EXAMPLE 3: Dimensionality Study
# =============================================================================

def example_3_dimensionality_study():
    """Test algorithm performance vs dimensionality (curse of dimensionality)."""
    print("\n" + "="*70)
    print("EXAMPLE 3: Dimensionality Study")
    print("="*70)
    print("Purpose: Observe curse of dimensionality effect\n")
    
    dimensions = [2, 4, 8, 16, 32]
    results = []
    
    for d in dimensions:
        spec = EnhancedSimSpec(
            n_samples=1000,
            d=d,
            K=5,
            random_state=42,
            dim_mode='pca_like',
            pca_decay_rate=0.7,
            overlap_level='medium',
            noise_ratio=0.1,
            noise_mode='add'
        )
        
        generator = EnhancedSimGenerator(spec)
        df, metadata = generator.generate()
        
        # Save
        save_dataset(df, metadata, OUTPUT_DIR / f'example3_dim_d{d}')
        
        # Calculate some statistics
        X = df[[f'x{i}' for i in range(d)]].values
        y_true = df['y_true'].values
        
        # Filter noise
        mask = y_true >= 0
        X_clean = X[mask]
        
        # Average distance to nearest neighbor (increases with d)
        from sklearn.neighbors import NearestNeighbors
        nn = NearestNeighbors(n_neighbors=2)
        nn.fit(X_clean)
        distances, _ = nn.kneighbors(X_clean)
        avg_nn_dist = distances[:, 1].mean()
        
        results.append({
            'd': d,
            'avg_nn_dist': avg_nn_dist,
            'n_samples': len(df)
        })
        
        print(f"  d={d:2d}: avg NN distance = {avg_nn_dist:.3f}")
    
    # Visualize
    fig, ax = plt.subplots(figsize=(10, 6))
    
    dims = [r['d'] for r in results]
    dists = [r['avg_nn_dist'] for r in results]
    
    ax.plot(dims, dists, 'o-', linewidth=2, markersize=8)
    ax.set_xlabel('Dimensionality (d)', fontsize=12)
    ax.set_ylabel('Average Nearest Neighbor Distance', fontsize=12)
    ax.set_title('Curse of Dimensionality:\n'
                 'Points become increasingly isolated in high dimensions',
                 fontsize=13)
    ax.grid(alpha=0.3)
    ax.set_xscale('log', base=2)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'plots' / 'example3_dimensionality.png', dpi=150)
    plt.close()
    
    print("\nKey Insight: As dimensionality increases, points spread out!")
    print("Recommendation: Use 100×d samples minimum for robust clustering")


# =============================================================================
# EXAMPLE 4: Cluster Imbalance Study
# =============================================================================

def example_4_imbalance_study():
    """Test robustness to imbalanced cluster sizes."""
    print("\n" + "="*70)
    print("EXAMPLE 4: Cluster Imbalance Study")
    print("="*70)
    print("Purpose: Test if algorithm handles imbalanced clusters well\n")
    
    configs = [
        {'mode': 'balanced', 'factor': 1.0, 'label': 'balanced'},
        {'mode': 'imbalanced_factor', 'factor': 3.0, 'label': 'moderate_3x'},
        {'mode': 'imbalanced_factor', 'factor': 10.0, 'label': 'severe_10x'},
        {'mode': 'imbalanced_dirichlet', 'alpha': 0.1, 'label': 'dirichlet_0.1'},
    ]
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()
    
    for idx, config in enumerate(configs):
        spec = EnhancedSimSpec(
            n_samples=1000,
            d=4,
            K=5,
            random_state=42,
            size_mode=config['mode'],
            imbalance_factor=config.get('factor', 3.0),
            dirichlet_alpha=config.get('alpha', 1.0),
            shape_mode='spherical',
            overlap_level='medium',
            noise_ratio=0.05,
            noise_mode='add'
        )
        
        generator = EnhancedSimGenerator(spec)
        df, metadata = generator.generate()
        
        # Save
        save_dataset(df, metadata, OUTPUT_DIR / f"example4_{config['label']}")
        
        # Cluster sizes
        cluster_counts = df[df['y_true'] >= 0]['y_true'].value_counts().sort_index()
        actual_imbalance = cluster_counts.max() / cluster_counts.min()
        
        # Plot
        ax = axes[idx]
        bars = ax.bar(range(len(cluster_counts)), cluster_counts.values,
                     color='steelblue', alpha=0.7, edgecolor='black')
        
        # Color smallest and largest differently
        bars[cluster_counts.argmin()].set_color('coral')
        bars[cluster_counts.argmax()].set_color('darkgreen')
        
        ax.set_title(f"{config['label']}\n"
                    f"Actual Imbalance Factor = {actual_imbalance:.1f}×",
                    fontsize=11)
        ax.set_xlabel('Cluster ID')
        ax.set_ylabel('Number of Samples')
        ax.grid(axis='y', alpha=0.3)
        
        # Add value labels
        for i, v in enumerate(cluster_counts.values):
            ax.text(i, v + 10, str(v), ha='center', va='bottom', fontsize=9)
        
        print(f"  {config['label']:<20s}: sizes = {cluster_counts.values.tolist()}, "
              f"IF = {actual_imbalance:.2f}×")
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'plots' / 'example4_imbalance_study.png', dpi=150)
    plt.close()
    
    print("\nKey Insight: K-means and balanced methods struggle with imbalance!")
    print("Consider: Spectral clustering, DBSCAN, or Gaussian Mixture Models")


# =============================================================================
# EXAMPLE 5: Overlap and Separability Study
# =============================================================================

def example_5_overlap_study():
    """Test algorithm performance at different cluster overlap levels."""
    print("\n" + "="*70)
    print("EXAMPLE 5: Overlap and Separability Study")
    print("="*70)
    print("Purpose: Test clustering difficulty at different separability levels\n")
    
    overlap_levels = ['low', 'medium', 'high']
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    for idx, overlap in enumerate(overlap_levels):
        spec = EnhancedSimSpec(
            n_samples=500,
            d=2,
            K=4,
            random_state=42,
            overlap_level=overlap,
            shape_mode='spherical',
            noise_ratio=0.05,
            noise_mode='add'
        )
        
        generator = EnhancedSimGenerator(spec)
        df, metadata = generator.generate()
        
        # Save
        save_dataset(df, metadata, OUTPUT_DIR / f'example5_overlap_{overlap}')
        
        # Plot
        ax = axes[idx]
        
        for k in range(spec.K):
            mask = df['y_true'] == k
            ax.scatter(df.loc[mask, 'x0'], df.loc[mask, 'x1'],
                      s=30, alpha=0.6, label=f'Cluster {k}')
        
        noise_mask = df['y_true'] == -1
        if noise_mask.sum() > 0:
            ax.scatter(df.loc[noise_mask, 'x0'], df.loc[noise_mask, 'x1'],
                      s=15, alpha=0.3, c='gray', marker='x', label='Noise')
        
        # Calculate inter-cluster distances
        centers = np.array([df[df['y_true'] == k][[f'x{i}' for i in range(2)]].mean() 
                          for k in range(spec.K)])
        from scipy.spatial.distance import pdist
        avg_center_dist = pdist(centers).mean()
        
        ax.set_title(f"Overlap Level: '{overlap}'\n"
                    f"Avg center distance: {avg_center_dist:.2f}",
                    fontsize=11)
        ax.set_xlabel('x0')
        ax.set_ylabel('x1')
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        
        print(f"  {overlap:<8s}: avg center separation = {avg_center_dist:.2f}")
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'plots' / 'example5_overlap_study.png', dpi=150)
    plt.close()
    
    print("\nKey Insight: Start testing with 'low' overlap, then increase!")
    print("High overlap tests algorithm limits")


# =============================================================================
# EXAMPLE 6: Noise Robustness Study
# =============================================================================

def example_6_noise_robustness():
    """Test algorithm robustness to different noise levels."""
    print("\n" + "="*70)
    print("EXAMPLE 6: Noise Robustness Study")
    print("="*70)
    print("Purpose: Test algorithm resilience to background noise\n")
    
    noise_levels = [0.0, 0.1, 0.2, 0.3, 0.4]
    noise_types = ['uniform_box', 't_df']
    
    fig, axes = plt.subplots(len(noise_types), len(noise_levels), 
                            figsize=(20, 8))
    
    for row_idx, noise_type in enumerate(noise_types):
        for col_idx, noise_ratio in enumerate(noise_levels):
            spec = EnhancedSimSpec(
                n_samples=500,
                d=2,
                K=3,
                random_state=42,
                overlap_level='medium',
                noise_ratio=noise_ratio,
                noise_mode='add',  # Keep cluster structure constant!
                noise_type=noise_type
            )
            
            generator = EnhancedSimGenerator(spec)
            df, metadata = generator.generate()
            
            # Save representative cases
            if noise_ratio in [0.0, 0.2, 0.4]:
                save_dataset(df, metadata, 
                           OUTPUT_DIR / f'example6_noise_{noise_type}_r{int(noise_ratio*100):02d}')
            
            # Plot
            ax = axes[row_idx, col_idx] if len(noise_types) > 1 else axes[col_idx]
            
            for k in range(spec.K):
                mask = df['y_true'] == k
                ax.scatter(df.loc[mask, 'x0'], df.loc[mask, 'x1'],
                          s=25, alpha=0.6)
            
            noise_mask = df['y_true'] == -1
            n_noise = noise_mask.sum()
            if n_noise > 0:
                ax.scatter(df.loc[noise_mask, 'x0'], df.loc[noise_mask, 'x1'],
                          s=10, alpha=0.3, c='gray', marker='x')
            
            ax.set_title(f"{noise_type}\n{noise_ratio:.1%} noise ({n_noise} pts)",
                        fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'plots' / 'example6_noise_robustness.png', dpi=150)
    plt.close()
    
    print("Generated datasets at noise levels: 0%, 10%, 20%, 30%, 40%")
    print("\nKey Insight: Heavy-tailed noise (t_df) is harder than uniform!")
    print("Robust algorithms should handle 20-30% noise gracefully")


# =============================================================================
# EXAMPLE 7: Missing Data Mechanisms
# =============================================================================

def example_7_missing_data():
    """Test algorithm handling of different missing data patterns."""
    print("\n" + "="*70)
    print("EXAMPLE 7: Missing Data Mechanisms")
    print("="*70)
    print("Purpose: Test imputation and clustering with incomplete data\n")
    
    mechanisms = ['none', 'MCAR', 'MAR', 'MNAR']
    
    for mechanism in mechanisms:
        spec = EnhancedSimSpec(
            n_samples=1000,
            d=4,
            K=4,
            random_state=42,
            overlap_level='medium',
            noise_ratio=0.1,
            noise_mode='add',
            missing_mechanism=mechanism,
            missing_rate=0.2
        )
        
        generator = EnhancedSimGenerator(spec)
        df, metadata = generator.generate()
        
        # Save
        save_dataset(df, metadata, OUTPUT_DIR / f'example7_missing_{mechanism}')
        
        # Count missing values
        n_missing = df[[f'x{i}' for i in range(4)]].isna().sum().sum()
        total_values = 1000 * 4
        
        print(f"  {mechanism:<8s}: {n_missing:4d}/{total_values} missing "
              f"({n_missing/total_values:.1%})")
    
    print("\nKey Insight: Different mechanisms require different imputation strategies!")
    print("  • MCAR: Simple mean/median imputation works")
    print("  • MAR: Use related features for imputation")
    print("  • MNAR: Difficult! May need domain knowledge")


# =============================================================================
# EXAMPLE 8: Shape Assumptions Test
# =============================================================================

def example_8_shape_test():
    """Test clustering with different cluster shapes."""
    print("\n" + "="*70)
    print("EXAMPLE 8: Cluster Shape Assumptions")
    print("="*70)
    print("Purpose: Test algorithms with spherical vs elliptical clusters\n")
    
    shapes = [
        {'mode': 'spherical', 'ratio': 1.0, 'label': 'spherical'},
        {'mode': 'elliptical', 'ratio': 3.0, 'label': 'elliptical_3x'},
        {'mode': 'elliptical', 'ratio': 10.0, 'label': 'elliptical_10x'},
    ]
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    for idx, config in enumerate(shapes):
        spec = EnhancedSimSpec(
            n_samples=500,
            d=2,
            K=3,
            random_state=42,
            shape_mode=config['mode'],
            shape_control='per_cluster',  # Vary across clusters
            elongation_ratio=config['ratio'],
            overlap_level='medium',
            noise_ratio=0.05,
            noise_mode='add'
        )
        
        generator = EnhancedSimGenerator(spec)
        df, metadata = generator.generate()
        
        # Save
        save_dataset(df, metadata, OUTPUT_DIR / f"example8_{config['label']}")
        
        # Plot
        ax = axes[idx]
        
        for k in range(spec.K):
            mask = df['y_true'] == k
            ax.scatter(df.loc[mask, 'x0'], df.loc[mask, 'x1'],
                      s=30, alpha=0.6, label=f'Cluster {k}')
        
        ax.set_title(f"{config['label']}\nElongation: {config['ratio']:.1f}×",
                    fontsize=11)
        ax.set_xlabel('x0')
        ax.set_ylabel('x1')
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        ax.set_aspect('equal')
        
        print(f"  {config['label']:<18s}: elongation = {config['ratio']:.1f}×")
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'plots' / 'example8_shape_test.png', dpi=150)
    plt.close()
    
    print("\nKey Insight: K-means assumes spherical clusters!")
    print("Use Gaussian Mixture Models for elliptical clusters")


# =============================================================================
# EXAMPLE 9: Full Benchmark Suite
# =============================================================================

def example_9_full_benchmark():
    """Generate a comprehensive benchmark suite."""
    print("\n" + "="*70)
    print("EXAMPLE 9: Full Benchmark Suite")
    print("="*70)
    print("Purpose: Generate systematic benchmark for paper/thesis\n")
    
    # Define parameter grid
    configs = []
    
    for d in [4, 8]:
        for K in [3, 5]:
            for overlap in ['low', 'high']:
                for noise_ratio in [0.0, 0.2]:
                    for seed in [42, 123, 456]:  # Multiple seeds
                        configs.append({
                            'd': d,
                            'K': K,
                            'overlap_level': overlap,
                            'noise_ratio': noise_ratio,
                            'random_state': seed
                        })
    
    print(f"Generating {len(configs)} datasets...")
    print(f"Grid: d=[4,8] × K=[3,5] × overlap=[low,high] × noise=[0.0,0.2] × seeds=[3]")
    print(f"Total: 2×2×2×2×3 = {len(configs)} datasets\n")
    
    manifest = []
    
    for i, config in enumerate(configs, 1):
        spec = EnhancedSimSpec(
            n_samples=1000,
            noise_mode='add',
            **config
        )
        
        generator = EnhancedSimGenerator(spec)
        df, metadata = generator.generate()
        
        # Create filename
        filename = (f"benchmark_d{config['d']}_K{config['K']}_"
                   f"{config['overlap_level']}_noise{int(config['noise_ratio']*100)}_"
                   f"seed{config['random_state']}")
        
        # Save
        save_dataset(df, metadata, OUTPUT_DIR / 'benchmark' / filename,
                    save_scaled=True)
        
        # Record in manifest
        manifest.append({
            **config,
            'filename': filename,
            'n_samples': len(df),
            'n_cluster': (df['y_true'] >= 0).sum(),
            'n_noise': (df['y_true'] == -1).sum()
        })
        
        if i % 10 == 0:
            print(f"  Progress: {i}/{len(configs)}")
    
    # Save manifest
    manifest_df = pd.DataFrame(manifest)
    manifest_df.to_csv(OUTPUT_DIR / 'benchmark' / 'manifest.csv', index=False)
    
    print(f"\n✅ Generated {len(configs)} datasets!")
    print(f"Manifest: {OUTPUT_DIR / 'benchmark' / 'manifest.csv'}")
    print("\nNext: Run your algorithms on all datasets and analyze results!")


# =============================================================================
# MAIN FUNCTION
# =============================================================================

def main():
    """Main function to run examples."""
    parser = argparse.ArgumentParser(
        description='Run usage examples for simulated data generator'
    )
    parser.add_argument('--example', type=int, choices=range(1, 10),
                       help='Run specific example (1-9)')
    parser.add_argument('--all', action='store_true',
                       help='Run all examples')
    
    args = parser.parse_args()
    
    # Create plot directory
    (OUTPUT_DIR / 'plots').mkdir(parents=True, exist_ok=True)
    
    examples = {
        1: example_1_quick_test,
        2: example_2_noise_mode_comparison,
        3: example_3_dimensionality_study,
        4: example_4_imbalance_study,
        5: example_5_overlap_study,
        6: example_6_noise_robustness,
        7: example_7_missing_data,
        8: example_8_shape_test,
        9: example_9_full_benchmark,
    }
    
    print("="*70)
    print("SIMULATED DATA GENERATOR - USAGE GUIDE")
    print("Version 2.0 (October 2025)")
    print("="*70)
    
    if args.example:
        examples[args.example]()
    elif args.all:
        for i in range(1, 10):
            examples[i]()
            print("\n")
    else:
        print("\nNo example specified. Use --example N or --all")
        print("\nAvailable examples:")
        print("  1. Quick Test Dataset")
        print("  2. Noise Mode Comparison (NEW!)")
        print("  3. Dimensionality Study")
        print("  4. Cluster Imbalance Study")
        print("  5. Overlap and Separability")
        print("  6. Noise Robustness")
        print("  7. Missing Data Mechanisms")
        print("  8. Shape Assumptions Test")
        print("  9. Full Benchmark Suite")
        print("\nUsage:")
        print("  python usage_guide.py --example 2")
        print("  python usage_guide.py --all")


if __name__ == '__main__':
    main()
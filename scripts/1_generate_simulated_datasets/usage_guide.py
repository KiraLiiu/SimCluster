"""
Complete Usage Guide for Simulated Clustering Data Generator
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


# =============================================================================
# USE CASE 1: Single Dataset for Quick Testing
# =============================================================================

def example_1_quick_test():
    """Generate a single dataset for quick algorithm testing."""
    print("\n" + "="*70)
    print("USE CASE 1: Quick Test Dataset")
    print("="*70)
    print("Purpose: Generate one dataset to quickly test if your algorithm works")
    
    spec = EnhancedSimSpec(
        n_samples=500,
        d=4,
        K=3,
        random_state=42,
        scale_method='zscore',
        shape_mode='spherical',
        overlap_level='medium',
        noise_ratio=0.1
    )
    
    generator = EnhancedSimGenerator(spec)
    df, metadata = generator.generate()
    
    print(f"\nGenerated dataset:")
    print(f"  - Shape: {df.shape}")
    print(f"  - Clusters: {df['y_true'].nunique() - 1}")  # -1 for noise label
    print(f"  - Features: {df.shape[1] - 1}")
    print(f"\nCluster distribution:")
    print(df['y_true'].value_counts().sort_index())
    
    # Quick visualization (2D projection)
    if spec.d >= 2:
        plt.figure(figsize=(8, 6))
        scatter = plt.scatter(df['x0'], df['x1'], c=df['y_true'], 
                            cmap='tab10', alpha=0.6, s=20)
        plt.colorbar(scatter, label='Cluster')
        plt.xlabel('Feature 0')
        plt.ylabel('Feature 1')
        plt.title('Quick Test Dataset (2D projection)')
        plt.tight_layout()
        plot_path = 'experiments/simulated_data_example/plots/example1_quick_test.png'
        plt.savefig(plot_path, dpi=150)
        print(f"\nVisualization saved to {plot_path}")
    
    return df, metadata


# =============================================================================
# USE CASE 2: Dimensionality Study
# =============================================================================

def example_2_dimensionality_study():
    """Study algorithm performance across different dimensionalities."""
    print("\n" + "="*70)
    print("USE CASE 2: Dimensionality Study")
    print("="*70)
    print("Purpose: Test how your algorithm scales with feature dimensionality")
    print("Common finding: Many algorithms degrade in high dimensions (curse of dimensionality)")
    
    results = []
    
    for d in [2, 4, 8, 16]:
        # Adjust samples per dimension (maintain effective sample density)
        n_samples = max(500, d * 150)
        
        spec = EnhancedSimSpec(
            n_samples=n_samples,
            d=d,
            K=4,
            random_state=42,
            dim_mode='pca_like',  # Realistic: not all dims equally important
            pca_decay_rate=0.7,
            size_mode='balanced',
            shape_mode='spherical',
            overlap_level='medium',
            noise_ratio=0.1
        )
        
        generator = EnhancedSimGenerator(spec)
        df, metadata = generator.generate()
        
        # Save for later analysis
        output_path = f'experiments/simulated_data_example/dimensionality/data_d{d}.csv'
        save_dataset(df, metadata, output_path)
        
        results.append({
            'd': d,
            'n_samples': n_samples,
            'n_clusters': spec.K,
            'path': output_path
        })
        
        print(f"\n  d={d:2d}: Generated {n_samples} samples, saved to {output_path}")
    
    # Save experiment manifest
    results_df = pd.DataFrame(results)
    manifest_path = 'experiments/simulated_data_example/dimensionality/manifest.csv'
    results_df.to_csv(manifest_path, index=False)
    print(f"\nExperiment manifest saved to {manifest_path}")
    
    # Create visualization showing dimensionality impact
    plt.figure(figsize=(10, 6))
    plt.subplot(1, 2, 1)
    plt.bar(results_df['d'], results_df['n_samples'], color='skyblue', alpha=0.7)
    plt.xlabel('Dimensionality (d)')
    plt.ylabel('Number of Samples')
    plt.title('Sample Size vs Dimensionality')
    plt.grid(axis='y', alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.plot(results_df['d'], results_df['n_samples'], 'o-', color='orange', linewidth=2, markersize=8)
    plt.xlabel('Dimensionality (d)')
    plt.ylabel('Number of Samples')
    plt.title('Scaling Strategy: More Samples for Higher Dimensions')
    plt.grid(alpha=0.3)
    
    plt.tight_layout()
    plot_path = 'experiments/simulated_data_example/plots/example2_dimensionality_study.png'
    plt.savefig(plot_path, dpi=150)
    print(f"Visualization saved to {plot_path}")
    print("\nNext steps:")
    print("  1. Run your clustering algorithm on each dataset")
    print("  2. Compute metrics (ARI, NMI, silhouette) using y_true")
    print("  3. Plot performance vs dimensionality")
    
    return results_df


# =============================================================================
# USE CASE 3: Cluster Imbalance Study
# =============================================================================

def example_3_imbalance_study():
    """Test algorithm robustness to imbalanced cluster sizes."""
    print("\n" + "="*70)
    print("USE CASE 3: Cluster Size Imbalance Study")
    print("="*70)
    print("Purpose: Test if your algorithm handles imbalanced clusters well")
    print("Real data often has imbalanced classes (e.g., rare diseases)")
    
    configs = [
        {'mode': 'balanced', 'factor': 1.0, 'label': 'balanced'},
        {'mode': 'imbalanced_factor', 'factor': 3.0, 'label': 'moderate_imb'},
        {'mode': 'imbalanced_factor', 'factor': 10.0, 'label': 'severe_imb'},
        {'mode': 'imbalanced_dirichlet', 'alpha': 0.1, 'label': 'dirichlet_imb'},
    ]
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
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
            noise_ratio=0.05
        )
        
        generator = EnhancedSimGenerator(spec)
        df, metadata = generator.generate()
        
        # Save
        output_path = f"experiments/simulated_data_example/imbalance/data_{config['label']}.csv"
        save_dataset(df, metadata, output_path)
        
        # Visualize cluster sizes
        cluster_counts = df[df['y_true'] >= 0]['y_true'].value_counts().sort_index()
        
        axes[idx].bar(range(len(cluster_counts)), cluster_counts.values, 
                     color='steelblue', alpha=0.7)
        axes[idx].set_title(f"{config['label']}\nIF={cluster_counts.max()/cluster_counts.min():.1f}")
        axes[idx].set_xlabel('Cluster ID')
        axes[idx].set_ylabel('Number of samples')
        axes[idx].grid(axis='y', alpha=0.3)
        
        print(f"\n  {config['label']:20s}: sizes = {cluster_counts.values}")
    
    plt.tight_layout()
    plot_path = 'experiments/simulated_data_example/plots/example3_imbalance_study.png'
    plt.savefig(plot_path, dpi=150)
    print(f"\nVisualization saved to {plot_path}")
    
    print("\nKey insight: Balanced methods (e.g., K-means) may fail on imbalanced data")


# =============================================================================
# USE CASE 4: Overlap and Separability Study
# =============================================================================

def example_4_overlap_study():
    """Test algorithm performance at different cluster overlap levels."""
    print("\n" + "="*70)
    print("USE CASE 4: Cluster Overlap Study")
    print("="*70)
    print("Purpose: Evaluate how overlap affects clustering difficulty")
    print("Helps identify when your algorithm starts to fail")
    
    overlap_levels = ['low', 'medium', 'high']
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    for idx, overlap in enumerate(overlap_levels):
        spec = EnhancedSimSpec(
            n_samples=600,
            d=4,
            K=3,
            random_state=42,
            shape_mode='spherical',
            overlap_level=overlap,
            noise_ratio=0.05,
            placement='random_minsep'
        )
        
        generator = EnhancedSimGenerator(spec)
        df, metadata = generator.generate()
        
        # Save
        output_path = f"experiments/simulated_data_example/overlap/data_{overlap}.csv"
        save_dataset(df, metadata, output_path)
        
        # Visualize first 2 dimensions
        for label in df['y_true'].unique():
            if label >= 0:
                subset = df[df['y_true'] == label]
                axes[idx].scatter(subset['x0'], subset['x1'], 
                                label=f'Cluster {label}', alpha=0.6, s=20)
        
        # Plot noise
        noise = df[df['y_true'] == -1]
        if len(noise) > 0:
            axes[idx].scatter(noise['x0'], noise['x1'], 
                            c='gray', alpha=0.3, s=10, label='Noise')
        
        axes[idx].set_title(f'{overlap.capitalize()} Overlap')
        axes[idx].set_xlabel('Feature 0')
        axes[idx].set_ylabel('Feature 1')
        axes[idx].legend()
        axes[idx].grid(alpha=0.3)
    
    plt.tight_layout()
    plot_path = 'experiments/simulated_data_example/plots/example4_overlap_study.png'
    plt.savefig(plot_path, dpi=150)
    print(f"\nVisualization saved to {plot_path}")


# =============================================================================
# USE CASE 5: Noise Robustness Study
# =============================================================================

def example_5_noise_robustness():
    """Test algorithm robustness to background noise."""
    print("\n" + "="*70)
    print("USE CASE 5: Noise Robustness Study")
    print("="*70)
    print("Purpose: Test how noise affects clustering quality")
    print("Important for real-world applications with outliers")
    
    noise_ratios = [0.0, 0.1, 0.2, 0.3]
    
    for noise_ratio in noise_ratios:
        spec = EnhancedSimSpec(
            n_samples=800,
            d=4,
            K=4,
            random_state=42,
            shape_mode='spherical',
            overlap_level='medium',
            noise_ratio=noise_ratio,
            noise_type='uniform_box'
        )
        
        generator = EnhancedSimGenerator(spec)
        df, metadata = generator.generate()
        
        output_path = f"experiments/simulated_data_example/noise/data_noise{int(noise_ratio*100):02d}.csv"
        save_dataset(df, metadata, output_path)
        
        n_noise = (df['y_true'] == -1).sum()
        n_cluster = (df['y_true'] >= 0).sum()
        
        print(f"\n  Noise ratio {noise_ratio:.1%}: "
              f"{n_cluster} cluster points, {n_noise} noise points")
    
    print("\nTip: Compare metrics with noise_ratio=0 vs noise_ratio>0")
    print("     Robust algorithms maintain performance despite noise")
    
    # Create visualization showing noise impact
    plt.figure(figsize=(12, 8))
    
    # Load and visualize the clean dataset (no noise)
    df_clean = pd.read_csv('experiments/simulated_data_example/noise/data_noise00.csv')
    plt.subplot(2, 2, 1)
    for label in df_clean['y_true'].unique():
        if label >= 0:
            subset = df_clean[df_clean['y_true'] == label]
            plt.scatter(subset['x0'], subset['x1'], label=f'Cluster {label}', alpha=0.6, s=20)
    plt.title('No Noise (0.0%)')
    plt.xlabel('Feature 0')
    plt.ylabel('Feature 1')
    plt.legend()
    plt.grid(alpha=0.3)
    
    # Load and visualize datasets with increasing noise
    noise_levels = [10, 20, 30]
    for i, noise_pct in enumerate(noise_levels, 2):
        df_noisy = pd.read_csv(f'experiments/simulated_data_example/noise/data_noise{noise_pct:02d}.csv')
        plt.subplot(2, 2, i)
        
        # Plot clusters
        for label in df_noisy['y_true'].unique():
            if label >= 0:
                subset = df_noisy[df_noisy['y_true'] == label]
                plt.scatter(subset['x0'], subset['x1'], label=f'Cluster {label}', alpha=0.6, s=20)
        
        # Plot noise points
        noise_points = df_noisy[df_noisy['y_true'] == -1]
        if len(noise_points) > 0:
            plt.scatter(noise_points['x0'], noise_points['x1'], c='red', alpha=0.3, s=10, label='Noise')
        
        plt.title(f'Noise Level: {noise_pct/10:.1f}%')
        plt.xlabel('Feature 0')
        plt.ylabel('Feature 1')
        if i == 2:  # Only show legend for one subplot to avoid clutter
            plt.legend()
        plt.grid(alpha=0.3)
    
    plt.tight_layout()
    plot_path = 'experiments/simulated_data_example/plots/example5_noise_robustness.png'
    plt.savefig(plot_path, dpi=150)
    print(f"\nVisualization saved to {plot_path}")


# =============================================================================
# USE CASE 6: Missing Data Study
# =============================================================================

def example_6_missing_data():
    """Test algorithm handling of missing data."""
    print("\n" + "="*70)
    print("USE CASE 6: Missing Data Study")
    print("="*70)
    print("Purpose: Test clustering with incomplete observations")
    print("Real-world data often has missing values (surveys, sensors, etc.)")
    
    mechanisms = [
        ('none', 0.0),
        ('MCAR', 0.1),  # Missing Completely At Random
        ('MAR', 0.15),  # Missing At Random (depends on other features)
        ('MNAR', 0.15), # Missing Not At Random (depends on value itself)
    ]
    
    for mechanism, rate in mechanisms:
        spec = EnhancedSimSpec(
            n_samples=800,
            d=6,
            K=4,
            random_state=42,
            shape_mode='spherical',
            overlap_level='medium',
            noise_ratio=0.05,
            missing_mechanism=mechanism,
            missing_rate=rate,
            mnar_threshold=0.0  # values below mean more likely missing
        )
        
        generator = EnhancedSimGenerator(spec)
        df, metadata = generator.generate()
        
        output_path = f"experiments/simulated_data_example/missing/data_{mechanism}.csv"
        save_dataset(df, metadata, output_path)
        
        if 'mask_missing' in df.attrs:
            n_missing = df.attrs['mask_missing'].sum()
            total = df.attrs['mask_missing'].size
            print(f"\n  {mechanism:5s}: {n_missing}/{total} = "
                  f"{100*n_missing/total:.1f}% values missing")
    
    print("\nNote: Algorithms must impute missing values before clustering")
    print("      Compare: mean imputation vs KNN imputation vs EM imputation")
    
    # Create visualization showing missing data patterns
    plt.figure(figsize=(15, 4))
    
    # Show complete data
    df_complete = pd.read_csv('experiments/simulated_data_example/missing/data_none.csv')
    plt.subplot(1, 4, 1)
    for label in df_complete['y_true'].unique():
        if label >= 0:
            subset = df_complete[df_complete['y_true'] == label]
            plt.scatter(subset['x0'], subset['x1'], label=f'Cluster {label}', alpha=0.6, s=15)
    plt.title('Complete Data\n(No Missing Values)')
    plt.xlabel('Feature 0')
    plt.ylabel('Feature 1')
    plt.legend(fontsize=8)
    plt.grid(alpha=0.3)
    
    # Show data with different missing mechanisms
    mechanisms = ['MCAR', 'MAR', 'MNAR']
    for i, mechanism in enumerate(mechanisms, 2):
        df_missing = pd.read_csv(f'experiments/simulated_data_example/missing/data_{mechanism}.csv')
        plt.subplot(1, 4, i)
        
        # Only plot non-missing data points
        complete_rows = df_missing.dropna()
        for label in complete_rows['y_true'].unique():
            if label >= 0:
                subset = complete_rows[complete_rows['y_true'] == label]
                plt.scatter(subset['x0'], subset['x1'], label=f'Cluster {label}', alpha=0.6, s=15)
        
        missing_pct = (len(df_missing) - len(complete_rows)) / len(df_missing) * 100
        plt.title(f'{mechanism} Missing\n({missing_pct:.1f}% incomplete rows)')
        plt.xlabel('Feature 0')
        plt.ylabel('Feature 1')
        plt.grid(alpha=0.3)
    
    plt.tight_layout()
    plot_path = 'experiments/simulated_data_example/plots/example6_missing_data.png'
    plt.savefig(plot_path, dpi=150)
    print(f"\nVisualization saved to {plot_path}")


# =============================================================================
# USE CASE 7: Cluster Shape Study (Spherical vs Elliptical)
# =============================================================================

def example_7_shape_study():
    """Test algorithm assumptions about cluster shape."""
    print("\n" + "="*70)
    print("USE CASE 7: Cluster Shape Study")
    print("="*70)
    print("Purpose: Test if your algorithm assumes spherical clusters")
    print("K-means assumes spherical; GMM can handle elliptical")
    
    configs = [
        {'mode': 'spherical', 'ratio': 1.0, 'label': 'spherical'},
        {'mode': 'elliptical', 'ratio': 3.0, 'label': 'moderate_ellipse'},
        {'mode': 'elliptical', 'ratio': 10.0, 'label': 'extreme_ellipse'},
    ]
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    for idx, config in enumerate(configs):
        spec = EnhancedSimSpec(
            n_samples=600,
            d=4,
            K=3,
            random_state=42,
            shape_mode=config['mode'],
            elongation_ratio=config['ratio'],
            shape_control='per_cluster',  # Each cluster different
            overlap_level='low',
            noise_ratio=0.05
        )
        
        generator = EnhancedSimGenerator(spec)
        df, metadata = generator.generate()
        
        output_path = f"experiments/simulated_data_example/shape/data_{config['label']}.csv"
        save_dataset(df, metadata, output_path)
        
        # Visualize
        for label in df['y_true'].unique():
            if label >= 0:
                subset = df[df['y_true'] == label]
                axes[idx].scatter(subset['x0'], subset['x1'], 
                                label=f'Cluster {label}', alpha=0.6, s=20)
        
        axes[idx].set_title(config['label'].replace('_', ' ').title())
        axes[idx].set_xlabel('Feature 0')
        axes[idx].set_ylabel('Feature 1')
        axes[idx].legend()
        axes[idx].set_aspect('equal')
    
    plt.tight_layout()
    plot_path = 'experiments/simulated_data_example/plots/example7_shape_study.png'
    plt.savefig(plot_path, dpi=150)
    print(f"\nVisualization saved to {plot_path}")


# =============================================================================
# USE CASE 8: Full Benchmark Suite
# =============================================================================

def example_8_benchmark_suite():
    """Generate a comprehensive benchmark suite."""
    print("\n" + "="*70)
    print("USE CASE 8: Comprehensive Benchmark Suite")
    print("="*70)
    print("Purpose: Generate systematic test cases for thorough evaluation")
    print("This is what you'd use for a paper/thesis")
    
    # Define parameter grid
    grid = {
        'd': [2, 4, 8],
        'K': [3, 5, 10],
        'overlap': ['low', 'medium', 'high'],
        'shape': ['spherical', 'elliptical'],
        'noise': [0.0, 0.1, 0.2],
        'seeds': [42, 123, 456]  # Multiple seeds for statistical significance
    }
    
    total_datasets = (len(grid['d']) * len(grid['K']) * len(grid['overlap']) * 
                     len(grid['shape']) * len(grid['noise']) * len(grid['seeds']))
    
    print(f"\nGenerating {total_datasets} datasets...")
    print("This will take a few minutes...\n")
    
    count = 0
    results = []
    
    for d in grid['d']:
        for K in grid['K']:
            for overlap in grid['overlap']:
                for shape in grid['shape']:
                    for noise in grid['noise']:
                        for seed in grid['seeds']:
                            
                            spec = EnhancedSimSpec(
                                n_samples=max(500, d * 100),
                                d=d,
                                K=K,
                                random_state=seed,
                                shape_mode=shape,
                                elongation_ratio=3.0 if shape == 'elliptical' else 1.0,
                                overlap_level=overlap,
                                noise_ratio=noise,
                                noise_type='uniform_box',
                                dim_mode='pca_like',
                                size_mode='balanced'
                            )
                            
                            generator = EnhancedSimGenerator(spec)
                            df, metadata = generator.generate()
                            
                            # Naming convention
                            filename = (f"d{d}_K{K}_{overlap}_{shape}_"
                                      f"n{int(noise*100):02d}_s{seed}.csv")
                            output_path = f"experiments/simulated_data_example/benchmark/{filename}"
                            
                            save_dataset(df, metadata, output_path, save_scaled=True)
                            
                            results.append({
                                'filename': filename,
                                'd': d,
                                'K': K,
                                'overlap': overlap,
                                'shape': shape,
                                'noise_ratio': noise,
                                'seed': seed,
                                'n_samples': len(df),
                                'path': output_path
                            })
                            
                            count += 1
                            if count % 20 == 0:
                                print(f"  Progress: {count}/{total_datasets} datasets generated")
    
    # Save manifest
    manifest = pd.DataFrame(results)
    manifest_path = 'experiments/simulated_data_example/benchmark/manifest.csv'
    manifest.to_csv(manifest_path, index=False)
    
    print(f"\n✓ Generated {total_datasets} datasets")
    print(f"✓ Manifest saved to {manifest_path}")
    print("\nNext steps:")
    print("  1. Run your clustering algorithm on all datasets")
    print("  2. Join results with manifest on 'filename'")
    print("  3. Analyze performance trends using pandas groupby")
    print("\nExample analysis:")
    print("  results.groupby(['d', 'K', 'overlap'])['ARI'].mean()")


# =============================================================================
# MAIN: Run selected examples
# =============================================================================

def main():
    """Run usage examples."""
    
    print("\n" + "="*70)
    print(" SIMULATED CLUSTERING DATA GENERATOR - USAGE GUIDE")
    print("="*70)
    print("\nThis script demonstrates all common use cases.")
    print("Uncomment the examples you want to run in main().\n")
    
    # Create output directories under simulated_data_example
    base_dir = Path('experiments/simulated_data_example')
    base_dir.mkdir(parents=True, exist_ok=True)
    
    (base_dir / 'dimensionality').mkdir(exist_ok=True)
    (base_dir / 'imbalance').mkdir(exist_ok=True)
    (base_dir / 'overlap').mkdir(exist_ok=True)
    (base_dir / 'noise').mkdir(exist_ok=True)
    (base_dir / 'missing').mkdir(exist_ok=True)
    (base_dir / 'shape').mkdir(exist_ok=True)
    (base_dir / 'benchmark').mkdir(exist_ok=True)
    (base_dir / 'plots').mkdir(exist_ok=True)
    
    # Run examples (uncomment the ones you want)
    
    example_1_quick_test()
    example_2_dimensionality_study()
    example_3_imbalance_study()
    example_4_overlap_study()
    example_5_noise_robustness()
    example_6_missing_data()
    example_7_shape_study()
    
    # WARNING: This generates 486 datasets and takes ~5-10 minutes
    # Uncomment the line below to generate the full benchmark suite
    example_8_benchmark_suite()
    
    print("\n" + "="*70)
    print(" All examples completed successfully!")
    print("="*70)
    print("\nGenerated files can be found in the 'experiments/simulated_data_example/' directory")
    print("  - Datasets: experiments/simulated_data_example/{category}/")
    print("  - Plots: experiments/simulated_data_example/plots/")
    print("\nTo run clustering on these datasets:")
    print("  1. Load data: df = pd.read_csv('path/to/dataset.csv')")
    print("  2. Get features: X = df[[c for c in df.columns if c.startswith('x')]]")
    print("  3. Get ground truth: y_true = df['y_true']")
    print("  4. Run algorithm: y_pred = your_algorithm.fit_predict(X)")
    print("  5. Evaluate: from sklearn.metrics import adjusted_rand_score")
    print("               score = adjusted_rand_score(y_true, y_pred)")


if __name__ == '__main__':
    main()

# src/simulated_data/simulated_data_generator_refactored.py
"""
Refactored Simulated Dataset Generator - Core Features Only
============================================================

Focus Areas (ACTIVE):
- Dimension (d)
- Number of clusters (K)
- Cluster shape (spherical/elliptical)

Deactivated (but preserved):
- Scaling methods
- Dimension structure (PCA-like decay)
- Random rotation
- Cluster size imbalance
- Overlap control
- Background noise
- Missing data mechanisms
- Advanced placement strategies

Version: 4.0-refactor
Last Updated: January 2026
"""

from __future__ import annotations
import argparse
import json
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Literal, Optional, Tuple, List, Dict, Any, Union
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler, MinMaxScaler


def convert_numpy_types(obj):
    """Convert numpy types to native Python types for JSON serialization."""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_numpy_types(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types(item) for item in obj]
    else:
        return obj


@dataclass
class ClusterConfig:
    """Configuration for individual cluster properties."""
    size: int
    mean: np.ndarray
    covariance: np.ndarray
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'size': int(self.size),
            'mean': self.mean.tolist(),
            'covariance': self.covariance.tolist()
        }


@dataclass
class SimSpec:
    """
    Refactored specification - Core features only.
    
    ACTIVE PARAMETERS:
    - n_samples: Total number of samples
    - d: Dimensionality
    - K: Number of clusters
    - random_state: Random seed
    - shape_mode: 'spherical' or 'elliptical'
    - base_variance: Base variance for spherical clusters
    - elongation_ratio: Elongation for elliptical clusters
    """
    
    # ===== CORE PARAMETERS (ACTIVE) =====
    n_samples: int = 1000
    d: int = 4
    K: int = 4
    random_state: int = 42
    
    # Cluster shape (ACTIVE)
    shape_mode: Literal['spherical', 'elliptical'] = 'spherical'
    base_variance: float = 1.0
    elongation_ratio: float = 3.0
    
    # ===== DEACTIVATED PARAMETERS (PRESERVED) =====
    
    # # Scaling (DEACTIVATED)
    # scale_method: Literal['none', 'zscore', 'minmax'] = 'none'
    # return_scaled: bool = False
    
    # # Dimension structure (DEACTIVATED)
    # dim_mode: Literal['pca_like', 'equal'] = 'equal'
    # pca_decay_rate: float = 0.7
    # random_rotation: bool = False
    
    # # Cluster size control (DEACTIVATED - using balanced only)
    # size_mode: Literal['balanced', 'imbalanced_factor', 'imbalanced_dirichlet'] = 'balanced'
    # cluster_size_base: Optional[int] = None
    # imbalance_factor: float = 3.0
    # dirichlet_alpha: float = 1.0
    # min_cluster_size: int = 50
    
    # # Shape control (DEACTIVATED - using global only)
    # shape_control: Literal['global', 'per_cluster'] = 'global'
    
    # # Cluster placement (DEACTIVATED - using simple random)
    # placement: Literal['corners', 'cross', 'circle', 'line', 'random_minsep'] = 'random_minsep'
    
    # # Overlap control (DEACTIVATED)
    # overlap_level: Union[Literal['low', 'medium', 'high'], float] = 'medium'
    # overlap_pairs: Optional[List[Tuple[int, int]]] = None
    # min_mahalanobis_dist: float = 3.0
    
    # # Background noise (DEACTIVATED)
    # noise_ratio: float = 0.0
    # noise_mode: Literal['replace', 'add'] = 'replace'
    # noise_type: Literal['uniform_box', 't_df', 'mixture'] = 'uniform_box'
    # noise_t_df: int = 3
    # noise_mixture_weight: float = 0.5
    # add_corridor: bool = False
    # corridor_clusters: Tuple[int, int] = (0, 1)
    
    # # Missingness (DEACTIVATED)
    # missing_mechanism: Literal['none', 'MCAR', 'MAR', 'MNAR', 'block'] = 'none'
    # missing_rate: float = 0.0
    # mar_feature_idx: int = 0
    # mnar_threshold: float = 0.0
    # block_features: List[int] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class SimGenerator:
    """
    Refactored generator focusing on core clustering features.
    
    Active Features:
    1. Dimension control (d)
    2. Number of clusters (K)
    3. Cluster shape (spherical/elliptical)
    
    Simplified Pipeline:
    1. Compute balanced cluster sizes
    2. Generate cluster centers (simple random placement)
    3. Generate covariance matrices (spherical or elliptical)
    4. Generate data from multivariate Gaussians
    5. Return DataFrame with true labels
    """
    
    def __init__(self, spec: SimSpec):
        self.spec = spec
        self.rng = np.random.RandomState(spec.random_state)
        self.cluster_configs: List[ClusterConfig] = []
        
    def generate(self) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Generate dataset with core features only.
        
        Simplified Pipeline:
        1. Compute cluster sizes (balanced)
        2. Generate centers (simple random)
        3. Generate covariances (spherical/elliptical)
        4. Generate cluster data
        5. Create DataFrame
        """
        
        # Step 1: Compute cluster sizes (ACTIVE - balanced only)
        cluster_sizes = self._compute_cluster_sizes()
        
        # Step 2: Generate cluster centers (ACTIVE - simple random)
        centers = self._generate_centers()
        
        # Step 3: Generate covariance matrices (ACTIVE)
        covariances = self._generate_covariances()
        
        # Store configurations
        for i in range(self.spec.K):
            self.cluster_configs.append(
                ClusterConfig(cluster_sizes[i], centers[i], covariances[i])
            )
        
        # Step 4: Generate data from clusters (ACTIVE)
        X_raw, y_true = self._generate_cluster_data()
        
        # DEACTIVATED: No noise generation
        # X_noise, y_noise = self._generate_noise()
        # X_raw = np.vstack([X_raw, X_noise])
        # y_true = np.concatenate([y_true, y_noise])
        
        # DEACTIVATED: No dimension structure transformation
        # X_raw = self._apply_dimension_structure(X_raw)
        
        # DEACTIVATED: No random rotation
        # if self.spec.random_rotation:
        #     X_raw = self._random_rotation(X_raw)
        
        # DEACTIVATED: No missingness
        # mask_missing = self._generate_missingness(X_raw)
        # X_with_missing = X_raw.copy()
        # X_with_missing[mask_missing] = np.nan
        
        # DEACTIVATED: No scaling
        # X_scaled, scale_params = self._apply_scaling(X_raw)
        
        # Step 5: Create DataFrame (ACTIVE)
        feature_cols = [f'x{i}' for i in range(self.spec.d)]
        df = pd.DataFrame(X_raw, columns=feature_cols)
        df['y_true'] = y_true.astype(int)
        
        # Store metadata
        metadata = self._prepare_metadata()
        df.attrs['metadata'] = metadata
        df.attrs['centers_true'] = centers
        df.attrs['covariances_true'] = covariances
        
        return df, metadata
    
    # ===== ACTIVE METHODS =====
    
    def _compute_cluster_sizes(self) -> np.ndarray:
        """
        Compute balanced cluster sizes.
        
        ACTIVE: Simple balanced allocation.
        """
        n_samples = self.spec.n_samples
        K = self.spec.K
        
        base_size = n_samples // K
        sizes = np.full(K, base_size)
        # Distribute remainder
        sizes[:n_samples % K] += 1
        
        return sizes
    
    def _generate_centers(self) -> np.ndarray:
        """
        Generate cluster centers with simple random placement.
        
        ACTIVE: Random centers from standard normal distribution.
        Centers are well-separated by default (scale factor = 3.0).
        """
        d = self.spec.d
        K = self.spec.K
        
        # Generate random centers with reasonable separation
        centers = self.rng.randn(K, d) * 3.0
        
        return centers
    
    def _generate_covariances(self) -> List[np.ndarray]:
        """
        Generate covariance matrices.
        
        ACTIVE: Spherical or elliptical covariances.
        """
        d = self.spec.d
        K = self.spec.K
        covariances = []
        
        if self.spec.shape_mode == 'spherical':
            # Spherical: Σ = σ² I
            for k in range(K):
                sigma2 = self.spec.base_variance
                covariances.append(sigma2 * np.eye(d))
                
        elif self.spec.shape_mode == 'elliptical':
            # Elliptical: Σ = Q Λ Q^T
            for k in range(K):
                kappa = self.spec.elongation_ratio
                
                # Eigenvalues: logarithmic decay from κ to 1
                eigs = np.logspace(np.log10(kappa), 0, d)
                eigs = eigs * self.spec.base_variance
                
                # Random orthogonal matrix
                Q = self._random_orthogonal_matrix(d)
                
                # Construct covariance matrix
                cov = Q @ np.diag(eigs) @ Q.T
                covariances.append(cov)
        
        else:
            raise ValueError(f"Unknown shape_mode: {self.spec.shape_mode}")
        
        return covariances
    
    def _random_orthogonal_matrix(self, d: int) -> np.ndarray:
        """
        Generate random orthogonal matrix via QR decomposition.
        
        ACTIVE: Required for elliptical covariances.
        """
        A = self.rng.randn(d, d)
        Q, R = np.linalg.qr(A)
        return Q
    
    def _generate_cluster_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate data from clusters.
        
        ACTIVE: Core data generation from multivariate Gaussians.
        """
        X_parts = []
        y_parts = []
        
        for k, config in enumerate(self.cluster_configs):
            # Sample from multivariate normal
            X_k = self.rng.multivariate_normal(
                config.mean, 
                config.covariance, 
                size=config.size
            )
            y_k = np.full(config.size, k)
            
            X_parts.append(X_k)
            y_parts.append(y_k)
        
        X = np.vstack(X_parts)
        y = np.concatenate(y_parts)
        
        return X, y
    
    def _prepare_metadata(self) -> Dict[str, Any]:
        """
        Prepare metadata dictionary.
        
        ACTIVE: Simplified metadata.
        """
        metadata = self.spec.to_dict()
        metadata['cluster_configs'] = [config.to_dict() for config in self.cluster_configs]
        metadata['n_samples_actual'] = self.spec.n_samples
        metadata['n_cluster_samples'] = self.spec.n_samples
        metadata['n_noise_samples'] = 0
        
        return convert_numpy_types(metadata)
    
    # ===== DEACTIVATED METHODS (PRESERVED) =====
    
    # def _compute_cluster_sizes(self) -> np.ndarray:
    #     """
    #     DEACTIVATED: Complex cluster size control.
    #     
    #     Original features:
    #     - Balanced mode
    #     - Imbalanced factor mode
    #     - Imbalanced Dirichlet mode
    #     - Cluster size base parameter
    #     """
    #     if self.spec.noise_mode == 'replace':
    #         n_cluster_samples = int(self.spec.n_samples * (1 - self.spec.noise_ratio))
    #     elif self.spec.noise_mode == 'add':
    #         n_cluster_samples = self.spec.n_samples
    #     else:
    #         raise ValueError(f"Unknown noise_mode: {self.spec.noise_mode}")
    #     
    #     if self.spec.cluster_size_base is not None:
    #         base_size = self.spec.cluster_size_base
    #         n_cluster_samples = base_size * self.spec.K
    #     
    #     if self.spec.size_mode == 'balanced':
    #         base_size = n_cluster_samples // self.spec.K
    #         sizes = np.full(self.spec.K, base_size)
    #         sizes[:n_cluster_samples % self.spec.K] += 1
    #         
    #     elif self.spec.size_mode == 'imbalanced_factor':
    #         IF = self.spec.imbalance_factor
    #         r = np.power(IF, 1.0 / (self.spec.K - 1)) if self.spec.K > 1 else 1.0
    #         weights = np.array([r**i for i in range(self.spec.K)])
    #         weights = weights / weights.sum()
    #         sizes = (n_cluster_samples * weights).astype(int)
    #         sizes = np.maximum(sizes, self.spec.min_cluster_size)
    #         scale = n_cluster_samples / sizes.sum()
    #         sizes = (sizes * scale).astype(int)
    #         
    #     elif self.spec.size_mode == 'imbalanced_dirichlet':
    #         alpha = np.full(self.spec.K, self.spec.dirichlet_alpha)
    #         weights = self.rng.dirichlet(alpha)
    #         sizes = (n_cluster_samples * weights).astype(int)
    #         sizes = np.maximum(sizes, self.spec.min_cluster_size)
    #     
    #     return sizes
    
    # def _generate_centers(self) -> np.ndarray:
    #     """
    #     DEACTIVATED: Complex center placement strategies.
    #     
    #     Original features:
    #     - Corners placement
    #     - Cross placement
    #     - Circle placement
    #     - Line placement
    #     - Random with minimum separation
    #     - Overlap control (scaling)
    #     - Pair-specific overlap
    #     """
    #     d = self.spec.d
    #     K = self.spec.K
    #     
    #     if self.spec.placement == 'corners':
    #         centers = []
    #         for i in range(K):
    #             center = np.zeros(d)
    #             for j in range(d):
    #                 center[j] = 1 if (i >> j) & 1 else -1
    #             centers.append(center)
    #         centers = np.array(centers[:K])
    #         
    #     elif self.spec.placement == 'cross':
    #         centers = []
    #         for i in range(K):
    #             center = np.zeros(d)
    #             axis = i % d
    #             center[axis] = 1 if i < K // 2 else -1
    #             centers.append(center)
    #         centers = np.array(centers)
    #         
    #     elif self.spec.placement == 'circle':
    #         angles = np.linspace(0, 2*np.pi, K, endpoint=False)
    #         centers = np.zeros((K, d))
    #         radius = 3.0
    #         centers[:, 0] = radius * np.cos(angles)
    #         centers[:, 1] = radius * np.sin(angles)
    #         
    #     elif self.spec.placement == 'line':
    #         centers = np.zeros((K, d))
    #         centers[:, 0] = np.linspace(-3, 3, K)
    #         
    #     elif self.spec.placement == 'random_minsep':
    #         centers = self._generate_separated_centers()
    #     
    #     scale_factor = self._get_overlap_scale()
    #     centers = centers * scale_factor
    #     
    #     if self.spec.overlap_pairs is not None:
    #         centers = self._apply_overlap_pairs(centers)
    #     
    #     return centers
    
    # def _generate_separated_centers(self) -> np.ndarray:
    #     """
    #     DEACTIVATED: Generate centers with minimum Mahalanobis distance.
    #     """
    #     d = self.spec.d
    #     K = self.spec.K
    #     min_dist = self.spec.min_mahalanobis_dist
    #     
    #     centers = []
    #     max_attempts = 1000
    #     
    #     centers.append(np.zeros(d))
    #     
    #     for k in range(1, K):
    #         for attempt in range(max_attempts):
    #             candidate = self.rng.randn(d) * 3.0
    #             
    #             if len(centers) > 0:
    #                 dists = cdist([candidate], centers, metric='euclidean')[0]
    #                 if np.all(dists >= min_dist):
    #                     centers.append(candidate)
    #                     break
    #         else:
    #             centers.append(self.rng.randn(d) * 3.0)
    #     
    #     return np.array(centers)
    
    # def _get_overlap_scale(self) -> float:
    #     """
    #     DEACTIVATED: Overlap level scaling.
    #     """
    #     if isinstance(self.spec.overlap_level, str):
    #         overlap_scales = {
    #             'low': 3.0,
    #             'medium': 2.0,
    #             'high': 1.0
    #         }
    #         return overlap_scales[self.spec.overlap_level]
    #     else:
    #         overlap_pct = float(self.spec.overlap_level)
    #         if not 0.0 <= overlap_pct <= 1.0:
    #             raise ValueError(f"overlap_level must be 0.0-1.0, got {overlap_pct}")
    #         return 1.0 + 3.0 * (1.0 - overlap_pct)
    
    # def _apply_overlap_pairs(self, centers: np.ndarray) -> np.ndarray:
    #     """
    #     DEACTIVATED: Pair-specific overlap control.
    #     """
    #     centers_new = centers.copy()
    #     
    #     for i, j in self.spec.overlap_pairs:
    #         if i >= self.spec.K or j >= self.spec.K:
    #             continue
    #         
    #         center_i = centers_new[i]
    #         center_j = centers_new[j]
    #         midpoint = (center_i + center_j) / 2
    #         
    #         overlap_strength = 0.7
    #         centers_new[i] = center_i + overlap_strength * (midpoint - center_i)
    #         centers_new[j] = center_j + overlap_strength * (midpoint - center_j)
    #     
    #     return centers_new
    
    # def _generate_noise(self) -> Tuple[np.ndarray, np.ndarray]:
    #     """
    #     DEACTIVATED: Background noise generation.
    #     
    #     Original features:
    #     - Uniform box noise
    #     - t-distribution noise
    #     - Mixture noise
    #     - Corridor noise
    #     """
    #     if self.spec.noise_mode == 'replace':
    #         n_noise = int(self.spec.n_samples * self.spec.noise_ratio)
    #     elif self.spec.noise_mode == 'add':
    #         n_cluster_samples = sum(config.size for config in self.cluster_configs)
    #         if self.spec.noise_ratio >= 1.0:
    #             raise ValueError("noise_ratio must be < 1.0 when using noise_mode='add'")
    #         n_noise = int(n_cluster_samples * self.spec.noise_ratio / (1 - self.spec.noise_ratio))
    #     
    #     if n_noise == 0:
    #         return np.empty((0, self.spec.d)), np.empty(0, dtype=int)
    #     
    #     # ... (noise generation logic)
    #     
    #     return X_noise, y_noise
    
    # def _generate_corridor(self) -> Tuple[np.ndarray, np.ndarray]:
    #     """
    #     DEACTIVATED: Corridor noise between clusters.
    #     """
    #     pass
    
    # def _apply_dimension_structure(self, X: np.ndarray) -> np.ndarray:
    #     """
    #     DEACTIVATED: PCA-like variance decay across dimensions.
    #     """
    #     if self.spec.dim_mode == 'equal':
    #         return X
    #     elif self.spec.dim_mode == 'pca_like':
    #         decay = self.spec.pca_decay_rate
    #         scales = np.array([decay**i for i in range(self.spec.d)])
    #         scales = scales / np.sqrt(np.mean(scales**2))
    #         return X * scales[None, :]
    
    # def _random_rotation(self, X: np.ndarray) -> np.ndarray:
    #     """
    #     DEACTIVATED: Random orthogonal rotation.
    #     """
    #     Q = self._random_orthogonal_matrix(self.spec.d)
    #     return X @ Q.T
    
    # def _generate_missingness(self, X: np.ndarray) -> np.ndarray:
    #     """
    #     DEACTIVATED: Missing data generation.
    #     
    #     Original features:
    #     - MCAR (Missing Completely At Random)
    #     - MAR (Missing At Random)
    #     - MNAR (Missing Not At Random)
    #     - Block missingness
    #     """
    #     n, d = X.shape
    #     mask = np.zeros((n, d), dtype=bool)
    #     
    #     if self.spec.missing_mechanism == 'none':
    #         return mask
    #     
    #     # ... (missingness generation logic)
    #     
    #     return mask
    
    # def _apply_scaling(self, X: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
    #     """
    #     DEACTIVATED: Data scaling (z-score, min-max).
    #     """
    #     if self.spec.scale_method == 'none':
    #         return X.copy(), {'method': 'none'}
    #     
    #     elif self.spec.scale_method == 'zscore':
    #         scaler = StandardScaler()
    #         X_scaled = scaler.fit_transform(X)
    #         return X_scaled, {
    #             'method': 'zscore',
    #             'mean': scaler.mean_.tolist(),
    #             'std': scaler.scale_.tolist()
    #         }
    #     
    #     elif self.spec.scale_method == 'minmax':
    #         scaler = MinMaxScaler()
    #         X_scaled = scaler.fit_transform(X)
    #         return X_scaled, {
    #             'method': 'minmax',
    #             'min': scaler.data_min_.tolist(),
    #             'max': scaler.data_max_.tolist()
    #         }
    
    # def _apply_scaling_with_missing(self, X: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
    #     """
    #     DEACTIVATED: Scaling with missing data handling.
    #     """
    #     pass
    
    # def _scale_centers(self, centers: np.ndarray, scale_params: Dict[str, Any]) -> np.ndarray:
    #     """
    #     DEACTIVATED: Scale cluster centers.
    #     """
    #     pass
    
    # def _scale_covariances(self, covariances: List[np.ndarray], 
    #                       scale_params: Dict[str, Any]) -> List[np.ndarray]:
    #     """
    #     DEACTIVATED: Scale covariance matrices.
    #     """
    #     pass


def save_dataset(df: pd.DataFrame, metadata: Dict[str, Any], 
                output_path: str, save_scaled: bool = True):
    """Save dataset and metadata to files."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Save main data
    df.to_csv(f"{output_path}.csv", index=False)
    
    # DEACTIVATED: No scaled version in refactored version
    # if save_scaled and 'X_scaled_with_missing' in df.attrs:
    #     feature_cols = [c for c in df.columns if c.startswith('x')]
    #     df_scaled = df.copy()
    #     df_scaled[feature_cols] = df.attrs['X_scaled_with_missing']
    #     df_scaled.to_csv(f"{output_path}_scaled.csv", index=False)
    
    # Save metadata
    with open(f"{output_path}.json", 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"Dataset saved to {output_path}.csv")
    # if save_scaled:
    #     print(f"Scaled dataset saved to {output_path}_scaled.csv")
    print(f"Metadata saved to {output_path}.json")


def cli():
    """Command-line interface (simplified)."""
    parser = argparse.ArgumentParser(
        description='Generate simulated clustering datasets (refactored - core features only)'
    )
    
    # Core parameters only
    parser.add_argument('--n-samples', type=int, default=1000,
                       help='Total number of samples')
    parser.add_argument('--d', type=int, default=4,
                       help='Dimensionality')
    parser.add_argument('--K', type=int, default=4,
                       help='Number of clusters')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    
    parser.add_argument('--shape-mode', choices=['spherical', 'elliptical'], 
                       default='spherical',
                       help='Cluster shape mode')
    parser.add_argument('--base-variance', type=float, default=1.0,
                       help='Base variance for clusters')
    parser.add_argument('--elongation-ratio', type=float, default=3.0,
                       help='Elongation ratio for elliptical clusters')
    
    parser.add_argument('--output', type=str, required=True,
                       help='Output file path (without extension)')
    
    args = parser.parse_args()
    
    spec = SimSpec(
        n_samples=args.n_samples,
        d=args.d,
        K=args.K,
        random_state=args.seed,
        shape_mode=args.shape_mode,
        base_variance=args.base_variance,
        elongation_ratio=args.elongation_ratio,
    )
    
    generator = SimGenerator(spec)
    df, metadata = generator.generate()
    
    save_dataset(df, metadata, args.output)
    
    # Print summary
    print("\nDataset Summary:")
    print(f"  Total shape: {df.shape}")
    print(f"  Number of clusters: {spec.K}")
    print(f"  Dimensionality: {spec.d}")
    print(f"  Shape mode: {spec.shape_mode}")
    print(f"  Samples per cluster: {df['y_true'].value_counts().to_dict()}")


if __name__ == '__main__':
    cli()

# src/clustering/examples/enhanced_data.py
"""
Enhanced simulated dataset generator for clustering benchmarks.
Supports fine-grained control over dimensionality, cluster properties,
overlap, noise, and missingness.
"""

from __future__ import annotations
import argparse
import json
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Literal, Optional, Tuple, List, Dict, Any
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
class EnhancedSimSpec:
    """Complete specification for enhanced simulated dataset."""
    
    # Basic properties
    n_samples: int = 1000
    d: int = 4  # dimensionality
    K: int = 4  # number of clusters
    random_state: int = 42
    
    # Scaling (output only)
    scale_method: Literal['none', 'zscore', 'minmax'] = 'zscore'
    return_scaled: bool = False  # If True, return scaled data in main DataFrame
    
    # Dimension variance mode
    dim_mode: Literal['pca_like', 'equal'] = 'pca_like'
    pca_decay_rate: float = 0.7  # for pca_like mode
    random_rotation: bool = False
    
    # Cluster size distribution
    size_mode: Literal['balanced', 'imbalanced_factor', 'imbalanced_dirichlet'] = 'balanced'
    imbalance_factor: float = 3.0  # max/min ratio for imbalanced_factor
    dirichlet_alpha: float = 1.0  # concentration for imbalanced_dirichlet
    min_cluster_size: int = 50  # minimum samples per cluster
    
    # Cluster shape
    shape_mode: Literal['spherical', 'elliptical'] = 'spherical'
    shape_control: Literal['global', 'per_cluster'] = 'global'
    base_variance: float = 1.0
    elongation_ratio: float = 3.0  # kappa = sigma_max / sigma_min
    
    # Cluster placement
    placement: Literal['corners', 'cross', 'circle', 'line', 'random_minsep'] = 'random_minsep'
    overlap_level: Literal['low', 'medium', 'high'] = 'medium'
    min_mahalanobis_dist: float = 3.0  # for random_minsep
    
    # Background noise
    noise_ratio: float = 0.1  # fraction of total samples
    noise_type: Literal['uniform_box', 't_df', 'mixture'] = 'uniform_box'
    noise_t_df: int = 3  # degrees of freedom for t distribution
    noise_mixture_weight: float = 0.5  # uniform:t ratio for mixture
    add_corridor: bool = False  # bridge between clusters
    corridor_clusters: Tuple[int, int] = (0, 1)  # which clusters to bridge
    
    # Missingness
    missing_mechanism: Literal['none', 'MCAR', 'MAR', 'MNAR', 'block'] = 'none'
    missing_rate: float = 0.1
    mar_feature_idx: int = 0  # feature that determines MAR
    mnar_threshold: float = 0.0  # values below this are more likely missing
    block_features: List[int] = field(default_factory=list)  # features with block missingness
    
    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        # Convert tuples to lists for JSON serialization
        d['corridor_clusters'] = list(d['corridor_clusters'])
        return d


class EnhancedSimGenerator:
    """Generator for enhanced simulated clustering datasets."""
    
    def __init__(self, spec: EnhancedSimSpec):
        self.spec = spec
        self.rng = np.random.RandomState(spec.random_state)
        self.cluster_configs: List[ClusterConfig] = []
        
    def generate(self) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Generate complete dataset with all specifications."""
        
        # 1. Determine cluster sizes
        cluster_sizes = self._compute_cluster_sizes()
        
        # 2. Generate cluster centers
        centers = self._generate_centers()
        
        # 3. Generate covariance matrices
        covariances = self._generate_covariances()
        
        # 4. Store cluster configs
        for i in range(self.spec.K):
            self.cluster_configs.append(
                ClusterConfig(cluster_sizes[i], centers[i], covariances[i])
            )
        
        # 5. Generate cluster data
        X_clusters, y_clusters = self._generate_cluster_data()
        
        # 6. Generate background noise
        X_noise, y_noise = self._generate_noise()
        
        # 7. Combine data
        X_raw = np.vstack([X_clusters, X_noise])
        y_true = np.concatenate([y_clusters, y_noise])
        
        # 8. Apply dimension variance structure
        X_raw = self._apply_dimension_structure(X_raw)
        
        # 9. Optional rotation
        if self.spec.random_rotation:
            X_raw = self._random_rotation(X_raw)
        
        # 10. Generate missingness
        mask_missing = self._generate_missingness(X_raw)
        X_with_missing = X_raw.copy()
        X_with_missing[mask_missing] = np.nan
        
        # 11. Apply scaling (output stage)
        X_scaled, scale_params = self._apply_scaling(X_raw)
        
        # Scale centers and covariances using the same parameters
        centers_scaled = self._scale_centers(centers, scale_params)
        covariances_scaled = self._scale_covariances(covariances, scale_params)
        
        # 12. Create DataFrame
        feature_cols = [f'x{i}' for i in range(self.spec.d)]
        
        # Choose which data to put in main DataFrame
        if self.spec.return_scaled and self.spec.scale_method != 'none':
            # Return scaled data in main DataFrame
            df = pd.DataFrame(X_scaled, columns=feature_cols)
            df['y_true'] = y_true.astype(int)
            # Store raw data in attrs
            df.attrs['X_raw'] = X_raw
        else:
            # Return raw data in main DataFrame (default behavior)
            df = pd.DataFrame(X_raw, columns=feature_cols)
            df['y_true'] = y_true.astype(int)
            # Store scaled data in attrs
            df.attrs['X_scaled'] = X_scaled
        
        # Always create both versions for completeness
        df_scaled = pd.DataFrame(X_scaled, columns=feature_cols)
        
        # 13. Prepare metadata
        metadata = self._prepare_metadata(scale_params, centers_scaled, covariances_scaled)
        
        # Store in df.attrs for easy access
        df.attrs['metadata'] = metadata
        df.attrs['mask_missing'] = mask_missing
        df.attrs['centers_true'] = centers
        df.attrs['covariances_true'] = covariances
        
        # Store both raw and scaled data for access
        if self.spec.return_scaled and self.spec.scale_method != 'none':
            # Main DataFrame has scaled data
            if 'X_raw' not in df.attrs:
                df.attrs['X_raw'] = X_raw
        else:
            # Main DataFrame has raw data  
            if 'X_scaled' not in df.attrs:
                df.attrs['X_scaled'] = X_scaled
        
        return df, metadata
    
    def _compute_cluster_sizes(self) -> np.ndarray:
        """Compute cluster sizes based on size_mode."""
        n_cluster_samples = int(self.spec.n_samples * (1 - self.spec.noise_ratio))
        
        if self.spec.size_mode == 'balanced':
            base_size = n_cluster_samples // self.spec.K
            sizes = np.full(self.spec.K, base_size)
            # Distribute remainder
            sizes[:n_cluster_samples % self.spec.K] += 1
            
        elif self.spec.size_mode == 'imbalanced_factor':
            # Generate sizes with specified imbalance factor
            IF = self.spec.imbalance_factor
            # Use geometric progression
            r = np.power(IF, 1.0 / (self.spec.K - 1)) if self.spec.K > 1 else 1.0
            weights = np.array([r**i for i in range(self.spec.K)])
            weights = weights / weights.sum()
            sizes = (n_cluster_samples * weights).astype(int)
            
            # Ensure minimum size
            sizes = np.maximum(sizes, self.spec.min_cluster_size)
            
            # Rescale to match total
            scale = n_cluster_samples / sizes.sum()
            sizes = (sizes * scale).astype(int)
            
        elif self.spec.size_mode == 'imbalanced_dirichlet':
            alpha = np.full(self.spec.K, self.spec.dirichlet_alpha)
            weights = self.rng.dirichlet(alpha)
            sizes = (n_cluster_samples * weights).astype(int)
            
            # Ensure minimum size
            sizes = np.maximum(sizes, self.spec.min_cluster_size)
        
        else:
            raise ValueError(f"Unknown size_mode: {self.spec.size_mode}")
        
        return sizes
    
    def _generate_centers(self) -> np.ndarray:
        """Generate cluster centers based on placement mode."""
        d = self.spec.d
        K = self.spec.K
        
        if self.spec.placement == 'corners':
            # Place on hypercube corners
            centers = []
            for i in range(K):
                center = np.zeros(d)
                for j in range(d):
                    center[j] = 1 if (i >> j) & 1 else -1
                centers.append(center)
            centers = np.array(centers[:K])
            
        elif self.spec.placement == 'cross':
            # Place on coordinate axes
            centers = []
            for i in range(K):
                center = np.zeros(d)
                axis = i % d
                center[axis] = 1 if i < K // 2 else -1
                centers.append(center)
            centers = np.array(centers)
            
        elif self.spec.placement == 'circle':
            # Place on a circle in first 2 dimensions
            angles = np.linspace(0, 2*np.pi, K, endpoint=False)
            centers = np.zeros((K, d))
            radius = 3.0
            centers[:, 0] = radius * np.cos(angles)
            centers[:, 1] = radius * np.sin(angles)
            
        elif self.spec.placement == 'line':
            # Place along first dimension
            centers = np.zeros((K, d))
            centers[:, 0] = np.linspace(-3, 3, K)
            
        elif self.spec.placement == 'random_minsep':
            # Random placement with minimum separation
            centers = self._generate_separated_centers()
            
        else:
            raise ValueError(f"Unknown placement: {self.spec.placement}")
        
        # Scale based on overlap level
        scale_factor = self._get_overlap_scale()
        centers = centers * scale_factor
        
        return centers
    
    def _generate_separated_centers(self) -> np.ndarray:
        """Generate centers with minimum Mahalanobis distance."""
        d = self.spec.d
        K = self.spec.K
        min_dist = self.spec.min_mahalanobis_dist
        
        centers = []
        max_attempts = 1000
        
        # First center at origin
        centers.append(np.zeros(d))
        
        for k in range(1, K):
            for attempt in range(max_attempts):
                # Sample candidate center
                candidate = self.rng.randn(d) * 3.0
                
                # Check distance to all existing centers
                if len(centers) > 0:
                    dists = cdist([candidate], centers, metric='euclidean')[0]
                    if np.all(dists >= min_dist):
                        centers.append(candidate)
                        break
            else:
                # If failed to find separated center, place randomly
                centers.append(self.rng.randn(d) * 3.0)
        
        return np.array(centers)
    
    def _get_overlap_scale(self) -> float:
        """Get scaling factor based on overlap level."""
        overlap_scales = {
            'low': 3.0,
            'medium': 2.0,
            'high': 1.0
        }
        return overlap_scales[self.spec.overlap_level]
    
    def _generate_covariances(self) -> List[np.ndarray]:
        """Generate covariance matrices for clusters."""
        d = self.spec.d
        K = self.spec.K
        covariances = []
        
        if self.spec.shape_mode == 'spherical':
            # Isotropic covariance
            for k in range(K):
                sigma2 = self.spec.base_variance
                if self.spec.shape_control == 'per_cluster':
                    # Vary variance per cluster
                    sigma2 *= self.rng.uniform(0.5, 2.0)
                covariances.append(sigma2 * np.eye(d))
                
        elif self.spec.shape_mode == 'elliptical':
            for k in range(K):
                # Generate eigenvalues with elongation
                kappa = self.spec.elongation_ratio
                if self.spec.shape_control == 'per_cluster':
                    kappa *= self.rng.uniform(0.5, 2.0)
                
                # Geometric decay from max to min eigenvalue
                eigs = np.logspace(np.log10(kappa), 0, d)
                eigs = eigs * self.spec.base_variance
                
                # Random rotation
                Q = self._random_orthogonal_matrix(d)
                cov = Q @ np.diag(eigs) @ Q.T
                covariances.append(cov)
        
        else:
            raise ValueError(f"Unknown shape_mode: {self.spec.shape_mode}")
        
        return covariances
    
    def _random_orthogonal_matrix(self, d: int) -> np.ndarray:
        """Generate random orthogonal matrix via QR decomposition."""
        A = self.rng.randn(d, d)
        Q, R = np.linalg.qr(A)
        return Q
    
    def _generate_cluster_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """Generate data from clusters."""
        X_parts = []
        y_parts = []
        
        for k, config in enumerate(self.cluster_configs):
            X_k = self.rng.multivariate_normal(
                config.mean, config.covariance, size=config.size
            )
            y_k = np.full(config.size, k)
            X_parts.append(X_k)
            y_parts.append(y_k)
        
        X = np.vstack(X_parts)
        y = np.concatenate(y_parts)
        
        return X, y
    
    def _generate_noise(self) -> Tuple[np.ndarray, np.ndarray]:
        """Generate background noise."""
        n_noise = int(self.spec.n_samples * self.spec.noise_ratio)
        
        if n_noise == 0:
            return np.empty((0, self.spec.d)), np.empty(0, dtype=int)
        
        # Calculate dynamic bounding box from cluster centers
        centers = np.array([config.mean for config in self.cluster_configs])
        
        # Find range of cluster centers
        min_vals = centers.min(axis=0)
        max_vals = centers.max(axis=0)
        
        # Estimate maximum standard deviation across all clusters
        max_std = 0
        for config in self.cluster_configs:
            # Get maximum eigenvalue (largest variance direction)
            eigenvalues = np.linalg.eigvalsh(config.covariance)
            max_std = max(max_std, np.sqrt(eigenvalues.max()))
        
        # Expand bounding box: center range + 3*std (covers ~99.7% of data)
        margin = 3 * max_std
        min_vals = min_vals - margin
        max_vals = max_vals + margin
        
        # Calculate center and scale for t-distribution
        center_mean = centers.mean(axis=0)
        center_std = centers.std(axis=0)
        global_std = max(center_std.max(), max_std, 1.0)  # Ensure minimum scale
        
        if self.spec.noise_type == 'uniform_box':
            # Uniform in dynamically calculated bounding box
            X_noise = np.zeros((n_noise, self.spec.d))
            for dim in range(self.spec.d):
                X_noise[:, dim] = self.rng.uniform(
                    min_vals[dim], max_vals[dim], size=n_noise
                )
            
        elif self.spec.noise_type == 't_df':
            # Heavy-tailed t distribution, scaled to data range
            X_noise = self.rng.standard_t(self.spec.noise_t_df, size=(n_noise, self.spec.d))
            # Scale and shift to match data distribution
            X_noise = center_mean + X_noise * global_std * 2
            
        elif self.spec.noise_type == 'mixture':
            # Mixture of uniform and t
            n_uniform = int(n_noise * self.spec.noise_mixture_weight)
            n_t = n_noise - n_uniform
            
            # Uniform part (using dynamic bounding box)
            X_uniform = np.zeros((n_uniform, self.spec.d))
            for dim in range(self.spec.d):
                X_uniform[:, dim] = self.rng.uniform(
                    min_vals[dim], max_vals[dim], size=n_uniform
                )
            
            # t-distribution part (scaled to data range)
            X_t = self.rng.standard_t(self.spec.noise_t_df, size=(n_t, self.spec.d))
            X_t = center_mean + X_t * global_std * 2
            
            X_noise = np.vstack([X_uniform, X_t])
        
        else:
            raise ValueError(f"Unknown noise_type: {self.spec.noise_type}")
        
        y_noise = np.full(n_noise, -1)  # Label noise as -1
        
        # Optional: Add corridor
        if self.spec.add_corridor and len(self.cluster_configs) >= 2:
            X_corridor, y_corridor = self._generate_corridor()
            X_noise = np.vstack([X_noise, X_corridor])
            y_noise = np.concatenate([y_noise, y_corridor])
        
        return X_noise, y_noise
    
    def _generate_corridor(self) -> Tuple[np.ndarray, np.ndarray]:
        """Generate corridor connecting two clusters."""
        i, j = self.spec.corridor_clusters
        if i >= len(self.cluster_configs) or j >= len(self.cluster_configs):
            return np.empty((0, self.spec.d)), np.empty(0, dtype=int)
        
        c1 = self.cluster_configs[i].mean
        c2 = self.cluster_configs[j].mean
        
        n_corridor = int(self.spec.n_samples * 0.05)  # 5% in corridor
        
        # Sample along line segment
        t = self.rng.uniform(0, 1, size=n_corridor)
        X_corridor = c1[None, :] + t[:, None] * (c2 - c1)[None, :]
        
        # Add perpendicular noise
        direction = c2 - c1
        direction = direction / np.linalg.norm(direction)
        perp_noise = self.rng.randn(n_corridor, self.spec.d) * 0.2
        perp_noise = perp_noise - perp_noise @ direction[:, None] @ direction[None, :]
        X_corridor = X_corridor + perp_noise
        
        y_corridor = np.full(n_corridor, -1)
        
        return X_corridor, y_corridor
    
    def _apply_dimension_structure(self, X: np.ndarray) -> np.ndarray:
        """Apply variance structure across dimensions."""
        if self.spec.dim_mode == 'equal':
            return X
        
        elif self.spec.dim_mode == 'pca_like':
            # Apply geometric decay to variance
            decay = self.spec.pca_decay_rate
            scales = np.array([decay**i for i in range(self.spec.d)])
            scales = scales / np.sqrt(np.mean(scales**2))  # Normalize
            return X * scales[None, :]
        
        else:
            raise ValueError(f"Unknown dim_mode: {self.spec.dim_mode}")
    
    def _random_rotation(self, X: np.ndarray) -> np.ndarray:
        """Apply random orthogonal rotation."""
        Q = self._random_orthogonal_matrix(self.spec.d)
        return X @ Q.T
    
    def _generate_missingness(self, X: np.ndarray) -> np.ndarray:
        """Generate missing data mask."""
        n, d = X.shape
        mask = np.zeros((n, d), dtype=bool)
        
        if self.spec.missing_mechanism == 'none':
            return mask
        
        elif self.spec.missing_mechanism == 'MCAR':
            # Completely at random
            mask = self.rng.rand(n, d) < self.spec.missing_rate
            
        elif self.spec.missing_mechanism == 'MAR':
            # Missing depends on observed feature
            idx = self.spec.mar_feature_idx
            probs = 1 / (1 + np.exp(-X[:, idx]))  # Logistic
            probs = probs * self.spec.missing_rate / probs.mean()
            for i in range(d):
                if i != idx:
                    mask[:, i] = self.rng.rand(n) < probs
                    
        elif self.spec.missing_mechanism == 'MNAR':
            # Missing depends on value itself
            for i in range(d):
                probs = (X[:, i] < self.spec.mnar_threshold).astype(float)
                probs = probs * self.spec.missing_rate / (probs.mean() + 1e-6)
                mask[:, i] = self.rng.rand(n) < np.minimum(probs, 1.0)
                
        elif self.spec.missing_mechanism == 'block':
            # Entire features missing for some samples
            if self.spec.block_features:
                n_missing = int(n * self.spec.missing_rate)
                missing_rows = self.rng.choice(n, size=n_missing, replace=False)
                mask[np.ix_(missing_rows, self.spec.block_features)] = True
        
        return mask
    
    def _apply_scaling(self, X: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Apply scaling transformation.
        
        Returns the scaled data and scaling parameters.
        """
        if self.spec.scale_method == 'none':
            return X.copy(), {'method': 'none'}
        
        elif self.spec.scale_method == 'zscore':
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            params = {
                'method': 'zscore',
                'mean': scaler.mean_.tolist(),
                'std': scaler.scale_.tolist()
            }
            return X_scaled, params
        
        elif self.spec.scale_method == 'minmax':
            scaler = MinMaxScaler()
            X_scaled = scaler.fit_transform(X)
            params = {
                'method': 'minmax',
                'min': scaler.data_min_.tolist(),
                'max': scaler.data_max_.tolist()
            }
            return X_scaled, params
        
        else:
            raise ValueError(f"Unknown scale_method: {self.spec.scale_method}")
    
    def _scale_centers(self, centers: np.ndarray, scale_params: Dict[str, Any]) -> np.ndarray:
        """
        Apply the same scaling to cluster centers.
        
        Parameters
        ----------
        centers : np.ndarray
            Original cluster centers (K × d)
        scale_params : dict
            Scaling parameters from _apply_scaling
            
        Returns
        -------
        centers_scaled : np.ndarray
            Scaled cluster centers
        """
        method = scale_params['method']
        
        if method == 'none':
            return centers.copy()
        
        elif method == 'zscore':
            mean = np.array(scale_params['mean'])
            std = np.array(scale_params['std'])
            return (centers - mean) / std
        
        elif method == 'minmax':
            data_min = np.array(scale_params['min'])
            data_max = np.array(scale_params['max'])
            return (centers - data_min) / (data_max - data_min)
        
        else:
            raise ValueError(f"Unknown method: {method}")
    
    def _scale_covariances(self, covariances: List[np.ndarray], 
                          scale_params: Dict[str, Any]) -> List[np.ndarray]:
        """
        Apply the same scaling to covariance matrices.
        
        For z-score: Σ_scaled = Σ / (std × std^T)
        For min-max: Σ_scaled = Σ / (range × range^T)
        
        Parameters
        ----------
        covariances : list of np.ndarray
            Original covariance matrices
        scale_params : dict
            Scaling parameters
            
        Returns
        -------
        covariances_scaled : list of np.ndarray
            Scaled covariance matrices
        """
        method = scale_params['method']
        
        if method == 'none':
            return [cov.copy() for cov in covariances]
        
        elif method == 'zscore':
            std = np.array(scale_params['std'])
            scale_matrix = np.outer(std, std)
            return [cov / scale_matrix for cov in covariances]
        
        elif method == 'minmax':
            data_min = np.array(scale_params['min'])
            data_max = np.array(scale_params['max'])
            data_range = data_max - data_min
            scale_matrix = np.outer(data_range, data_range)
            return [cov / scale_matrix for cov in covariances]
        
        else:
            raise ValueError(f"Unknown method: {method}")
    
    def _prepare_metadata(self, scale_params: Dict[str, Any],
                         centers_scaled: np.ndarray,
                         covariances_scaled: List[np.ndarray]) -> Dict[str, Any]:
        """
        Prepare complete metadata dictionary.
        
        Parameters
        ----------
        scale_params : dict
            Scaling parameters
        centers_scaled : np.ndarray
            Scaled cluster centers
        covariances_scaled : list of np.ndarray
            Scaled covariance matrices
        """
        metadata = self.spec.to_dict()
        metadata['scale_params'] = scale_params
        
        # Store scaled cluster configs
        metadata['cluster_configs'] = []
        for i, config in enumerate(self.cluster_configs):
            metadata['cluster_configs'].append({
                'size': int(config.size),
                'mean': centers_scaled[i].tolist(),  # Scaled!
                'covariance': covariances_scaled[i].tolist()  # Scaled!
            })
        
        metadata['n_samples_actual'] = sum(c.size for c in self.cluster_configs) + \
                                       int(self.spec.n_samples * self.spec.noise_ratio)
        return metadata


def save_dataset(df: pd.DataFrame, metadata: Dict[str, Any], 
                 output_path: str, save_scaled: bool = True):
    """Save dataset and metadata to files."""
    output_path_obj = Path(output_path)
    output_path_obj.parent.mkdir(parents=True, exist_ok=True)
    
    # Save raw data
    df.to_csv(output_path_obj, index=False)
    
    # Save scaled version if requested
    if save_scaled and 'X_scaled' in df.attrs:
        scaled_path = output_path_obj.with_name(output_path_obj.stem + '_scaled.csv')
        df_scaled = df.copy()
        feature_cols = [c for c in df.columns if c.startswith('x')]
        df_scaled[feature_cols] = df.attrs['X_scaled']
        df_scaled.to_csv(scaled_path, index=False)
    
    # Save metadata
    meta_path = output_path_obj.with_suffix('.json')
    # Convert numpy types for JSON serialization
    metadata_json = convert_numpy_types(metadata)
    with open(meta_path, 'w') as f:
        json.dump(metadata_json, f, indent=2)
    
    # Save missing mask if present
    if 'mask_missing' in df.attrs and df.attrs['mask_missing'].any():
        mask_path = output_path_obj.with_name(output_path_obj.stem + '_mask.npy')
        np.save(mask_path, df.attrs['mask_missing'])
    
    print(f"Dataset saved to {output_path_obj}")
    print(f"Metadata saved to {meta_path}")


# CLI for single dataset generation
def cli():
    parser = argparse.ArgumentParser(
        description="Generate enhanced simulated clustering datasets"
    )
    
    # Basic params
    parser.add_argument('--n-samples', type=int, default=1000)
    parser.add_argument('--d', type=int, default=4, help='Dimensionality')
    parser.add_argument('--K', type=int, default=4, help='Number of clusters')
    parser.add_argument('--seed', type=int, default=42)
    
    # Scaling
    parser.add_argument('--scale-method', choices=['none', 'zscore', 'minmax'], 
                       default='zscore')
    
    # Dimension mode
    parser.add_argument('--dim-mode', choices=['pca_like', 'equal'], default='pca_like')
    parser.add_argument('--random-rotation', action='store_true')
    
    # Cluster size
    parser.add_argument('--size-mode', 
                       choices=['balanced', 'imbalanced_factor', 'imbalanced_dirichlet'],
                       default='balanced')
    parser.add_argument('--imbalance-factor', type=float, default=3.0)
    
    # Shape
    parser.add_argument('--shape-mode', choices=['spherical', 'elliptical'], 
                       default='spherical')
    parser.add_argument('--elongation-ratio', type=float, default=3.0)
    
    # Placement
    parser.add_argument('--placement', 
                       choices=['corners', 'cross', 'circle', 'line', 'random_minsep'],
                       default='random_minsep')
    parser.add_argument('--overlap-level', choices=['low', 'medium', 'high'],
                       default='medium')
    
    # Noise
    parser.add_argument('--noise-ratio', type=float, default=0.1)
    parser.add_argument('--noise-type', 
                       choices=['uniform_box', 't_df', 'mixture'],
                       default='uniform_box')
    
    # Missingness
    parser.add_argument('--missing-mechanism',
                       choices=['none', 'MCAR', 'MAR', 'MNAR', 'block'],
                       default='none')
    parser.add_argument('--missing-rate', type=float, default=0.1)
    
    # Output
    parser.add_argument('--output', type=str, required=True,
                       help='Output path for dataset')
    
    args = parser.parse_args()
    
    # Create specification
    spec = EnhancedSimSpec(
        n_samples=args.n_samples,
        d=args.d,
        K=args.K,
        random_state=args.seed,
        scale_method=args.scale_method,
        dim_mode=args.dim_mode,
        random_rotation=args.random_rotation,
        size_mode=args.size_mode,
        imbalance_factor=args.imbalance_factor,
        shape_mode=args.shape_mode,
        elongation_ratio=args.elongation_ratio,
        placement=args.placement,
        overlap_level=args.overlap_level,
        noise_ratio=args.noise_ratio,
        noise_type=args.noise_type,
        missing_mechanism=args.missing_mechanism,
        missing_rate=args.missing_rate,
    )
    
    # Generate dataset
    generator = EnhancedSimGenerator(spec)
    df, metadata = generator.generate()
    
    # Save
    save_dataset(df, metadata, args.output)
    
    # Print summary
    print(f"\nDataset Summary:")
    print(f"  Shape: {df.shape}")
    print(f"  Clusters: {df['y_true'].nunique() - (1 if -1 in df['y_true'].values else 0)}")
    print(f"  Noise points: {(df['y_true'] == -1).sum()}")
    print(f"  Scaling: {spec.scale_method}")


if __name__ == '__main__':
    cli()
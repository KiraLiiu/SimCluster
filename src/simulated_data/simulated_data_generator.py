# src/simulated_data/simulated_data_generator.py
"""
Enhanced Simulated Dataset Generator v3.0
==========================================

New in v3.0:
- FIX: Missing data now works correctly
- NEW: Cluster size base parameter for fine-grained control
- NEW: Flexible overlap control (percentage + pair-specific)

Last Updated: October 2025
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
class EnhancedSimSpec:
    """
    Complete specification for enhanced simulated dataset v3.0.
    
    NEW in v3.0:
    - cluster_size_base: Base size for clusters
    - overlap_level: Now accepts float (0.0-1.0) or str
    - overlap_pairs: Specify which cluster pairs overlap
    - Fixed: Missing data now works correctly
    """
    
    # Basic properties
    n_samples: int = 1000
    d: int = 4
    K: int = 4
    random_state: int = 42
    
    # Scaling
    scale_method: Literal['none', 'zscore', 'minmax'] = 'zscore'
    return_scaled: bool = False
    
    # Dimension structure
    dim_mode: Literal['pca_like', 'equal'] = 'pca_like'
    pca_decay_rate: float = 0.7
    random_rotation: bool = False
    
    # Cluster size - ENHANCED
    size_mode: Literal['balanced', 'imbalanced_factor', 'imbalanced_dirichlet'] = 'balanced'
    cluster_size_base: Optional[int] = None  # NEW: Base size for all clusters
    imbalance_factor: float = 3.0
    dirichlet_alpha: float = 1.0
    min_cluster_size: int = 50
    
    # Cluster shape
    shape_mode: Literal['spherical', 'elliptical'] = 'spherical'
    shape_control: Literal['global', 'per_cluster'] = 'global'
    base_variance: float = 1.0
    elongation_ratio: float = 3.0
    
    # Cluster placement
    placement: Literal['corners', 'cross', 'circle', 'line', 'random_minsep'] = 'random_minsep'
    
    # Overlap control - ENHANCED
    overlap_level: Union[Literal['low', 'medium', 'high'], float] = 'medium'  # NEW: Can be float 0.0-1.0
    overlap_pairs: Optional[List[Tuple[int, int]]] = None  # NEW: Specific pairs to overlap
    min_mahalanobis_dist: float = 3.0
    
    # Background noise
    noise_ratio: float = 0.1
    noise_mode: Literal['replace', 'add'] = 'replace'
    noise_type: Literal['uniform_box', 't_df', 'mixture'] = 'uniform_box'
    noise_t_df: int = 3
    noise_mixture_weight: float = 0.5
    add_corridor: bool = False
    corridor_clusters: Tuple[int, int] = (0, 1)
    
    # Missingness - FIXED
    missing_mechanism: Literal['none', 'MCAR', 'MAR', 'MNAR', 'block'] = 'none'
    missing_rate: float = 0.1
    mar_feature_idx: int = 0
    mnar_threshold: float = 0.0
    block_features: List[int] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d['corridor_clusters'] = list(d['corridor_clusters'])
        if isinstance(d['overlap_level'], float):
            d['overlap_level'] = float(d['overlap_level'])
        return d


class EnhancedSimGenerator:
    """Generator for enhanced simulated clustering datasets v3.0."""
    
    def __init__(self, spec: EnhancedSimSpec):
        self.spec = spec
        self.rng = np.random.RandomState(spec.random_state)
        self.cluster_configs: List[ClusterConfig] = []
        
    def generate(self) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Generate complete dataset with all specifications.
        
        v3.0 Changes:
        - FIXED: Missing data now correctly applied to DataFrame
        - Enhanced cluster size control
        - Flexible overlap specification
        """
        
        # 1-4: Generate cluster configurations
        cluster_sizes = self._compute_cluster_sizes()
        centers = self._generate_centers()
        covariances = self._generate_covariances()
        
        for i in range(self.spec.K):
            self.cluster_configs.append(
                ClusterConfig(cluster_sizes[i], centers[i], covariances[i])
            )
        
        # 5-7: Generate data
        X_clusters, y_clusters = self._generate_cluster_data()
        X_noise, y_noise = self._generate_noise()
        X_raw = np.vstack([X_clusters, X_noise])
        y_true = np.concatenate([y_clusters, y_noise])
        
        # 8-9: Transform
        X_raw = self._apply_dimension_structure(X_raw)
        if self.spec.random_rotation:
            X_raw = self._random_rotation(X_raw)
        
        # 10: Apply missingness - FIXED!
        mask_missing = self._generate_missingness(X_raw)
        X_with_missing = X_raw.copy()
        X_with_missing[mask_missing] = np.nan
        
        # 11: Apply scaling to data WITH missing values - FIXED!
        # We scale the non-missing values and preserve NaNs
        if self.spec.scale_method == 'none':
            X_scaled_with_missing = X_with_missing.copy()
            scale_params = {'method': 'none'}
        else:
            X_scaled_with_missing, scale_params = self._apply_scaling_with_missing(X_with_missing)
        
        # Also create scaled version of raw data (for centers/covariances)
        X_scaled_raw, _ = self._apply_scaling(X_raw)
        
        # Scale centers and covariances
        centers_scaled = self._scale_centers(centers, scale_params)
        covariances_scaled = self._scale_covariances(covariances, scale_params)
        
        # 12: Create DataFrame - FIXED!
        feature_cols = [f'x{i}' for i in range(self.spec.d)]
        
        if self.spec.return_scaled and self.spec.scale_method != 'none':
            # Return scaled data with missing values
            df = pd.DataFrame(X_scaled_with_missing, columns=feature_cols)
            df['y_true'] = y_true.astype(int)
            df.attrs['X_raw'] = X_raw
            df.attrs['X_raw_with_missing'] = X_with_missing
        else:
            # Return raw data with missing values
            df = pd.DataFrame(X_with_missing, columns=feature_cols)
            df['y_true'] = y_true.astype(int)
            df.attrs['X_scaled'] = X_scaled_raw
            df.attrs['X_scaled_with_missing'] = X_scaled_with_missing
        
        # 13: Prepare metadata
        metadata = self._prepare_metadata(scale_params, centers_scaled, covariances_scaled)
        
        # Store additional info
        df.attrs['metadata'] = metadata
        df.attrs['mask_missing'] = mask_missing
        df.attrs['centers_true'] = centers
        df.attrs['covariances_true'] = covariances
        
        return df, metadata
    
    def _compute_cluster_sizes(self) -> np.ndarray:
        """
        Compute cluster sizes with enhanced control.
        
        NEW in v3.0: cluster_size_base parameter
        """
        if self.spec.noise_mode == 'replace':
            n_cluster_samples = int(self.spec.n_samples * (1 - self.spec.noise_ratio))
        elif self.spec.noise_mode == 'add':
            n_cluster_samples = self.spec.n_samples
        else:
            raise ValueError(f"Unknown noise_mode: {self.spec.noise_mode}")
        
        # NEW: If cluster_size_base is specified, use it as the base
        if self.spec.cluster_size_base is not None:
            base_size = self.spec.cluster_size_base
            # Adjust n_cluster_samples to match K * base_size
            n_cluster_samples = base_size * self.spec.K
        
        if self.spec.size_mode == 'balanced':
            base_size = n_cluster_samples // self.spec.K
            sizes = np.full(self.spec.K, base_size)
            sizes[:n_cluster_samples % self.spec.K] += 1
            
        elif self.spec.size_mode == 'imbalanced_factor':
            IF = self.spec.imbalance_factor
            r = np.power(IF, 1.0 / (self.spec.K - 1)) if self.spec.K > 1 else 1.0
            weights = np.array([r**i for i in range(self.spec.K)])
            weights = weights / weights.sum()
            sizes = (n_cluster_samples * weights).astype(int)
            sizes = np.maximum(sizes, self.spec.min_cluster_size)
            scale = n_cluster_samples / sizes.sum()
            sizes = (sizes * scale).astype(int)
            
        elif self.spec.size_mode == 'imbalanced_dirichlet':
            alpha = np.full(self.spec.K, self.spec.dirichlet_alpha)
            weights = self.rng.dirichlet(alpha)
            sizes = (n_cluster_samples * weights).astype(int)
            sizes = np.maximum(sizes, self.spec.min_cluster_size)
        
        else:
            raise ValueError(f"Unknown size_mode: {self.spec.size_mode}")
        
        return sizes
    
    def _generate_centers(self) -> np.ndarray:
        """Generate cluster centers with flexible overlap control."""
        d = self.spec.d
        K = self.spec.K
        
        if self.spec.placement == 'corners':
            centers = []
            for i in range(K):
                center = np.zeros(d)
                for j in range(d):
                    center[j] = 1 if (i >> j) & 1 else -1
                centers.append(center)
            centers = np.array(centers[:K])
            
        elif self.spec.placement == 'cross':
            centers = []
            for i in range(K):
                center = np.zeros(d)
                axis = i % d
                center[axis] = 1 if i < K // 2 else -1
                centers.append(center)
            centers = np.array(centers)
            
        elif self.spec.placement == 'circle':
            angles = np.linspace(0, 2*np.pi, K, endpoint=False)
            centers = np.zeros((K, d))
            radius = 3.0
            centers[:, 0] = radius * np.cos(angles)
            centers[:, 1] = radius * np.sin(angles)
            
        elif self.spec.placement == 'line':
            centers = np.zeros((K, d))
            centers[:, 0] = np.linspace(-3, 3, K)
            
        elif self.spec.placement == 'random_minsep':
            centers = self._generate_separated_centers()
            
        else:
            raise ValueError(f"Unknown placement: {self.spec.placement}")
        
        # Apply overlap scaling
        scale_factor = self._get_overlap_scale()
        centers = centers * scale_factor
        
        # NEW: Apply pair-specific overlaps if specified
        if self.spec.overlap_pairs is not None:
            centers = self._apply_overlap_pairs(centers)
        
        return centers
    
    def _generate_separated_centers(self) -> np.ndarray:
        """Generate centers with minimum Mahalanobis distance."""
        d = self.spec.d
        K = self.spec.K
        min_dist = self.spec.min_mahalanobis_dist
        
        centers = []
        max_attempts = 1000
        
        centers.append(np.zeros(d))
        
        for k in range(1, K):
            for attempt in range(max_attempts):
                candidate = self.rng.randn(d) * 3.0
                
                if len(centers) > 0:
                    dists = cdist([candidate], centers, metric='euclidean')[0]
                    if np.all(dists >= min_dist):
                        centers.append(candidate)
                        break
            else:
                centers.append(self.rng.randn(d) * 3.0)
        
        return np.array(centers)
    
    def _get_overlap_scale(self) -> float:
        """
        Get scaling factor based on overlap level.
        
        NEW in v3.0: Accepts float (0.0-1.0) or str
        - 0.0 = maximum overlap (centers very close)
        - 1.0 = no overlap (centers far apart)
        """
        if isinstance(self.spec.overlap_level, str):
            overlap_scales = {
                'low': 3.0,    # Low overlap = high separation
                'medium': 2.0,
                'high': 1.0    # High overlap = low separation
            }
            return overlap_scales[self.spec.overlap_level]
        else:
            # Convert overlap percentage to scale factor
            # overlap 0.0 → scale 1.0 (high overlap)
            # overlap 1.0 → scale 4.0 (no overlap)
            overlap_pct = float(self.spec.overlap_level)
            if not 0.0 <= overlap_pct <= 1.0:
                raise ValueError(f"overlap_level must be 0.0-1.0, got {overlap_pct}")
            # Inverse relationship: more overlap → smaller scale
            return 1.0 + 3.0 * (1.0 - overlap_pct)
    
    def _apply_overlap_pairs(self, centers: np.ndarray) -> np.ndarray:
        """
        Apply specific overlap to designated cluster pairs.
        
        NEW in v3.0: overlap_pairs parameter
        
        Parameters
        ----------
        centers : np.ndarray
            Original cluster centers
            
        Returns
        -------
        centers : np.ndarray
            Modified centers with specific overlaps
        """
        centers_new = centers.copy()
        
        for i, j in self.spec.overlap_pairs:
            if i >= self.spec.K or j >= self.spec.K:
                continue
            
            # Move centers closer together
            center_i = centers_new[i]
            center_j = centers_new[j]
            
            # Calculate midpoint
            midpoint = (center_i + center_j) / 2
            
            # Move both centers towards midpoint (creates overlap)
            overlap_strength = 0.7  # 0 = no change, 1 = complete overlap
            centers_new[i] = center_i + overlap_strength * (midpoint - center_i)
            centers_new[j] = center_j + overlap_strength * (midpoint - center_j)
        
        return centers_new
    
    def _generate_covariances(self) -> List[np.ndarray]:
        """Generate covariance matrices for clusters."""
        d = self.spec.d
        K = self.spec.K
        covariances = []
        
        if self.spec.shape_mode == 'spherical':
            for k in range(K):
                sigma2 = self.spec.base_variance
                if self.spec.shape_control == 'per_cluster':
                    sigma2 *= self.rng.uniform(0.5, 2.0)
                covariances.append(sigma2 * np.eye(d))
                
        elif self.spec.shape_mode == 'elliptical':
            for k in range(K):
                kappa = self.spec.elongation_ratio
                if self.spec.shape_control == 'per_cluster':
                    kappa *= self.rng.uniform(0.5, 2.0)
                
                eigs = np.logspace(np.log10(kappa), 0, d)
                eigs = eigs * self.spec.base_variance
                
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
        """Generate background noise based on noise_mode."""
        if self.spec.noise_mode == 'replace':
            n_noise = int(self.spec.n_samples * self.spec.noise_ratio)
        elif self.spec.noise_mode == 'add':
            n_cluster_samples = sum(config.size for config in self.cluster_configs)
            if self.spec.noise_ratio >= 1.0:
                raise ValueError("noise_ratio must be < 1.0 when using noise_mode='add'")
            n_noise = int(n_cluster_samples * self.spec.noise_ratio / (1 - self.spec.noise_ratio))
        else:
            raise ValueError(f"Unknown noise_mode: {self.spec.noise_mode}")
        
        if n_noise == 0:
            return np.empty((0, self.spec.d)), np.empty(0, dtype=int)
        
        centers = np.array([config.mean for config in self.cluster_configs])
        min_vals = centers.min(axis=0)
        max_vals = centers.max(axis=0)
        
        max_std = 0
        for config in self.cluster_configs:
            eigenvalues = np.linalg.eigvalsh(config.covariance)
            max_std = max(max_std, np.sqrt(eigenvalues.max()))
        
        margin = 3 * max_std
        min_vals = min_vals - margin
        max_vals = max_vals + margin
        
        center_mean = centers.mean(axis=0)
        center_std = centers.std(axis=0)
        global_std = max(center_std.max(), max_std, 1.0)
        
        if self.spec.noise_type == 'uniform_box':
            X_noise = np.zeros((n_noise, self.spec.d))
            for dim in range(self.spec.d):
                X_noise[:, dim] = self.rng.uniform(
                    min_vals[dim], max_vals[dim], size=n_noise
                )
        
        elif self.spec.noise_type == 't_df':
            X_noise = self.rng.standard_t(self.spec.noise_t_df, size=(n_noise, self.spec.d))
            X_noise = center_mean + X_noise * global_std * 2
        
        elif self.spec.noise_type == 'mixture':
            n_uniform = int(n_noise * self.spec.noise_mixture_weight)
            n_t = n_noise - n_uniform
            
            X_uniform = np.zeros((n_uniform, self.spec.d))
            for dim in range(self.spec.d):
                X_uniform[:, dim] = self.rng.uniform(
                    min_vals[dim], max_vals[dim], size=n_uniform
                )
            
            X_t = self.rng.standard_t(self.spec.noise_t_df, size=(n_t, self.spec.d))
            X_t = center_mean + X_t * global_std * 2
            
            X_noise = np.vstack([X_uniform, X_t])
        
        else:
            raise ValueError(f"Unknown noise_type: {self.spec.noise_type}")
        
        y_noise = np.full(n_noise, -1)
        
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
        
        n_corridor = int(self.spec.n_samples * 0.05)
        
        t = self.rng.uniform(0, 1, size=n_corridor)
        X_corridor = c1[None, :] + t[:, None] * (c2 - c1)[None, :]
        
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
            decay = self.spec.pca_decay_rate
            scales = np.array([decay**i for i in range(self.spec.d)])
            scales = scales / np.sqrt(np.mean(scales**2))
            return X * scales[None, :]
        else:
            raise ValueError(f"Unknown dim_mode: {self.spec.dim_mode}")
    
    def _random_rotation(self, X: np.ndarray) -> np.ndarray:
        """Apply random orthogonal rotation."""
        Q = self._random_orthogonal_matrix(self.spec.d)
        return X @ Q.T
    
    def _generate_missingness(self, X: np.ndarray) -> np.ndarray:
        """
        Generate missing data mask.
        
        FIXED in v3.0: Now correctly generates missing patterns
        """
        n, d = X.shape
        mask = np.zeros((n, d), dtype=bool)
        
        if self.spec.missing_mechanism == 'none':
            return mask
        
        elif self.spec.missing_mechanism == 'MCAR':
            # Missing Completely At Random
            mask = self.rng.random((n, d)) < self.spec.missing_rate
            
        elif self.spec.missing_mechanism == 'MAR':
            # Missing At Random (depends on observed features)
            feat_idx = self.spec.mar_feature_idx
            threshold = np.percentile(X[:, feat_idx], 50)
            # Values above threshold have higher missing rate in other features
            for j in range(d):
                if j != feat_idx:
                    prob = np.where(X[:, feat_idx] > threshold,
                                  self.spec.missing_rate * 2,
                                  self.spec.missing_rate * 0.2)
                    mask[:, j] = self.rng.random(n) < prob
            
        elif self.spec.missing_mechanism == 'MNAR':
            # Missing Not At Random (depends on value itself)
            for j in range(d):
                # Values below threshold more likely to be missing
                prob = np.where(X[:, j] < self.spec.mnar_threshold,
                              self.spec.missing_rate * 3,
                              self.spec.missing_rate * 0.5)
                prob = np.clip(prob, 0, 1)
                mask[:, j] = self.rng.random(n) < prob
            
        elif self.spec.missing_mechanism == 'block':
            # Entire features missing for some samples
            if len(self.spec.block_features) > 0:
                n_block = int(n * self.spec.missing_rate)
                block_idx = self.rng.choice(n, n_block, replace=False)
                for feat in self.spec.block_features:
                    if feat < d:
                        mask[block_idx, feat] = True
        
        return mask
    
    def _apply_scaling(self, X: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Apply scaling to data without missing values."""
        if self.spec.scale_method == 'none':
            return X.copy(), {'method': 'none'}
        
        elif self.spec.scale_method == 'zscore':
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            return X_scaled, {
                'method': 'zscore',
                'mean': scaler.mean_.tolist(),
                'std': scaler.scale_.tolist()
            }
        
        elif self.spec.scale_method == 'minmax':
            scaler = MinMaxScaler()
            X_scaled = scaler.fit_transform(X)
            return X_scaled, {
                'method': 'minmax',
                'min': scaler.data_min_.tolist(),
                'max': scaler.data_max_.tolist()
            }
        
        else:
            raise ValueError(f"Unknown scale_method: {self.spec.scale_method}")
    
    def _apply_scaling_with_missing(self, X: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Apply scaling to data with missing values.
        
        NEW in v3.0: Properly handles NaN values during scaling
        """
        if self.spec.scale_method == 'none':
            return X.copy(), {'method': 'none'}
        
        # Fit scaler on non-missing values
        X_no_nan = X.copy()
        mask_nan = np.isnan(X)
        
        # Replace NaN with column means for fitting (won't affect final result)
        col_means = np.nanmean(X, axis=0)
        for j in range(X.shape[1]):
            X_no_nan[mask_nan[:, j], j] = col_means[j]
        
        if self.spec.scale_method == 'zscore':
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X_no_nan)
            params = {
                'method': 'zscore',
                'mean': scaler.mean_.tolist(),
                'std': scaler.scale_.tolist()
            }
        elif self.spec.scale_method == 'minmax':
            scaler = MinMaxScaler()
            X_scaled = scaler.fit_transform(X_no_nan)
            params = {
                'method': 'minmax',
                'min': scaler.data_min_.tolist(),
                'max': scaler.data_max_.tolist()
            }
        else:
            raise ValueError(f"Unknown scale_method: {self.spec.scale_method}")
        
        # Restore NaN values
        X_scaled[mask_nan] = np.nan
        
        return X_scaled, params
    
    def _scale_centers(self, centers: np.ndarray, scale_params: Dict[str, Any]) -> np.ndarray:
        """Apply same scaling to cluster centers."""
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
        """Apply same scaling to covariance matrices."""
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
        """Prepare complete metadata dictionary."""
        metadata = self.spec.to_dict()
        metadata['scale_params'] = scale_params
        metadata['cluster_configs'] = [config.to_dict() for config in self.cluster_configs]
        
        # Calculate actual sample counts
        n_cluster = sum(config.size for config in self.cluster_configs)
        if self.spec.noise_mode == 'replace':
            n_noise = int(self.spec.n_samples * self.spec.noise_ratio)
        else:
            n_noise = int(n_cluster * self.spec.noise_ratio / (1 - self.spec.noise_ratio))
        
        metadata['n_samples_actual'] = n_cluster + n_noise
        metadata['n_cluster_samples'] = n_cluster
        metadata['n_noise_samples'] = n_noise
        
        return convert_numpy_types(metadata)


def save_dataset(df: pd.DataFrame, metadata: Dict[str, Any], 
                output_path: str, save_scaled: bool = True):
    """Save dataset and metadata to files."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Save main data (with missing values if applicable)
    df.to_csv(f"{output_path}.csv", index=False)
    
    # Save scaled version if available
    if save_scaled and 'X_scaled_with_missing' in df.attrs:
        feature_cols = [c for c in df.columns if c.startswith('x')]
        df_scaled = df.copy()
        df_scaled[feature_cols] = df.attrs['X_scaled_with_missing']
        df_scaled.to_csv(f"{output_path}_scaled.csv", index=False)
    
    # Save metadata
    with open(f"{output_path}.json", 'w') as f:
        json.dump(metadata, f, indent=2)
    
    # Save missing mask if there are missing values
    if 'mask_missing' in df.attrs and df.attrs['mask_missing'].any():
        np.save(f"{output_path}_mask_missing.npy", df.attrs['mask_missing'])
    
    print(f"Dataset saved to {output_path}.csv")
    if save_scaled:
        print(f"Scaled dataset saved to {output_path}_scaled.csv")
    print(f"Metadata saved to {output_path}.json")


def cli():
    """Command-line interface."""
    parser = argparse.ArgumentParser(description='Generate simulated clustering datasets v3.0')
    
    parser.add_argument('--n-samples', type=int, default=1000)
    parser.add_argument('--d', type=int, default=4)
    parser.add_argument('--K', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    
    parser.add_argument('--scale-method', choices=['none', 'zscore', 'minmax'], default='zscore')
    parser.add_argument('--cluster-size-base', type=int, help='Base size for each cluster')
    
    parser.add_argument('--overlap-level', type=str, default='medium',
                       help='Overlap level: low/medium/high or float 0.0-1.0')
    
    parser.add_argument('--noise-ratio', type=float, default=0.1)
    parser.add_argument('--noise-mode', choices=['replace', 'add'], default='replace')
    
    parser.add_argument('--missing-mechanism', 
                       choices=['none', 'MCAR', 'MAR', 'MNAR', 'block'],
                       default='none')
    parser.add_argument('--missing-rate', type=float, default=0.1)
    
    parser.add_argument('--output', type=str, required=True)
    
    args = parser.parse_args()
    
    # Parse overlap_level (could be string or float)
    try:
        overlap_level = float(args.overlap_level)
    except ValueError:
        overlap_level = args.overlap_level
    
    spec = EnhancedSimSpec(
        n_samples=args.n_samples,
        d=args.d,
        K=args.K,
        random_state=args.seed,
        scale_method=args.scale_method,
        cluster_size_base=args.cluster_size_base,
        overlap_level=overlap_level,
        noise_ratio=args.noise_ratio,
        noise_mode=args.noise_mode,
        missing_mechanism=args.missing_mechanism,
        missing_rate=args.missing_rate,
    )
    
    generator = EnhancedSimGenerator(spec)
    df, metadata = generator.generate()
    
    save_dataset(df, metadata, args.output)
    
    # Print summary
    n_clusters = (df['y_true'] >= 0).sum()
    n_noise = (df['y_true'] == -1).sum()
    n_missing = df.isna().sum().sum() if df.isna().any().any() else 0
    
    print(f"\nDataset Summary:")
    print(f"  Total shape: {df.shape}")
    print(f"  Cluster samples: {n_clusters}")
    print(f"  Noise samples: {n_noise}")
    print(f"  Missing values: {n_missing}")
    print(f"  Noise mode: {spec.noise_mode}")


if __name__ == '__main__':
    cli()
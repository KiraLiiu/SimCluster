from flask import Flask, request, jsonify
from flask_cors import CORS
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from datetime import datetime

# Try to import yaml, but make it optional
try:
    import yaml
    YAML_AVAILABLE = True
except ImportError:
    YAML_AVAILABLE = False
    print("Warning: PyYAML not installed. YAML export will be unavailable.")
    print("Install with: pip install pyyaml")

# Add your clustering package to path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root / 'src'))

from simulated_data.simulated_data_generator import EnhancedSimSpec, EnhancedSimGenerator

app = Flask(__name__)
CORS(app)  # Enable CORS for React frontend

def convert_to_serializable(obj):
    """Convert numpy types to Python native types for JSON serialization."""
    if isinstance(obj, (np.integer, np.int64, np.int32, np.int8, np.int16)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64, np.float32, np.float16)):
        return float(obj)
    elif isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_to_serializable(value) for key, value in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [convert_to_serializable(item) for item in obj]
    else:
        return obj

def spec_to_yaml(spec: EnhancedSimSpec) -> str:
    """Convert EnhancedSimSpec to YAML config format."""
    if not YAML_AVAILABLE:
        raise ImportError("PyYAML is not installed. Install with: pip install pyyaml")
    
    config = {
        'metadata': {
            'generated_by': 'Clustering Visualizer Web App v3.0',
            'generated_at': datetime.now().isoformat(),
            'description': 'Configuration for reproducible dataset generation',
            'version': '3.0'
        },
        'dataset_config': {
            'n_samples': spec.n_samples,
            'd': spec.d,
            'K': spec.K,
            'random_state': spec.random_state,
            'scale_method': spec.scale_method,
            'dim_mode': spec.dim_mode,
            'pca_decay_rate': spec.pca_decay_rate,
            'random_rotation': spec.random_rotation,
            'size_mode': spec.size_mode,
            'imbalance_factor': spec.imbalance_factor,
            'dirichlet_alpha': spec.dirichlet_alpha,
            'cluster_size_base': spec.cluster_size_base,  # NEW v3.0
            'min_cluster_size': spec.min_cluster_size,
            'shape_mode': spec.shape_mode,
            'shape_control': spec.shape_control,
            'elongation_ratio': spec.elongation_ratio,
            'base_variance': spec.base_variance,
            'placement': spec.placement,
            'overlap_level': spec.overlap_level,  # Now supports float in v3.0
            'overlap_pairs': spec.overlap_pairs,  # NEW v3.0
            'min_mahalanobis_dist': spec.min_mahalanobis_dist,
            'noise_ratio': spec.noise_ratio,
            'noise_mode': spec.noise_mode,  # NEW v3.0
            'noise_type': spec.noise_type,
            'noise_t_df': spec.noise_t_df,
            'noise_mixture_weight': spec.noise_mixture_weight,
            'missing_mechanism': spec.missing_mechanism,  # FIXED in v3.0
            'missing_rate': spec.missing_rate,
            'mar_feature_idx': spec.mar_feature_idx,
            'mnar_threshold': spec.mnar_threshold,
            'block_features': spec.block_features
        },
        'v3_features': {
            'cluster_size_base': 'Precise control over cluster sizes',
            'overlap_level_float': 'Now accepts 0.0-1.0 percentage',
            'overlap_pairs': 'Specify which cluster pairs should overlap',
            'noise_mode': 'add or replace - control how noise is added',
            'missing_data_fix': 'Missing values now correctly applied'
        },
        'usage_instructions': {
            'python_code': f"""# Regenerate this exact dataset using Python:

from src.simulated_data.simulated_data_generator import EnhancedSimSpec, EnhancedSimGenerator

spec = EnhancedSimSpec(
    n_samples={spec.n_samples},
    d={spec.d},
    K={spec.K},
    random_state={spec.random_state},
    scale_method='{spec.scale_method}',
    dim_mode='{spec.dim_mode}',
    pca_decay_rate={spec.pca_decay_rate},
    random_rotation={spec.random_rotation},
    size_mode='{spec.size_mode}',
    imbalance_factor={spec.imbalance_factor},
    dirichlet_alpha={spec.dirichlet_alpha},
    cluster_size_base={spec.cluster_size_base},  # v3.0
    shape_mode='{spec.shape_mode}',
    shape_control='{spec.shape_control}',
    elongation_ratio={spec.elongation_ratio},
    placement='{spec.placement}',
    overlap_level={repr(spec.overlap_level)},  # v3.0: can be float
    overlap_pairs={spec.overlap_pairs},  # v3.0
    noise_ratio={spec.noise_ratio},
    noise_mode='{spec.noise_mode}',  # v3.0
    noise_type='{spec.noise_type}',
    missing_mechanism='{spec.missing_mechanism}',
    missing_rate={spec.missing_rate}
)

generator = EnhancedSimGenerator(spec)
df, metadata = generator.generate()

# Save to files
df.to_csv('data.csv', index=False)
print(f"Generated {{len(df)}} samples with {{spec.K}} clusters")
""".strip()
        }
    }
    
    return yaml.dump(config, default_flow_style=False, sort_keys=False)

@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'healthy',
        'message': 'Clustering API v3.0 is running',
        'version': '3.0'
    })

@app.route('/api/generate', methods=['POST'])
def generate_data():
    """Generate simulated clustering data based on parameters."""
    try:
        params = request.json
        
        # Parse overlap_level - can be string or float in v3.0
        overlap_level = params.get('overlap_level', 'medium')
        if isinstance(overlap_level, str) and overlap_level.replace('.', '').isdigit():
            overlap_level = float(overlap_level)
        
        # Parse overlap_pairs - NEW in v3.0
        overlap_pairs_raw = params.get('overlap_pairs', [])
        overlap_pairs = None
        if overlap_pairs_raw and len(overlap_pairs_raw) > 0:
            # Convert list of dicts to list of tuples
            overlap_pairs = [(pair['i'], pair['j']) for pair in overlap_pairs_raw]
        
        # Create specification from parameters
        spec = EnhancedSimSpec(
            n_samples=params.get('n_samples', 1000),
            d=params.get('d', 4),
            K=params.get('K', 4),
            random_state=params.get('seed', 42),
            scale_method=params.get('scale_method', 'zscore'),
            dim_mode=params.get('dim_mode', 'pca_like'),
            pca_decay_rate=params.get('pca_decay_rate', 0.7),
            random_rotation=params.get('random_rotation', False),
            size_mode=params.get('size_mode', 'balanced'),
            imbalance_factor=params.get('imbalance_factor', 3.0),
            dirichlet_alpha=params.get('dirichlet_alpha', 1.0),
            cluster_size_base=params.get('cluster_size_base', None),  # NEW v3.0
            shape_mode=params.get('shape_mode', 'spherical'),
            shape_control=params.get('shape_control', 'global'),
            elongation_ratio=params.get('elongation_ratio', 3.0),
            placement=params.get('placement', 'random_minsep'),
            overlap_level=overlap_level,  # v3.0: supports float
            overlap_pairs=overlap_pairs,  # NEW v3.0
            noise_ratio=params.get('noise_ratio', 0.1),
            noise_mode=params.get('noise_mode', 'add'),  # NEW v3.0
            noise_type=params.get('noise_type', 'uniform_box'),
            missing_mechanism=params.get('missing_mechanism', 'none'),
            missing_rate=params.get('missing_rate', 0.1),
            return_scaled=False
        )
        
        print(f"Generating data with v3.0 features:")
        print(f"  - cluster_size_base: {spec.cluster_size_base}")
        print(f"  - overlap_level: {spec.overlap_level}")
        print(f"  - overlap_pairs: {spec.overlap_pairs}")
        print(f"  - noise_mode: {spec.noise_mode}")
        
        # Generate data
        generator = EnhancedSimGenerator(spec)
        df, metadata = generator.generate()
        
        print(f"Data generated. Shape: {df.shape}")
        
        # Get feature columns
        feature_cols = [c for c in df.columns if c.startswith('x')]
        
        # Use scaled data WITH missing values if available and requested
        if spec.scale_method != 'none' and 'X_scaled_with_missing' in df.attrs:
            df_viz = df.copy()
            df_viz[feature_cols] = df.attrs['X_scaled_with_missing']  # FIXED: Use version with missing values
            print(f"Using scaled data with missing values for visualization")
        else:
            df_viz = df
            print(f"Using raw data for visualization")
        
        # For visualization, use first 2 dimensions (or PCA if d>2)
        vis_x_col = 'x0' if 'x0' in df_viz.columns else feature_cols[0]
        vis_y_col = 'x1' if 'x1' in df_viz.columns else feature_cols[1] if len(feature_cols) > 1 else feature_cols[0]
        
        # Prepare chart data - IMPORTANT: Handle NaN values properly
        chart_data = {
            'data': []
        }
        
        for _, row in df_viz.iterrows():
            x_val = row[vis_x_col]
            y_val = row[vis_y_col]
            
            # Check if either coordinate is missing
            if pd.isna(x_val) or pd.isna(y_val):
                # Skip points with missing visualization coordinates
                continue
            
            chart_data['data'].append({
                'x': float(x_val),
                'y': float(y_val),
                'cluster': int(row['y_true']),
                'is_noise': bool(row['y_true'] == -1)
            })
        
        print(f"Visualization: {len(chart_data['data'])} points (out of {len(df_viz)} total)")
        if len(chart_data['data']) < len(df_viz):
            print(f"  -> {len(df_viz) - len(chart_data['data'])} points hidden due to missing x0 or x1")
        
        # Convert metadata to serializable format
        metadata_clean = convert_to_serializable(metadata)
        
        # Ensure centers_scaled is in the metadata
        if 'centers_scaled' not in metadata_clean:
            print("Warning: centers_scaled not in metadata!")
        else:
            print(f"Centers found: {len(metadata_clean['centers_scaled'])} clusters")
        
        # Add v3.0 specific stats
        cluster_samples = (df['y_true'] >= 0).sum()
        noise_samples = (df['y_true'] == -1).sum()
        missing_values = df[feature_cols].isna().sum().sum()
        
        cluster_sizes = df[df['y_true'] >= 0]['y_true'].value_counts().sort_index().tolist()
        
        # Check how many samples have missing values in x0 or x1 (affects visualization)
        x0_missing = df['x0'].isna().sum() if 'x0' in df.columns else 0
        x1_missing = df['x1'].isna().sum() if 'x1' in df.columns else 0
        visualization_affected = len(df_viz) - len(chart_data['data'])
        
        # Ensure all values are JSON serializable
        v3_stats = {
            'cluster_samples': int(cluster_samples),
            'noise_samples': int(noise_samples),
            'missing_values': int(missing_values),
            'cluster_sizes': [int(s) for s in cluster_sizes],
            'missing_works': bool(missing_values > 0 if spec.missing_mechanism != 'none' else True),
            'x0_missing': int(x0_missing),
            'x1_missing': int(x1_missing),
            'visualization_affected': int(visualization_affected),
            'points_shown': len(chart_data['data']),
            'total_points': len(df)
        }
        
        # Build response object
        response_data = {
            'success': True,
            'chartData': chart_data,
            'metadata': metadata_clean,
            'v3_stats': v3_stats,
            'summary': {
                'total_samples': int(len(df)),
                'n_clusters': int(spec.K),
                'n_features': int(spec.d),
                'n_noise': int(noise_samples),
                'n_missing': int(missing_values)
            }
        }
        
        # Apply final serialization to catch any remaining numpy types
        response_data = convert_to_serializable(response_data)
        
        return jsonify(response_data)
    
    except Exception as e:
        import traceback
        print(f"Error generating data: {e}")
        traceback.print_exc()
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/download', methods=['POST'])
def download_data():
    """Generate data and return as CSV for download."""
    try:
        params = request.json
        
        # Parse overlap_level
        overlap_level = params.get('overlap_level', 'medium')
        if isinstance(overlap_level, str) and overlap_level.replace('.', '').isdigit():
            overlap_level = float(overlap_level)
        
        # Parse overlap_pairs
        overlap_pairs_raw = params.get('overlap_pairs', [])
        overlap_pairs = None
        if overlap_pairs_raw and len(overlap_pairs_raw) > 0:
            overlap_pairs = [(pair['i'], pair['j']) for pair in overlap_pairs_raw]
        
        spec = EnhancedSimSpec(
            n_samples=params.get('n_samples', 1000),
            d=params.get('d', 4),
            K=params.get('K', 4),
            random_state=params.get('seed', 42),
            scale_method=params.get('scale_method', 'zscore'),
            dim_mode=params.get('dim_mode', 'pca_like'),
            pca_decay_rate=params.get('pca_decay_rate', 0.7),
            random_rotation=params.get('random_rotation', False),
            size_mode=params.get('size_mode', 'balanced'),
            imbalance_factor=params.get('imbalance_factor', 3.0),
            cluster_size_base=params.get('cluster_size_base', None),  # v3.0
            shape_mode=params.get('shape_mode', 'spherical'),
            elongation_ratio=params.get('elongation_ratio', 3.0),
            placement=params.get('placement', 'random_minsep'),
            overlap_level=overlap_level,  # v3.0
            overlap_pairs=overlap_pairs,  # v3.0
            noise_ratio=params.get('noise_ratio', 0.1),
            noise_mode=params.get('noise_mode', 'add'),  # v3.0
            noise_type=params.get('noise_type', 'uniform_box'),
            missing_mechanism=params.get('missing_mechanism', 'none'),
            missing_rate=params.get('missing_rate', 0.1),
            return_scaled=False
        )
        
        generator = EnhancedSimGenerator(spec)
        df, metadata = generator.generate()
        
        feature_cols = [c for c in df.columns if c.startswith('x')]
        
        # Use scaled data WITH missing values if requested
        if spec.scale_method != 'none' and 'X_scaled_with_missing' in df.attrs:
            df_export = df.copy()
            df_export[feature_cols] = df.attrs['X_scaled_with_missing']  # FIXED
        else:
            df_export = df
        
        csv_string = df_export.to_csv(index=False)
        
        return jsonify({
            'success': True,
            'csv': csv_string,
            'filename': f'simulated_data_v3_K{spec.K}_d{spec.d}_n{spec.n_samples}_seed{spec.random_state}.csv'
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/download-config', methods=['POST'])
def download_config():
    """Generate YAML config for reproducibility."""
    if not YAML_AVAILABLE:
        return jsonify({
            'success': False,
            'error': 'PyYAML is not installed. Install with: pip install pyyaml'
        }), 500
    
    try:
        params = request.json
        
        # Parse overlap_level
        overlap_level = params.get('overlap_level', 'medium')
        if isinstance(overlap_level, str) and overlap_level.replace('.', '').isdigit():
            overlap_level = float(overlap_level)
        
        # Parse overlap_pairs
        overlap_pairs_raw = params.get('overlap_pairs', [])
        overlap_pairs = None
        if overlap_pairs_raw and len(overlap_pairs_raw) > 0:
            overlap_pairs = [(pair['i'], pair['j']) for pair in overlap_pairs_raw]
        
        spec = EnhancedSimSpec(
            n_samples=params.get('n_samples', 1000),
            d=params.get('d', 4),
            K=params.get('K', 4),
            random_state=params.get('seed', 42),
            scale_method=params.get('scale_method', 'zscore'),
            dim_mode=params.get('dim_mode', 'pca_like'),
            pca_decay_rate=params.get('pca_decay_rate', 0.7),
            random_rotation=params.get('random_rotation', False),
            size_mode=params.get('size_mode', 'balanced'),
            imbalance_factor=params.get('imbalance_factor', 3.0),
            dirichlet_alpha=params.get('dirichlet_alpha', 1.0),
            cluster_size_base=params.get('cluster_size_base', None),  # v3.0
            shape_mode=params.get('shape_mode', 'spherical'),
            shape_control=params.get('shape_control', 'global'),
            elongation_ratio=params.get('elongation_ratio', 3.0),
            placement=params.get('placement', 'random_minsep'),
            overlap_level=overlap_level,  # v3.0
            overlap_pairs=overlap_pairs,  # v3.0
            noise_ratio=params.get('noise_ratio', 0.1),
            noise_mode=params.get('noise_mode', 'add'),  # v3.0
            noise_type=params.get('noise_type', 'uniform_box'),
            missing_mechanism=params.get('missing_mechanism', 'none'),
            missing_rate=params.get('missing_rate', 0.1),
            return_scaled=False
        )
        
        generator = EnhancedSimGenerator(spec)
        df, metadata = generator.generate()
        
        feature_cols = [c for c in df.columns if c.startswith('x')]
        
        # Use scaled data WITH missing values if requested
        if spec.scale_method != 'none' and 'X_scaled_with_missing' in df.attrs:
            df_export = df.copy()
            df_export[feature_cols] = df.attrs['X_scaled_with_missing']  # FIXED
        else:
            df_export = df
        
        csv_string = df_export.to_csv(index=False)
        yaml_content = spec_to_yaml(spec)
        
        base_name = f'dataset_v3_K{spec.K}_d{spec.d}_n{spec.n_samples}_seed{spec.random_state}'
        
        return jsonify({
            'success': True,
            'csv': csv_string,
            'yaml': yaml_content,
            'csv_filename': f'{base_name}.csv',
            'yaml_filename': f'{base_name}_config.yaml',
            'base_name': base_name
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

if __name__ == '__main__':
    print("=" * 60)
    print("🚀 Clustering Data Generator API Server v3.0")
    print("=" * 60)
    print("Server running at: http://localhost:5001")
    print("Health check: http://localhost:5001/api/health")
    print("")
    print("New in v3.0:")
    print("  ✅ cluster_size_base - Precise cluster size control")
    print("  ✅ overlap_level - Now accepts 0.0-1.0 percentage")
    print("  ✅ overlap_pairs - Specify which pairs overlap")
    print("  ✅ noise_mode - 'add' or 'replace'")
    print("  ✅ Missing data bug fixed!")
    print("")
    print("Endpoints:")
    print("  POST /api/generate         - Generate data")
    print("  POST /api/download         - Download CSV")
    if YAML_AVAILABLE:
        print("  POST /api/download-config  - Download YAML config")
    else:
        print("  ⚠️  YAML endpoints disabled (install pyyaml)")
    print("=" * 60)
    print("Note: Using port 5001 (port 5000 often used by macOS AirPlay)")
    print("=" * 60)
    app.run(debug=True, port=5001, host='0.0.0.0')
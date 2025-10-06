from flask import Flask, request, jsonify
from flask_cors import CORS
import sys
from pathlib import Path
import numpy as np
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
    if isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    elif isinstance(obj, np.bool_):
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
            'generated_by': 'Clustering Visualizer Web App',
            'generated_at': datetime.now().isoformat(),
            'description': 'Configuration for reproducible dataset generation'
        },
        'dataset_config': {
            'n_samples': spec.n_samples,
            'd': spec.d,
            'K': spec.K,
            'random_state': spec.random_state,
            'scale_method': spec.scale_method,
            
            # Dimension structure
            'dim_mode': spec.dim_mode,
            'pca_decay_rate': spec.pca_decay_rate,
            'random_rotation': spec.random_rotation,
            
            # Cluster size
            'size_mode': spec.size_mode,
            'imbalance_factor': spec.imbalance_factor,
            'dirichlet_alpha': spec.dirichlet_alpha,
            'min_cluster_size': spec.min_cluster_size,
            
            # Cluster shape
            'shape_mode': spec.shape_mode,
            'shape_control': spec.shape_control,
            'elongation_ratio': spec.elongation_ratio,
            'base_variance': spec.base_variance,
            
            # Cluster placement
            'placement': spec.placement,
            'overlap_level': spec.overlap_level,
            'min_mahalanobis_dist': spec.min_mahalanobis_dist,
            
            # Background noise
            'noise_ratio': spec.noise_ratio,
            'noise_type': spec.noise_type,
            'noise_t_df': spec.noise_t_df,
            'noise_mixture_weight': spec.noise_mixture_weight,
            
            # Missing data
            'missing_mechanism': spec.missing_mechanism,
            'missing_rate': spec.missing_rate,
            'mar_feature_idx': spec.mar_feature_idx,
            'mnar_threshold': spec.mnar_threshold,
            'block_features': spec.block_features
        },
        'usage_instructions': {
            'python_code': f"""
# Regenerate this exact dataset using Python:

from simulated_data.simulated_data_generator import EnhancedSimSpec, EnhancedSimGenerator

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
    shape_mode='{spec.shape_mode}',
    shape_control='{spec.shape_control}',
    elongation_ratio={spec.elongation_ratio},
    placement='{spec.placement}',
    overlap_level='{spec.overlap_level}',
    noise_ratio={spec.noise_ratio},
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

@app.route('/api/generate', methods=['POST'])
def generate_data():
    """Generate simulated clustering data based on parameters."""
    try:
        params = request.json
        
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
            shape_mode=params.get('shape_mode', 'spherical'),
            shape_control=params.get('shape_control', 'global'),
            elongation_ratio=params.get('elongation_ratio', 3.0),
            placement=params.get('placement', 'random_minsep'),
            overlap_level=params.get('overlap_level', 'medium'),
            noise_ratio=params.get('noise_ratio', 0.1),
            noise_type=params.get('noise_type', 'uniform_box'),
            missing_mechanism=params.get('missing_mechanism', 'none'),
            missing_rate=params.get('missing_rate', 0.1),
        )
        
        # Generate data
        generator = EnhancedSimGenerator(spec)
        df, metadata = generator.generate()
        
        # Determine which data to send based on scale_method
        if spec.scale_method != 'none' and 'X_scaled' in df.attrs:
            # Use scaled data for visualization
            feature_cols = [c for c in df.columns if c.startswith('x')]
            df_to_send = df.copy()
            df_to_send[feature_cols] = df.attrs['X_scaled']
        else:
            # Use original data
            df_to_send = df
        
        # Convert DataFrame to list of dictionaries with proper type conversion
        data_records = []
        for _, row in df_to_send.iterrows():
            record = {}
            for col in df_to_send.columns:
                val = row[col]
                # Convert numpy types to native Python types
                if isinstance(val, (np.integer, np.int64, np.int32)):
                    record[col] = int(val)
                elif isinstance(val, (np.floating, np.float64, np.float32)):
                    record[col] = float(val)
                elif isinstance(val, np.bool_):
                    record[col] = bool(val)
                else:
                    record[col] = val
            data_records.append(record)
        
        # Count noise points safely
        noise_count = int((df_to_send['y_true'] == -1).sum())
        
        # Prepare response
        response = {
            'success': True,
            'data': data_records,
            'metadata': serializable_metadata,  # Already converted earlier
            'n_samples': int(len(df_to_send)),
            'n_clusters': int(spec.K),
            'n_dimensions': int(spec.d),
            'n_noise': noise_count
        }
        
        return jsonify(response)
    
    except Exception as e:
        import traceback
        error_details = traceback.format_exc()
        print(f"Error in /api/generate: {error_details}")
        return jsonify({
            'success': False,
            'error': str(e),
            'details': error_details
        }), 500

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'message': 'Clustering API is running'
    })

@app.route('/api/download', methods=['POST'])
def download_data():
    """Generate data and return as CSV for download."""
    try:
        params = request.json
        
        # Create specification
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
            shape_mode=params.get('shape_mode', 'spherical'),
            elongation_ratio=params.get('elongation_ratio', 3.0),
            placement=params.get('placement', 'random_minsep'),
            overlap_level=params.get('overlap_level', 'medium'),
            noise_ratio=params.get('noise_ratio', 0.1),
            noise_type=params.get('noise_type', 'uniform_box'),
        )
        
        # Generate data
        generator = EnhancedSimGenerator(spec)
        df, metadata = generator.generate()
        
        # Determine which data to export based on scale_method
        if spec.scale_method != 'none' and 'X_scaled' in df.attrs:
            # Export scaled data
            feature_cols = [c for c in df.columns if c.startswith('x')]
            df_export = df.copy()
            df_export[feature_cols] = df.attrs['X_scaled']
        else:
            # Export original data
            df_export = df
        
        # Convert to CSV string
        csv_string = df_export.to_csv(index=False)
        
        return jsonify({
            'success': True,
            'csv': csv_string,
            'filename': f'simulated_data_K{spec.K}_d{spec.d}_n{spec.n_samples}_seed{spec.random_state}.csv'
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
        
        # Create specification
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
            shape_mode=params.get('shape_mode', 'spherical'),
            shape_control=params.get('shape_control', 'global'),
            elongation_ratio=params.get('elongation_ratio', 3.0),
            placement=params.get('placement', 'random_minsep'),
            overlap_level=params.get('overlap_level', 'medium'),
            noise_ratio=params.get('noise_ratio', 0.1),
            noise_type=params.get('noise_type', 'uniform_box'),
            missing_mechanism=params.get('missing_mechanism', 'none'),
            missing_rate=params.get('missing_rate', 0.1),
        )
        
        # Generate YAML config
        yaml_content = spec_to_yaml(spec)
        
        return jsonify({
            'success': True,
            'yaml': yaml_content,
            'filename': f'config_K{spec.K}_d{spec.d}_n{spec.n_samples}_seed{spec.random_state}.yaml'
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/download-package', methods=['POST'])
def download_package():
    """Generate both CSV and YAML config as a package."""
    if not YAML_AVAILABLE:
        return jsonify({
            'success': False,
            'error': 'PyYAML is not installed. Install with: pip install pyyaml'
        }), 500
    
    try:
        params = request.json
        
        # Create specification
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
            shape_mode=params.get('shape_mode', 'spherical'),
            shape_control=params.get('shape_control', 'global'),
            elongation_ratio=params.get('elongation_ratio', 3.0),
            placement=params.get('placement', 'random_minsep'),
            overlap_level=params.get('overlap_level', 'medium'),
            noise_ratio=params.get('noise_ratio', 0.1),
            noise_type=params.get('noise_type', 'uniform_box'),
            missing_mechanism=params.get('missing_mechanism', 'none'),
            missing_rate=params.get('missing_rate', 0.1),
        )
        
        # Generate data
        generator = EnhancedSimGenerator(spec)
        df, metadata = generator.generate()
        
        # Determine which data to export based on scale_method
        if spec.scale_method != 'none' and 'X_scaled' in df.attrs:
            # Export scaled data
            feature_cols = [c for c in df.columns if c.startswith('x')]
            df_export = df.copy()
            df_export[feature_cols] = df.attrs['X_scaled']
        else:
            # Export original data
            df_export = df
        
        # Get CSV and YAML
        csv_string = df_export.to_csv(index=False)
        yaml_content = spec_to_yaml(spec)
        
        base_name = f'dataset_K{spec.K}_d{spec.d}_n{spec.n_samples}_seed{spec.random_state}'
        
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
    print("🚀 Clustering Data Generator API Server")
    print("=" * 60)
    print("Server running at: http://localhost:5001")
    print("Health check: http://localhost:5001/api/health")
    print("")
    print("Endpoints:")
    print("  POST /api/generate         - Generate data")
    print("  POST /api/download         - Download CSV")
    if YAML_AVAILABLE:
        print("  POST /api/download-config  - Download YAML config")
        print("  POST /api/download-package - Download both CSV + YAML")
    else:
        print("  ⚠️  YAML endpoints disabled (install pyyaml)")
    print("=" * 60)
    print("Note: Using port 5001 (port 5000 often used by macOS AirPlay)")
    print("=" * 60)
    app.run(debug=True, port=5001, host='0.0.0.0')
from flask import Flask, request, jsonify
from flask_cors import CORS
import sys
from pathlib import Path
import numpy as np

# Add your clustering package to path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root / 'src'))

from simulated_data.simulated_data_generator import EnhancedSimSpec, EnhancedSimGenerator

app = Flask(__name__)
CORS(app)  # Enable CORS for React frontend

def convert_to_serializable(obj):
    """Convert numpy types to Python native types for JSON serialization."""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_to_serializable(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_serializable(item) for item in obj]
    else:
        return obj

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
        
        # Convert DataFrame to list of dictionaries
        data_records = df.to_dict('records')
        
        # Convert metadata to serializable format
        serializable_metadata = convert_to_serializable(metadata)
        
        # Prepare response
        response = {
            'success': True,
            'data': data_records,
            'metadata': serializable_metadata,
            'n_samples': len(df),
            'n_clusters': spec.K,
            'n_dimensions': spec.d,
            'n_noise': (df['y_true'] == -1).sum()
        }
        
        return jsonify(response)
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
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
        
        # Convert to CSV string
        csv_string = df.to_csv(index=False)
        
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

if __name__ == '__main__':
    print("=" * 60)
    print("🚀 Clustering Data Generator API Server")
    print("=" * 60)
    print("Server running at: http://localhost:5000")
    print("Health check: http://localhost:5000/api/health")
    print("=" * 60)
    app.run(debug=True, port=5000, host='0.0.0.0')
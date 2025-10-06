import React, { useState, useEffect } from 'react';

const ClusteringVizApp = () => {
  // Basic parameters
  const [nSamples, setNSamples] = useState(1000);
  const [d, setD] = useState(4);
  const [K, setK] = useState(4);
  const [seed, setSeed] = useState(42);
  
  // Scaling
  const [scaleMethod, setScaleMethod] = useState('zscore');
  
  // Dimension mode
  const [dimMode, setDimMode] = useState('pca_like');
  const [pcaDecayRate, setPcaDecayRate] = useState(0.7);
  const [randomRotation, setRandomRotation] = useState(false);
  
  // Cluster size
  const [sizeMode, setSizeMode] = useState('balanced');
  const [imbalanceFactor, setImbalanceFactor] = useState(3.0);
  const [dirichletAlpha, setDirichletAlpha] = useState(1.0);
  
  // Cluster shape
  const [shapeMode, setShapeMode] = useState('spherical');
  const [shapeControl, setShapeControl] = useState('global');
  const [elongationRatio, setElongationRatio] = useState(3.0);
  
  // Cluster placement
  const [placement, setPlacement] = useState('random_minsep');
  const [overlapLevel, setOverlapLevel] = useState('medium');
  
  // Background noise
  const [noiseRatio, setNoiseRatio] = useState(0.1);
  const [noiseType, setNoiseType] = useState('uniform_box');
  
  // Missingness
  const [missingMechanism, setMissingMechanism] = useState('none');
  const [missingRate, setMissingRate] = useState(0.1);
  
  // Generated data
  const [data, setData] = useState(null);
  const [chartData, setChartData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [activeTab, setActiveTab] = useState('basic');
  const [backendStatus, setBackendStatus] = useState('checking');

  // Check backend health on mount
  useEffect(() => {
    checkBackendHealth();
  }, []);

  const checkBackendHealth = async () => {
    try {
      const response = await fetch('http://localhost:5001/api/health');
      if (response.ok) {
        setBackendStatus('connected');
      } else {
        setBackendStatus('disconnected');
      }
    } catch (error) {
      setBackendStatus('disconnected');
    }
  };

  // Initial data generation after backend check
  useEffect(() => {
    if (backendStatus !== 'checking') {
      generateData();
    }
  }, [backendStatus]);

  // Helper function to build params object
  const buildParamsObject = () => {
    return {
      n_samples: nSamples,
      d: d,
      K: K,
      seed: seed,
      scale_method: scaleMethod,
      dim_mode: dimMode,
      pca_decay_rate: pcaDecayRate,
      random_rotation: randomRotation,
      size_mode: sizeMode,
      imbalance_factor: imbalanceFactor,
      dirichlet_alpha: dirichletAlpha,
      shape_mode: shapeMode,
      shape_control: shapeControl,
      elongation_ratio: elongationRatio,
      placement: placement,
      overlap_level: overlapLevel,
      noise_ratio: noiseRatio,
      noise_type: noiseType,
      missing_mechanism: missingMechanism,
      missing_rate: missingRate,
    };
  };

  // Helper function to download a file
  const downloadFile = (content, filename, mimeType) => {
    const blob = new Blob([content], { type: mimeType });
    const url = window.URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    window.URL.revokeObjectURL(url);
    document.body.removeChild(a);
  };

  // Generate data using Python backend
  const generateDataFromBackend = async () => {
    setLoading(true);
    
    try {
      const response = await fetch('http://localhost:5001/api/generate', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify(buildParamsObject()),
      });
      
      const result = await response.json();
      
      if (!result.success) {
        throw new Error(result.error || 'Failed to generate data');
      }
      
      // Transform the data to match expected format
      const clusters = result.data
        .filter(point => point.y_true >= 0)
        .map(point => ({
          x: point.x0,
          y: point.x1,
          label: point.y_true,
          fullPoint: Object.keys(point)
            .filter(k => k.startsWith('x'))
            .map(k => point[k])
        }));
      
      const noise = result.data
        .filter(point => point.y_true === -1)
        .map(point => ({
          x: point.x0,
          y: point.x1,
          label: -1,
          fullPoint: Object.keys(point)
            .filter(k => k.startsWith('x'))
            .map(k => point[k])
        }));
      
      const centers = result.metadata.cluster_configs.map(c => c.mean);
      
      const generatedData = {
        clusters,
        noise,
        centers,
        K: result.n_clusters,
        d: result.n_dimensions,
        metadata: result.metadata
      };
      
      setData(generatedData);
      updateChartData(generatedData);
    } catch (error) {
      console.error('Error generating data:', error);
      alert(`Failed to generate data: ${error.message}\n\nMake sure the Flask server is running:\npython api/server.py`);
    }
    
    setLoading(false);
  };

  // Simple data generation function (JavaScript fallback)
  const generateSimulatedData = () => {
    const rng = seededRandom(seed);
    const clusters = [];
    const noise = [];
    
    const nClusterSamples = Math.floor(nSamples * (1 - noiseRatio));
    const clusterSizes = calculateClusterSizes(nClusterSamples, K, sizeMode, imbalanceFactor, dirichletAlpha, rng);
    const centers = generateCenters(K, d, placement, overlapLevel, rng);
    
    for (let i = 0; i < K; i++) {
      const clusterData = generateCluster(
        centers[i],
        clusterSizes[i],
        d,
        shapeMode,
        elongationRatio,
        i,
        rng
      );
      clusters.push(...clusterData);
    }
    
    const nNoise = nSamples - nClusterSamples;
    for (let i = 0; i < nNoise; i++) {
      noise.push(generateNoisePoint(d, noiseType, rng));
    }
    
    return { clusters, noise, centers, K, d };
  };

  // Generate using JavaScript fallback
  const generateDataFromJS = () => {
    setLoading(true);
    setTimeout(() => {
      const generatedData = generateSimulatedData();
      setData(generatedData);
      updateChartData(generatedData);
      setLoading(false);
    }, 500);
  };

  // Generate data
  const generateData = () => {
    if (backendStatus === 'connected') {
      generateDataFromBackend();
    } else {
      generateDataFromJS();
    }
  };

  // Helper functions for data generation
  function seededRandom(seed) {
    let state = seed;
    return {
      random: () => {
        state = (state * 9301 + 49297) % 233280;
        return state / 233280;
      },
      normal: () => {
        const u1 = Math.random();
        const u2 = Math.random();
        return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
      }
    };
  }

  function calculateClusterSizes(total, k, mode, factor, alpha, rng) {
    if (mode === 'balanced') {
      const baseSize = Math.floor(total / k);
      const sizes = Array(k).fill(baseSize);
      const remainder = total % k;
      for (let i = 0; i < remainder; i++) {
        sizes[i]++;
      }
      return sizes;
    } else if (mode === 'imbalanced_factor') {
      const r = Math.pow(factor, 1.0 / (k - 1));
      let weights = Array.from({length: k}, (_, i) => Math.pow(r, i));
      const sum = weights.reduce((a, b) => a + b, 0);
      weights = weights.map(w => w / sum);
      return weights.map(w => Math.floor(total * w));
    } else {
      let weights = Array.from({length: k}, () => Math.pow(rng.random(), alpha));
      const sum = weights.reduce((a, b) => a + b, 0);
      weights = weights.map(w => w / sum);
      return weights.map(w => Math.floor(total * w));
    }
  }

  function generateCenters(k, dim, placementMode, overlap, rng) {
    const scale = overlap === 'low' ? 3.0 : overlap === 'medium' ? 2.0 : 1.0;
    const centers = [];
    
    if (placementMode === 'random_minsep') {
      for (let i = 0; i < k; i++) {
        const center = Array.from({length: dim}, () => (rng.random() - 0.5) * 6 * scale);
        centers.push(center);
      }
    } else if (placementMode === 'circle' && dim >= 2) {
      const angles = Array.from({length: k}, (_, i) => (2 * Math.PI * i) / k);
      const radius = 3 * scale;
      for (let i = 0; i < k; i++) {
        const center = Array(dim).fill(0);
        center[0] = radius * Math.cos(angles[i]);
        center[1] = radius * Math.sin(angles[i]);
        centers.push(center);
      }
    } else {
      for (let i = 0; i < k; i++) {
        const center = Array(dim).fill(0);
        center[0] = ((i / (k - 1)) - 0.5) * 6 * scale;
        centers.push(center);
      }
    }
    
    return centers;
  }

  function generateCluster(center, size, dim, shape, elongation, label, rng) {
    const points = [];
    
    for (let i = 0; i < size; i++) {
      const point = [];
      
      if (shape === 'spherical') {
        for (let j = 0; j < dim; j++) {
          point.push(center[j] + rng.normal());
        }
      } else {
        for (let j = 0; j < dim; j++) {
          const scale = Math.pow(elongation, -j / (dim - 1));
          point.push(center[j] + rng.normal() * scale);
        }
      }
      
      points.push({x: point[0], y: point[1], label, fullPoint: point});
    }
    
    return points;
  }

  function generateNoisePoint(dim, type, rng) {
    const point = [];
    
    if (type === 'uniform_box') {
      for (let i = 0; i < dim; i++) {
        point.push((rng.random() - 0.5) * 12);
      }
    } else {
      for (let i = 0; i < dim; i++) {
        point.push(rng.normal() * 2);
      }
    }
    
    return {x: point[0], y: point[1], label: -1, fullPoint: point};
  }

  function updateChartData(generatedData) {
    if (!generatedData) return;
    
    const colors = [
      'rgb(102, 194, 165)',
      'rgb(252, 141, 98)',
      'rgb(141, 160, 203)',
      'rgb(231, 138, 195)',
      'rgb(166, 216, 84)',
      'rgb(255, 217, 47)',
      'rgb(229, 196, 148)',
      'rgb(179, 179, 179)'
    ];
    
    const datasets = [];
    
    for (let i = 0; i < generatedData.K; i++) {
      const clusterPoints = generatedData.clusters.filter(p => p.label === i);
      datasets.push({
        label: `Cluster ${i}`,
        data: clusterPoints,
        backgroundColor: colors[i % colors.length],
        pointRadius: 4,
        pointHoverRadius: 6
      });
    }
    
    if (generatedData.noise.length > 0) {
      datasets.push({
        label: 'Noise',
        data: generatedData.noise,
        backgroundColor: 'rgba(128, 128, 128, 0.3)',
        pointRadius: 3,
        pointHoverRadius: 5
      });
    }
    
    const centerPoints = generatedData.centers.map((c, i) => ({
      x: c[0],
      y: c[1],
      label: i
    }));
    
    datasets.push({
      label: 'Centers',
      data: centerPoints,
      backgroundColor: 'rgba(0, 0, 0, 1)',
      pointRadius: 8,
      pointHoverRadius: 10,
      pointStyle: 'crossRot'
    });
    
    setChartData({ datasets });
  }

  // Download CSV from client data
  const downloadCSVFromClientData = () => {
    const allPoints = [...data.clusters, ...data.noise];
    const csv = ['x0,x1,y_true'];
    
    allPoints.forEach(point => {
      csv.push(`${point.x},${point.y},${point.label}`);
    });
    
    const csvContent = csv.join('\n');
    downloadFile(csvContent, `clustering_data_K${K}_d${d}_n${nSamples}_seed${seed}.csv`, 'text/csv');
  };

  // Download data as CSV
  const downloadCSV = async () => {
    if (!data) {
      alert('Please generate data first');
      return;
    }

    if (backendStatus === 'connected') {
      try {
        const response = await fetch('http://localhost:5001/api/download', {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
          },
          body: JSON.stringify(buildParamsObject()),
        });

        const result = await response.json();
        
        if (result.success) {
          downloadFile(result.csv, result.filename, 'text/csv');
        }
      } catch (error) {
        alert('Failed to download from backend. Using client-side data instead.');
        downloadCSVFromClientData();
      }
    } else {
      downloadCSVFromClientData();
    }
  };

  // Download YAML config
  const downloadYAML = async () => {
    if (!data) {
      alert('Please generate data first');
      return;
    }

    if (backendStatus === 'connected') {
      try {
        const response = await fetch('http://localhost:5001/api/download-config', {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
          },
          body: JSON.stringify(buildParamsObject()),
        });

        const result = await response.json();
        
        if (result.success) {
          downloadFile(result.yaml, result.filename, 'text/yaml');
          alert('YAML config downloaded! Use this file to regenerate the exact same dataset with Python.');
        }
      } catch (error) {
        alert('Failed to download config. Make sure the backend is running.');
      }
    } else {
      alert('YAML config download requires the Python backend. Please start the backend server.');
    }
  };

  // Download both CSV and YAML
  const downloadPackage = async () => {
    if (!data) {
      alert('Please generate data first');
      return;
    }

    if (backendStatus === 'connected') {
      try {
        const response = await fetch('http://localhost:5001/api/download-package', {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
          },
          body: JSON.stringify(buildParamsObject()),
        });

        const result = await response.json();
        
        if (result.success) {
          // Download CSV
          downloadFile(result.csv, result.csv_filename, 'text/csv');
          
          // Download YAML with a small delay
          setTimeout(() => {
            downloadFile(result.yaml, result.yaml_filename, 'text/yaml');
          }, 500);
          
          alert(`Downloaded package:\n- ${result.csv_filename}\n- ${result.yaml_filename}\n\nUse the YAML config to regenerate this dataset in Python!`);
        }
      } catch (error) {
        alert('Failed to download package. Make sure the backend is running.');
      }
    } else {
      alert('Package download requires the Python backend. Please start the backend server.');
    }
  };

  // Custom scatter plot component
  const ScatterPlot = ({ data }) => {
    if (!data) return null;

    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    data.datasets.forEach(dataset => {
      dataset.data.forEach(point => {
        minX = Math.min(minX, point.x);
        maxX = Math.max(maxX, point.x);
        minY = Math.min(minY, point.y);
        maxY = Math.max(maxY, point.y);
      });
    });

    const padding = 1;
    minX -= padding;
    maxX += padding;
    minY -= padding;
    maxY += padding;

    const width = 800;
    const height = 600;
    const plotMargin = { top: 20, right: 20, bottom: 50, left: 60 };
    const plotWidth = width - plotMargin.left - plotMargin.right;
    const plotHeight = height - plotMargin.top - plotMargin.bottom;

    const scaleX = (x) => plotMargin.left + ((x - minX) / (maxX - minX)) * plotWidth;
    const scaleY = (y) => plotMargin.top + plotHeight - ((y - minY) / (maxY - minY)) * plotHeight;

    return (
      <svg width={width} height={height} style={{ border: '1px solid #ddd', borderRadius: '4px' }}>
        <g opacity="0.2">
          {[0, 0.25, 0.5, 0.75, 1].map((t, i) => {
            const x = scaleX(minX + t * (maxX - minX));
            const y = scaleY(minY + t * (maxY - minY));
            return (
              <g key={i}>
                <line x1={x} y1={plotMargin.top} x2={x} y2={height - plotMargin.bottom} stroke="#ccc" strokeWidth="1" />
                <line x1={plotMargin.left} y1={y} x2={width - plotMargin.right} y2={y} stroke="#ccc" strokeWidth="1" />
              </g>
            );
          })}
        </g>

        <line x1={plotMargin.left} y1={height - plotMargin.bottom} x2={width - plotMargin.right} y2={height - plotMargin.bottom} stroke="black" strokeWidth="2" />
        <line x1={plotMargin.left} y1={plotMargin.top} x2={plotMargin.left} y2={height - plotMargin.bottom} stroke="black" strokeWidth="2" />

        <text x={width / 2} y={height - 10} textAnchor="middle" fontSize="14" fontWeight="bold">Dimension 0</text>
        <text x="15" y={height / 2} textAnchor="middle" fontSize="14" fontWeight="bold" transform={`rotate(-90, 15, ${height / 2})`}>Dimension 1</text>

        {[0, 0.5, 1].map((t, i) => {
          const xVal = minX + t * (maxX - minX);
          const yVal = minY + t * (maxY - minY);
          return (
            <g key={i}>
              <text x={scaleX(xVal)} y={height - plotMargin.bottom + 20} textAnchor="middle" fontSize="12">{xVal.toFixed(1)}</text>
              <text x={plotMargin.left - 10} y={scaleY(yVal) + 4} textAnchor="end" fontSize="12">{yVal.toFixed(1)}</text>
            </g>
          );
        })}

        {data.datasets.map((dataset, datasetIdx) => (
          <g key={datasetIdx}>
            {dataset.data.map((point, pointIdx) => {
              const cx = scaleX(point.x);
              const cy = scaleY(point.y);
              
              if (dataset.label === 'Centers') {
                const size = 10;
                return (
                  <g key={pointIdx}>
                    <line x1={cx - size} y1={cy - size} x2={cx + size} y2={cy + size} stroke="black" strokeWidth="3" />
                    <line x1={cx - size} y1={cy + size} x2={cx + size} y2={cy - size} stroke="black" strokeWidth="3" />
                    <title>Center {point.label}</title>
                  </g>
                );
              } else {
                return (
                  <circle
                    key={pointIdx}
                    cx={cx}
                    cy={cy}
                    r={dataset.pointRadius || 4}
                    fill={dataset.backgroundColor}
                    opacity={0.7}
                    stroke="white"
                    strokeWidth="0.5"
                  >
                    <title>{dataset.label}: ({point.x.toFixed(2)}, {point.y.toFixed(2)})</title>
                  </circle>
                );
              }
            })}
          </g>
        ))}

        <g transform={`translate(${width - 150}, 40)`}>
          {data.datasets.map((dataset, idx) => (
            <g key={idx} transform={`translate(0, ${idx * 25})`}>
              {dataset.label === 'Centers' ? (
                <>
                  <line x1="0" y1="-5" x2="10" y2="5" stroke="black" strokeWidth="2" />
                  <line x1="0" y1="5" x2="10" y2="-5" stroke="black" strokeWidth="2" />
                </>
              ) : (
                <circle cx="5" cy="0" r="5" fill={dataset.backgroundColor} opacity="0.7" />
              )}
              <text x="20" y="4" fontSize="12">{dataset.label}</text>
            </g>
          ))}
        </g>
      </svg>
    );
  };

  const tabs = [
    { id: 'basic', label: 'Basic' },
    { id: 'dimension', label: 'Dimensions' },
    { id: 'size', label: 'Cluster Size' },
    { id: 'shape', label: 'Shape' },
    { id: 'placement', label: 'Placement' },
    { id: 'noise', label: 'Noise' },
    { id: 'missing', label: 'Missingness' }
  ];

  return (
    <div style={{ 
      fontFamily: 'Arial, sans-serif', 
      maxWidth: '1400px', 
      margin: '0 auto', 
      padding: '20px',
      backgroundColor: '#f5f5f5'
    }}>
      <h1 style={{ 
        textAlign: 'center', 
        color: '#333',
        marginBottom: '10px'
      }}>
        Simulated Clustering Data Visualizer
      </h1>
      <p style={{ 
        textAlign: 'center', 
        color: '#666',
        marginBottom: '10px'
      }}>
        Interactive tool for generating and visualizing simulated clustering datasets
      </p>
      
      {/* Backend Status Indicator */}
      <div style={{
        textAlign: 'center',
        marginBottom: '20px',
        padding: '8px',
        backgroundColor: backendStatus === 'connected' ? '#e8f5e9' : '#ffebee',
        borderRadius: '4px',
        fontSize: '14px'
      }}>
        <span style={{
          display: 'inline-block',
          width: '10px',
          height: '10px',
          borderRadius: '50%',
          backgroundColor: backendStatus === 'connected' ? '#4CAF50' : '#f44336',
          marginRight: '8px'
        }}></span>
        {backendStatus === 'connected' ? (
          <span>✅ Connected to Python Backend (using real generator)</span>
        ) : backendStatus === 'checking' ? (
          <span>🔄 Checking backend...</span>
        ) : (
          <span>⚠️ Backend disconnected (using JavaScript fallback)</span>
        )}
      </div>
      
      <div style={{ display: 'flex', gap: '20px' }}>
        {/* Control Panel */}
        <div style={{ 
          flex: '0 0 400px',
          backgroundColor: 'white',
          borderRadius: '8px',
          padding: '20px',
          boxShadow: '0 2px 4px rgba(0,0,0,0.1)',
          maxHeight: '800px',
          overflowY: 'auto'
        }}>
          <h2 style={{ marginTop: 0, color: '#333' }}>Parameters</h2>
          
          {/* Tab Navigation */}
          <div style={{ 
            display: 'flex', 
            flexWrap: 'wrap',
            gap: '5px',
            marginBottom: '20px',
            borderBottom: '2px solid #e0e0e0'
          }}>
            {tabs.map(tab => (
              <button
                key={tab.id}
                onClick={() => setActiveTab(tab.id)}
                style={{
                  padding: '8px 12px',
                  border: 'none',
                  backgroundColor: activeTab === tab.id ? '#4CAF50' : 'transparent',
                  color: activeTab === tab.id ? 'white' : '#666',
                  cursor: 'pointer',
                  borderRadius: '4px 4px 0 0',
                  fontSize: '13px',
                  fontWeight: activeTab === tab.id ? 'bold' : 'normal',
                  transition: 'all 0.3s'
                }}
              >
                {tab.label}
              </button>
            ))}
          </div>

          {/* Basic Parameters */}
          {activeTab === 'basic' && (
            <div>
              <h3 style={{ color: '#555', fontSize: '16px' }}>Basic Settings</h3>
              
              <label style={labelStyle}>
                Number of Samples: {nSamples}
                <input
                  type="range"
                  min="100"
                  max="2000"
                  step="100"
                  value={nSamples}
                  onChange={(e) => setNSamples(parseInt(e.target.value))}
                  style={sliderStyle}
                />
              </label>

              <label style={labelStyle}>
                Dimensions (d): {d}
                <input
                  type="range"
                  min="2"
                  max="20"
                  value={d}
                  onChange={(e) => setD(parseInt(e.target.value))}
                  style={sliderStyle}
                />
              </label>

              <label style={labelStyle}>
                Number of Clusters (K): {K}
                <input
                  type="range"
                  min="2"
                  max="10"
                  value={K}
                  onChange={(e) => setK(parseInt(e.target.value))}
                  style={sliderStyle}
                />
              </label>

              <label style={labelStyle}>
                Random Seed: {seed}
                <input
                  type="number"
                  value={seed}
                  onChange={(e) => setSeed(parseInt(e.target.value))}
                  style={inputStyle}
                />
              </label>

              <label style={labelStyle}>
                Scaling Method:
                <select 
                  value={scaleMethod} 
                  onChange={(e) => setScaleMethod(e.target.value)}
                  style={selectStyle}
                >
                  <option value="none">None</option>
                  <option value="zscore">Z-score</option>
                  <option value="minmax">Min-Max</option>
                </select>
              </label>
            </div>
          )}

          {/* Dimension Parameters */}
          {activeTab === 'dimension' && (
            <div>
              <h3 style={{ color: '#555', fontSize: '16px' }}>Dimension Structure</h3>
              
              <label style={labelStyle}>
                Dimension Mode:
                <select 
                  value={dimMode} 
                  onChange={(e) => setDimMode(e.target.value)}
                  style={selectStyle}
                >
                  <option value="pca_like">PCA-like (variance decay)</option>
                  <option value="equal">Equal variance</option>
                </select>
              </label>

              {dimMode === 'pca_like' && (
                <label style={labelStyle}>
                  PCA Decay Rate: {pcaDecayRate.toFixed(2)}
                  <input
                    type="range"
                    min="0.3"
                    max="0.95"
                    step="0.05"
                    value={pcaDecayRate}
                    onChange={(e) => setPcaDecayRate(parseFloat(e.target.value))}
                    style={sliderStyle}
                  />
                </label>
              )}

              <label style={checkboxLabelStyle}>
                <input
                  type="checkbox"
                  checked={randomRotation}
                  onChange={(e) => setRandomRotation(e.target.checked)}
                />
                Random Rotation
              </label>
            </div>
          )}

          {/* Size Parameters */}
          {activeTab === 'size' && (
            <div>
              <h3 style={{ color: '#555', fontSize: '16px' }}>Cluster Size Distribution</h3>
              
              <label style={labelStyle}>
                Size Mode:
                <select 
                  value={sizeMode} 
                  onChange={(e) => setSizeMode(e.target.value)}
                  style={selectStyle}
                >
                  <option value="balanced">Balanced</option>
                  <option value="imbalanced_factor">Imbalanced (factor)</option>
                  <option value="imbalanced_dirichlet">Imbalanced (Dirichlet)</option>
                </select>
              </label>

              {sizeMode === 'imbalanced_factor' && (
                <label style={labelStyle}>
                  Imbalance Factor: {imbalanceFactor.toFixed(1)}
                  <input
                    type="range"
                    min="1.0"
                    max="20.0"
                    step="0.5"
                    value={imbalanceFactor}
                    onChange={(e) => setImbalanceFactor(parseFloat(e.target.value))}
                    style={sliderStyle}
                  />
                  <small style={{ color: '#666' }}>Max/Min size ratio</small>
                </label>
              )}

              {sizeMode === 'imbalanced_dirichlet' && (
                <label style={labelStyle}>
                  Dirichlet Alpha: {dirichletAlpha.toFixed(2)}
                  <input
                    type="range"
                    min="0.1"
                    max="2.0"
                    step="0.1"
                    value={dirichletAlpha}
                    onChange={(e) => setDirichletAlpha(parseFloat(e.target.value))}
                    style={sliderStyle}
                  />
                  <small style={{ color: '#666' }}>Lower = more imbalanced</small>
                </label>
              )}
            </div>
          )}

          {/* Shape Parameters */}
          {activeTab === 'shape' && (
            <div>
              <h3 style={{ color: '#555', fontSize: '16px' }}>Cluster Shape</h3>
              
              <label style={labelStyle}>
                Shape Mode:
                <select 
                  value={shapeMode} 
                  onChange={(e) => setShapeMode(e.target.value)}
                  style={selectStyle}
                >
                  <option value="spherical">Spherical</option>
                  <option value="elliptical">Elliptical</option>
                </select>
              </label>

              {shapeMode === 'elliptical' && (
                <>
                  <label style={labelStyle}>
                    Shape Control:
                    <select 
                      value={shapeControl} 
                      onChange={(e) => setShapeControl(e.target.value)}
                      style={selectStyle}
                    >
                      <option value="global">Global (all same)</option>
                      <option value="per_cluster">Per Cluster (vary)</option>
                    </select>
                  </label>

                  <label style={labelStyle}>
                    Elongation Ratio: {elongationRatio.toFixed(1)}
                    <input
                      type="range"
                      min="1.0"
                      max="10.0"
                      step="0.5"
                      value={elongationRatio}
                      onChange={(e) => setElongationRatio(parseFloat(e.target.value))}
                      style={sliderStyle}
                    />
                    <small style={{ color: '#666' }}>σ_max / σ_min</small>
                  </label>
                </>
              )}
            </div>
          )}

          {/* Placement Parameters */}
          {activeTab === 'placement' && (
            <div>
              <h3 style={{ color: '#555', fontSize: '16px' }}>Cluster Placement</h3>
              
              <label style={labelStyle}>
                Placement Pattern:
                <select 
                  value={placement} 
                  onChange={(e) => setPlacement(e.target.value)}
                  style={selectStyle}
                >
                  <option value="random_minsep">Random (min separation)</option>
                  <option value="corners">Corners</option>
                  <option value="cross">Cross</option>
                  <option value="circle">Circle</option>
                  <option value="line">Line</option>
                </select>
              </label>

              <label style={labelStyle}>
                Overlap Level:
                <select 
                  value={overlapLevel} 
                  onChange={(e) => setOverlapLevel(e.target.value)}
                  style={selectStyle}
                >
                  <option value="low">Low (well-separated)</option>
                  <option value="medium">Medium</option>
                  <option value="high">High (overlapping)</option>
                </select>
              </label>
            </div>
          )}

          {/* Noise Parameters */}
          {activeTab === 'noise' && (
            <div>
              <h3 style={{ color: '#555', fontSize: '16px' }}>Background Noise</h3>
              
              <label style={labelStyle}>
                Noise Ratio: {(noiseRatio * 100).toFixed(0)}%
                <input
                  type="range"
                  min="0"
                  max="0.5"
                  step="0.05"
                  value={noiseRatio}
                  onChange={(e) => setNoiseRatio(parseFloat(e.target.value))}
                  style={sliderStyle}
                />
              </label>

              <label style={labelStyle}>
                Noise Type:
                <select 
                  value={noiseType} 
                  onChange={(e) => setNoiseType(e.target.value)}
                  style={selectStyle}
                >
                  <option value="uniform_box">Uniform Box</option>
                  <option value="t_df">t-distribution (heavy-tailed)</option>
                  <option value="mixture">Mixture</option>
                </select>
              </label>
            </div>
          )}

          {/* Missingness Parameters */}
          {activeTab === 'missing' && (
            <div>
              <h3 style={{ color: '#555', fontSize: '16px' }}>Missing Data</h3>
              
              <label style={labelStyle}>
                Missing Mechanism:
                <select 
                  value={missingMechanism} 
                  onChange={(e) => setMissingMechanism(e.target.value)}
                  style={selectStyle}
                >
                  <option value="none">None</option>
                  <option value="MCAR">MCAR (Completely at Random)</option>
                  <option value="MAR">MAR (At Random)</option>
                  <option value="MNAR">MNAR (Not at Random)</option>
                  <option value="block">Block (entire features)</option>
                </select>
              </label>

              {missingMechanism !== 'none' && (
                <label style={labelStyle}>
                  Missing Rate: {(missingRate * 100).toFixed(0)}%
                  <input
                    type="range"
                    min="0.05"
                    max="0.5"
                    step="0.05"
                    value={missingRate}
                    onChange={(e) => setMissingRate(parseFloat(e.target.value))}
                    style={sliderStyle}
                  />
                </label>
              )}
            </div>
          )}

          <button
            onClick={generateData}
            disabled={loading}
            style={{
              width: '100%',
              padding: '12px',
              marginTop: '20px',
              backgroundColor: loading ? '#ccc' : '#4CAF50',
              color: 'white',
              border: 'none',
              borderRadius: '4px',
              fontSize: '16px',
              fontWeight: 'bold',
              cursor: loading ? 'not-allowed' : 'pointer',
              transition: 'background-color 0.3s'
            }}
          >
            {loading ? 'Generating...' : 'Generate New Dataset'}
          </button>

          {data && (
            <div style={{ marginTop: '15px' }}>
              <h3 style={{ fontSize: '14px', color: '#555', marginBottom: '10px' }}>Export Options</h3>
              
              <button
                onClick={downloadCSV}
                style={{
                  width: '100%',
                  padding: '10px',
                  marginBottom: '8px',
                  backgroundColor: '#2196F3',
                  color: 'white',
                  border: 'none',
                  borderRadius: '4px',
                  fontSize: '14px',
                  cursor: 'pointer',
                  transition: 'background-color 0.3s'
                }}
              >
                📊 Download CSV Data
              </button>

              <button
                onClick={downloadYAML}
                style={{
                  width: '100%',
                  padding: '10px',
                  marginBottom: '8px',
                  backgroundColor: '#FF9800',
                  color: 'white',
                  border: 'none',
                  borderRadius: '4px',
                  fontSize: '14px',
                  cursor: 'pointer',
                  transition: 'background-color 0.3s'
                }}
              >
                📝 Download YAML Config
              </button>

              <button
                onClick={downloadPackage}
                style={{
                  width: '100%',
                  padding: '10px',
                  backgroundColor: '#9C27B0',
                  color: 'white',
                  border: 'none',
                  borderRadius: '4px',
                  fontSize: '14px',
                  cursor: 'pointer',
                  transition: 'background-color 0.3s'
                }}
              >
                📦 Download Both (CSV + YAML)
              </button>

              <div style={{
                marginTop: '10px',
                padding: '10px',
                backgroundColor: '#f0f0f0',
                borderRadius: '4px',
                fontSize: '12px',
                color: '#666'
              }}>
                <strong>💡 Tip:</strong> Download the YAML config to regenerate this exact dataset later using Python code!
              </div>
            </div>
          )}
        </div>

        {/* Visualization Panel */}
        <div style={{ 
          flex: 1,
          backgroundColor: 'white',
          borderRadius: '8px',
          padding: '20px',
          boxShadow: '0 2px 4px rgba(0,0,0,0.1)'
        }}>
          <h2 style={{ marginTop: 0, color: '#333' }}>Visualization (Dimensions 0 vs 1)</h2>
          
          {data && (
            <div style={{ marginBottom: '15px', padding: '10px', backgroundColor: '#f9f9f9', borderRadius: '4px' }}>
              <strong>Dataset Info:</strong><br/>
              Total samples: {data.clusters.length + data.noise.length} | 
              Clusters: {data.K} | 
              Dimensions: {data.d} | 
              Noise points: {data.noise.length}
            </div>
          )}
          
          <div style={{ height: '650px', display: 'flex', justifyContent: 'center', alignItems: 'center' }}>
            {chartData ? (
              <ScatterPlot data={chartData} />
            ) : (
              <div style={{ 
                display: 'flex', 
                alignItems: 'center', 
                justifyContent: 'center', 
                height: '100%',
                color: '#999'
              }}>
                Click "Generate New Dataset" to visualize data
              </div>
            )}
          </div>

          <div style={{ 
            marginTop: '20px', 
            padding: '15px', 
            backgroundColor: '#e3f2fd', 
            borderRadius: '4px',
            fontSize: '14px',
            lineHeight: '1.6'
          }}>
            <strong>💡 Tip:</strong> This visualization shows the first two dimensions only. 
            The actual dataset has {d} dimensions. Adjust parameters and regenerate to explore 
            different clustering scenarios.
          </div>
        </div>
      </div>
    </div>
  );
};

// Styles
const labelStyle = {
  display: 'block',
  marginBottom: '15px',
  color: '#333',
  fontSize: '14px',
  fontWeight: '500'
};

const checkboxLabelStyle = {
  display: 'flex',
  alignItems: 'center',
  gap: '8px',
  marginBottom: '15px',
  color: '#333',
  fontSize: '14px',
  cursor: 'pointer'
};

const sliderStyle = {
  width: '100%',
  marginTop: '8px',
  cursor: 'pointer'
};

const inputStyle = {
  width: '100%',
  padding: '8px',
  marginTop: '8px',
  border: '1px solid #ddd',
  borderRadius: '4px',
  fontSize: '14px'
};

const selectStyle = {
  width: '100%',
  padding: '8px',
  marginTop: '8px',
  border: '1px solid #ddd',
  borderRadius: '4px',
  fontSize: '14px',
  cursor: 'pointer'
};

export default ClusteringVizApp;
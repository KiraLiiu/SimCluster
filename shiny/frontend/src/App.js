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
  
  // Cluster size - v3.0 UPDATED
  const [sizeMode, setSizeMode] = useState('balanced');
  const [imbalanceFactor, setImbalanceFactor] = useState(3.0);
  const [dirichletAlpha, setDirichletAlpha] = useState(1.0);
  const [clusterSizeBase, setClusterSizeBase] = useState(null);  // NEW v3.0
  const [useClusterSizeBase, setUseClusterSizeBase] = useState(false);  // NEW v3.0
  
  // Cluster shape
  const [shapeMode, setShapeMode] = useState('spherical');
  const [shapeControl, setShapeControl] = useState('global');
  const [elongationRatio, setElongationRatio] = useState(3.0);
  
  // Cluster placement - v3.0 UPDATED
  const [placement, setPlacement] = useState('random_minsep');
  const [overlapMode, setOverlapMode] = useState('preset');  // NEW: 'preset' or 'percentage'
  const [overlapLevel, setOverlapLevel] = useState('medium');
  const [overlapPercentage, setOverlapPercentage] = useState(0.5);  // NEW v3.0
  const [overlapPairs, setOverlapPairs] = useState([]);  // NEW v3.0
  const [overlapPairInput, setOverlapPairInput] = useState('');  // NEW v3.0
  
  // Background noise - v3.0 UPDATED
  const [noiseRatio, setNoiseRatio] = useState(0.1);
  const [noiseMode, setNoiseMode] = useState('add');  // NEW v3.0
  const [noiseType, setNoiseType] = useState('uniform_box');
  
  // Missingness - FIXED in v3.0
  const [missingMechanism, setMissingMechanism] = useState('none');
  const [missingRate, setMissingRate] = useState(0.1);
  
  // Generated data
  const [data, setData] = useState(null);
  const [chartData, setChartData] = useState(null);
  const [v3Stats, setV3Stats] = useState(null);  // NEW v3.0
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

  const generateData = async () => {
    setLoading(true);
    try {
      // Prepare overlap_level based on mode
      const finalOverlapLevel = overlapMode === 'percentage' 
        ? overlapPercentage 
        : overlapLevel;
      
      // Prepare overlap_pairs
      const finalOverlapPairs = overlapPairs.map(pair => ({
        i: pair.i,
        j: pair.j
      }));
      
      const params = {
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
        cluster_size_base: useClusterSizeBase ? clusterSizeBase : null,  // v3.0
        shape_mode: shapeMode,
        shape_control: shapeControl,
        elongation_ratio: elongationRatio,
        placement: placement,
        overlap_level: finalOverlapLevel,  // v3.0: can be string or float
        overlap_pairs: finalOverlapPairs,  // v3.0
        noise_ratio: noiseRatio,
        noise_mode: noiseMode,  // v3.0
        noise_type: noiseType,
        missing_mechanism: missingMechanism,
        missing_rate: missingRate
      };

      const response = await fetch('http://localhost:5001/api/generate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(params)
      });

      const result = await response.json();
      
      if (result.success) {
        setData(result);
        setChartData(result.chartData);
        setV3Stats(result.v3_stats);  // v3.0
      } else {
        alert('Error: ' + result.error);
      }
    } catch (error) {
      alert('Failed to connect to backend: ' + error.message);
    }
    setLoading(false);
  };

  const downloadCSV = async () => {
    try {
      const finalOverlapLevel = overlapMode === 'percentage' 
        ? overlapPercentage 
        : overlapLevel;
      
      const finalOverlapPairs = overlapPairs.map(pair => ({
        i: pair.i,
        j: pair.j
      }));
      
      const params = {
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
        cluster_size_base: useClusterSizeBase ? clusterSizeBase : null,
        shape_mode: shapeMode,
        elongation_ratio: elongationRatio,
        placement: placement,
        overlap_level: finalOverlapLevel,
        overlap_pairs: finalOverlapPairs,
        noise_ratio: noiseRatio,
        noise_mode: noiseMode,
        noise_type: noiseType,
        missing_mechanism: missingMechanism,
        missing_rate: missingRate
      };

      const response = await fetch('http://localhost:5001/api/download-config', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(params)
      });

      const result = await response.json();
      
      if (result.success) {
        // Download CSV
        const csvBlob = new Blob([result.csv], { type: 'text/csv' });
        const csvUrl = window.URL.createObjectURL(csvBlob);
        const csvLink = document.createElement('a');
        csvLink.href = csvUrl;
        csvLink.download = result.csv_filename;
        csvLink.click();
        
        // Download YAML config
        const yamlBlob = new Blob([result.yaml], { type: 'text/yaml' });
        const yamlUrl = window.URL.createObjectURL(yamlBlob);
        const yamlLink = document.createElement('a');
        yamlLink.href = yamlUrl;
        yamlLink.download = result.yaml_filename;
        yamlLink.click();
        
        alert('Downloaded CSV and YAML config!');
      } else {
        alert('Error: ' + result.error);
      }
    } catch (error) {
      alert('Failed to download: ' + error.message);
    }
  };

  // Helper function to add overlap pair
  const addOverlapPair = () => {
    const parts = overlapPairInput.split(',').map(s => s.trim());
    if (parts.length === 2) {
      const i = parseInt(parts[0]);
      const j = parseInt(parts[1]);
      if (!isNaN(i) && !isNaN(j) && i >= 0 && i < K && j >= 0 && j < K && i !== j) {
        if (!overlapPairs.some(pair => (pair.i === i && pair.j === j) || (pair.i === j && pair.j === i))) {
          setOverlapPairs([...overlapPairs, { i, j }]);
          setOverlapPairInput('');
        } else {
          alert('This pair already exists!');
        }
      } else {
        alert('Invalid pair. Both numbers must be between 0 and K-1, and different.');
      }
    } else {
      alert('Please enter in format: i,j (e.g., 0,1)');
    }
  };

  const downloadSVG = () => {
    if (!chartData) return;
    
    const svgElement = document.querySelector('#cluster-viz-svg');
    if (!svgElement) return;
    
    const svgData = new XMLSerializer().serializeToString(svgElement);
    const blob = new Blob([svgData], { type: 'image/svg+xml' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `clustering_viz_K${K}_d${d}_seed${seed}.svg`;
    link.click();
    URL.revokeObjectURL(url);
  };

  const downloadPNG = () => {
    if (!chartData) return;
    
    const svgElement = document.querySelector('#cluster-viz-svg');
    if (!svgElement) return;
    
    const svgData = new XMLSerializer().serializeToString(svgElement);
    const canvas = document.createElement('canvas');
    const ctx = canvas.getContext('2d');
    const img = new Image();
    
    // Set canvas size to match SVG
    canvas.width = 700;
    canvas.height = 600;
    
    img.onload = () => {
      ctx.fillStyle = 'white';
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(img, 0, 0);
      
      canvas.toBlob((blob) => {
        const url = URL.createObjectURL(blob);
        const link = document.createElement('a');
        link.href = url;
        link.download = `clustering_viz_K${K}_d${d}_seed${seed}.png`;
        link.click();
        URL.revokeObjectURL(url);
      });
    };
    
    img.src = 'data:image/svg+xml;base64,' + btoa(unescape(encodeURIComponent(svgData)));
  };

  // Styling
  const labelStyle = {
    display: 'block',
    marginBottom: '15px',
    color: '#444',
    fontSize: '14px'
  };

  const sliderStyle = {
    width: '100%',
    marginTop: '5px'
  };

  const selectStyle = {
    width: '100%',
    marginTop: '5px',
    padding: '6px',
    borderRadius: '4px',
    border: '1px solid #ddd',
    fontSize: '14px'
  };

  const inputStyle = {
    width: '100%',
    marginTop: '5px',
    padding: '6px',
    borderRadius: '4px',
    border: '1px solid #ddd',
    fontSize: '14px'
  };

  const checkboxLabelStyle = {
    display: 'flex',
    alignItems: 'center',
    marginBottom: '15px',
    color: '#444',
    fontSize: '14px',
    cursor: 'pointer'
  };

  const buttonStyle = {
    padding: '12px 24px',
    fontSize: '16px',
    backgroundColor: '#4CAF50',
    color: 'white',
    border: 'none',
    borderRadius: '6px',
    cursor: 'pointer',
    width: '100%',
    marginBottom: '10px'
  };

  const tabs = [
    { id: 'basic', label: 'Basic' },
    { id: 'dimension', label: 'Dimension' },
    { id: 'size', label: 'Size' },
    { id: 'shape', label: 'Shape' },
    { id: 'placement', label: 'Placement' },
    { id: 'noise', label: 'Noise' },
    { id: 'missing', label: 'Missing' }
  ];

  return (
    <div style={{ 
      padding: '20px', 
      fontFamily: 'system-ui, -apple-system, sans-serif',
      backgroundColor: '#f5f5f5',
      minHeight: '100vh'
    }}>
      <h1 style={{ color: '#333', marginBottom: '10px' }}>
        Clustering Data Generator v3.0
      </h1>
      <p style={{ color: '#666', marginBottom: '20px' }}>
        Interactive tool for generating simulated clustering datasets
      </p>

      {/* Backend Status Badge */}
      <div style={{
        padding: '10px',
        marginBottom: '20px',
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
          <span>✅ Connected to Python Backend v3.0</span>
        ) : backendStatus === 'checking' ? (
          <span>🔄 Checking backend...</span>
        ) : (
          <span>⚠️ Backend disconnected</span>
        )}
      </div>
      
      <div style={{ display: 'flex', gap: '20px' }}>
        {/* Control Panel */}
        <div style={{ 
          flex: '0 0 450px',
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
              <p style={{ fontSize: '12px', color: '#666', marginBottom: '15px', lineHeight: '1.5' }}>
                Configure the fundamental properties of your dataset, including sample count, dimensionality, and number of clusters.
              </p>
              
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
                <small style={{ color: '#888', fontSize: '11px' }}>Total cluster samples (noise added separately)</small>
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
                <small style={{ color: '#888', fontSize: '11px' }}>Feature space dimensionality</small>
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
                <small style={{ color: '#888', fontSize: '11px' }}>True number of groups in data</small>
              </label>

              <label style={labelStyle}>
                Random Seed: {seed}
                <input
                  type="number"
                  value={seed}
                  onChange={(e) => setSeed(parseInt(e.target.value))}
                  style={inputStyle}
                />
                <small style={{ color: '#888', fontSize: '11px' }}>For reproducible results</small>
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
                <small style={{ color: '#888', fontSize: '11px' }}>Normalize features before output</small>
              </label>
            </div>
          )}

          {/* Dimension Parameters */}
          {activeTab === 'dimension' && (
            <div>
              <h3 style={{ color: '#555', fontSize: '16px' }}>Dimension Structure</h3>
              
              <p style={{ fontSize: '12px', color: '#666', marginBottom: '15px', lineHeight: '1.5' }}>
                Configure how variance is distributed across dimensions. PCA-like structure mimics real-world data where some dimensions are more informative.
              </p>
              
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
                <small style={{ color: '#888', fontSize: '11px', display: 'block', marginTop: '4px' }}>
                  {dimMode === 'pca_like' ? 'Variance decreases across dimensions' : 'All dimensions equally important'}
                </small>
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

          {/* Size Parameters - v3.0 UPDATED */}
          {activeTab === 'size' && (
            <div>
              <h3 style={{ color: '#555', fontSize: '16px' }}>
                Cluster Size Distribution
                <span style={{ 
                  backgroundColor: '#4CAF50', 
                  color: 'white', 
                  padding: '2px 6px', 
                  borderRadius: '3px', 
                  fontSize: '11px',
                  marginLeft: '8px'
                }}>v3.0</span>
              </h3>
              
              {/* NEW v3.0: Cluster Size Base */}
              <div style={{ 
                backgroundColor: '#e8f5e9', 
                padding: '12px', 
                borderRadius: '4px',
                marginBottom: '15px'
              }}>
                <label style={checkboxLabelStyle}>
                  <input
                    type="checkbox"
                    checked={useClusterSizeBase}
                    onChange={(e) => setUseClusterSizeBase(e.target.checked)}
                  />
                  <strong>Use Cluster Size Base (NEW!)</strong>
                </label>
                {useClusterSizeBase && (
                  <label style={labelStyle}>
                    Base Size per Cluster: {clusterSizeBase || Math.floor(nSamples / K)}
                    <input
                      type="range"
                      min={Math.floor(nSamples / (K * 2))}
                      max={Math.floor(nSamples / K) * 2}
                      value={clusterSizeBase || Math.floor(nSamples / K)}
                      onChange={(e) => setClusterSizeBase(parseInt(e.target.value))}
                      style={sliderStyle}
                    />
                    <small style={{ color: '#666', display: 'block', marginTop: '4px' }}>
                      Each cluster will have exactly this many samples
                    </small>
                  </label>
                )}
              </div>
              
              <label style={labelStyle}>
                Size Mode:
                <select 
                  value={sizeMode} 
                  onChange={(e) => setSizeMode(e.target.value)}
                  style={selectStyle}
                  disabled={useClusterSizeBase}
                >
                  <option value="balanced">Balanced</option>
                  <option value="imbalanced_factor">Imbalanced (factor)</option>
                  <option value="imbalanced_dirichlet">Imbalanced (Dirichlet)</option>
                </select>
                <small style={{ color: '#888', fontSize: '11px', display: 'block', marginTop: '4px' }}>
                  {sizeMode === 'balanced' && 'All clusters have equal size'}
                  {sizeMode === 'imbalanced_factor' && 'Geometric progression of sizes'}
                  {sizeMode === 'imbalanced_dirichlet' && 'Random size variation'}
                </small>
              </label>

              {sizeMode === 'imbalanced_factor' && !useClusterSizeBase && (
                <label style={labelStyle}>
                  Imbalance Factor: {imbalanceFactor.toFixed(1)}
                  <input
                    type="range"
                    min="1.5"
                    max="10.0"
                    step="0.5"
                    value={imbalanceFactor}
                    onChange={(e) => setImbalanceFactor(parseFloat(e.target.value))}
                    style={sliderStyle}
                  />
                </label>
              )}

              {sizeMode === 'imbalanced_dirichlet' && !useClusterSizeBase && (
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
                </label>
              )}
            </div>
          )}

          {/* Shape Parameters */}
          {activeTab === 'shape' && (
            <div>
              <h3 style={{ color: '#555', fontSize: '16px' }}>Cluster Shape</h3>
              
              <p style={{ fontSize: '12px', color: '#666', marginBottom: '15px', lineHeight: '1.5' }}>
                Control cluster geometry. Spherical clusters are easier to find, elongated clusters test algorithm flexibility.
              </p>
              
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
                <small style={{ color: '#888', fontSize: '11px', display: 'block', marginTop: '4px' }}>
                  {shapeMode === 'spherical' ? 'Round, isotropic clusters' : 'Elongated, anisotropic clusters'}
                </small>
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
                      <option value="global">Global</option>
                      <option value="per_cluster">Per Cluster</option>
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

          {/* Placement Parameters - v3.0 UPDATED */}
          {activeTab === 'placement' && (
            <div>
              <h3 style={{ color: '#555', fontSize: '16px' }}>
                Cluster Placement & Overlap
                <span style={{ 
                  backgroundColor: '#4CAF50', 
                  color: 'white', 
                  padding: '2px 6px', 
                  borderRadius: '3px', 
                  fontSize: '11px',
                  marginLeft: '8px'
                }}>v3.0</span>
              </h3>
              
              <p style={{ fontSize: '12px', color: '#666', marginBottom: '15px', lineHeight: '1.5' }}>
                Control where clusters are positioned and how much they overlap. Lower overlap = easier clustering task.
              </p>
              
              <label style={labelStyle}>
                Placement Pattern:
                <select 
                  value={placement} 
                  onChange={(e) => setPlacement(e.target.value)}
                  style={selectStyle}
                >
                  <option value="random_minsep">Random (min separation)</option>
                  <option value="corners">Corners</option>
                  <option value="circle">Circle</option>
                  <option value="line">Line</option>
                </select>
                <small style={{ color: '#888', fontSize: '11px', display: 'block', marginTop: '4px' }}>
                  Spatial arrangement of cluster centers
                </small>
              </label>

              {/* NEW v3.0: Overlap Mode Selection */}
              <div style={{ 
                backgroundColor: '#e8f5e9', 
                padding: '12px', 
                borderRadius: '4px',
                marginBottom: '15px'
              }}>
                <label style={labelStyle}>
                  <strong>Overlap Control Mode (NEW!):</strong>
                  <select 
                    value={overlapMode} 
                    onChange={(e) => setOverlapMode(e.target.value)}
                    style={selectStyle}
                  >
                    <option value="preset">Preset Levels (low/medium/high)</option>
                    <option value="percentage">Percentage (0.0-1.0)</option>
                  </select>
                </label>

                {overlapMode === 'preset' ? (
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
                ) : (
                  <label style={labelStyle}>
                    Overlap Percentage: {(overlapPercentage * 100).toFixed(0)}%
                    <input
                      type="range"
                      min="0"
                      max="1"
                      step="0.05"
                      value={overlapPercentage}
                      onChange={(e) => setOverlapPercentage(parseFloat(e.target.value))}
                      style={sliderStyle}
                    />
                    <small style={{ color: '#666', display: 'block', marginTop: '4px' }}>
                      0% = well-separated, 100% = completely overlapping
                    </small>
                  </label>
                )}
              </div>

              {/* NEW v3.0: Overlap Pairs */}
              <div style={{ 
                backgroundColor: '#e3f2fd', 
                padding: '12px', 
                borderRadius: '4px',
                marginBottom: '15px'
              }}>
                <label style={{ ...labelStyle, marginBottom: '8px' }}>
                  <strong>Overlap Pairs (NEW!):</strong>
                </label>
                <div style={{ display: 'flex', gap: '5px', marginBottom: '8px' }}>
                  <input
                    type="text"
                    value={overlapPairInput}
                    onChange={(e) => setOverlapPairInput(e.target.value)}
                    placeholder="e.g., 0,1"
                    style={{ ...inputStyle, flex: 1, marginTop: 0 }}
                    onKeyPress={(e) => {
                      if (e.key === 'Enter') {
                        addOverlapPair();
                      }
                    }}
                  />
                  <button
                    onClick={addOverlapPair}
                    style={{
                      padding: '6px 12px',
                      backgroundColor: '#2196F3',
                      color: 'white',
                      border: 'none',
                      borderRadius: '4px',
                      cursor: 'pointer',
                      fontSize: '12px'
                    }}
                  >
                    Add
                  </button>
                </div>
                <small style={{ color: '#666', display: 'block', marginBottom: '8px' }}>
                  Specify which cluster pairs should overlap (e.g., "0,1" for clusters 0 and 1)
                </small>
                
                {overlapPairs.length > 0 && (
                  <div style={{ marginTop: '10px' }}>
                    <div style={{ fontSize: '13px', fontWeight: 'bold', marginBottom: '5px' }}>
                      Current Pairs:
                    </div>
                    {overlapPairs.map((pair, index) => (
                      <div
                        key={index}
                        style={{
                          display: 'flex',
                          alignItems: 'center',
                          justifyContent: 'space-between',
                          padding: '4px 8px',
                          backgroundColor: 'white',
                          borderRadius: '3px',
                          marginBottom: '4px',
                          fontSize: '13px'
                        }}
                      >
                        <span>Clusters {pair.i} ↔ {pair.j}</span>
                        <button
                          onClick={() => removeOverlapPair(index)}
                          style={{
                            padding: '2px 6px',
                            backgroundColor: '#f44336',
                            color: 'white',
                            border: 'none',
                            borderRadius: '3px',
                            cursor: 'pointer',
                            fontSize: '11px'
                          }}
                        >
                          Remove
                        </button>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </div>
          )}

          {/* Noise Parameters - v3.0 UPDATED */}
          {activeTab === 'noise' && (
            <div>
              <h3 style={{ color: '#555', fontSize: '16px' }}>
                Background Noise
                <span style={{ 
                  backgroundColor: '#4CAF50', 
                  color: 'white', 
                  padding: '2px 6px', 
                  borderRadius: '3px', 
                  fontSize: '11px',
                  marginLeft: '8px'
                }}>v3.0</span>
              </h3>
              <p style={{ fontSize: '12px', color: '#666', marginBottom: '15px', lineHeight: '1.5' }}>
                Add background noise to test algorithm robustness. Choose between adding noise on top or replacing cluster samples.
              </p>
              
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
                <small style={{ color: '#888', fontSize: '11px' }}>Proportion of noise samples</small>
              </label>

              {/* NEW v3.0: Noise Mode */}
              <div style={{ 
                backgroundColor: '#e8f5e9', 
                padding: '12px', 
                borderRadius: '4px',
                marginBottom: '15px'
              }}>
                <label style={labelStyle}>
                  <strong>Noise Mode (NEW!):</strong>
                  <select 
                    value={noiseMode} 
                    onChange={(e) => setNoiseMode(e.target.value)}
                    style={selectStyle}
                  >
                    <option value="add">Add (noise on top of clusters)</option>
                    <option value="replace">Replace (noise replaces some cluster samples)</option>
                  </select>
                </label>
                <small style={{ color: '#666', display: 'block', marginTop: '4px' }}>
                  {noiseMode === 'add' 
                    ? `Add mode: Total ≈ ${nSamples} + ${Math.floor(nSamples * noiseRatio / (1 - noiseRatio))} = ${nSamples + Math.floor(nSamples * noiseRatio / (1 - noiseRatio))}`
                    : `Replace mode: Total = ${nSamples} (fixed)`
                  }
                </small>
              </div>

              <label style={labelStyle}>
                Noise Type:
                <select 
                  value={noiseType} 
                  onChange={(e) => setNoiseType(e.target.value)}
                  style={selectStyle}
                >
                  <option value="uniform_box">Uniform (bounding box)</option>
                  <option value="t_df">Student-t (heavy-tailed)</option>
                  <option value="mixture">Mixture (uniform + t)</option>
                </select>
                <small style={{ color: '#888', fontSize: '11px', display: 'block', marginTop: '4px' }}>
                  Distribution of background noise
                </small>
              </label>
            </div>
          )}

          {/* Missing Data Parameters - FIXED in v3.0 */}
          {activeTab === 'missing' && (
            <div>
              <h3 style={{ color: '#555', fontSize: '16px' }}>
                Missing Data
                <span style={{ 
                  backgroundColor: '#FF9800', 
                  color: 'white', 
                  padding: '2px 6px', 
                  borderRadius: '3px', 
                  fontSize: '11px',
                  marginLeft: '8px'
                }}>FIXED</span>
              </h3>
              
              <div style={{ 
                backgroundColor: '#fff3e0', 
                padding: '10px', 
                borderRadius: '4px',
                marginBottom: '15px',
                fontSize: '13px',
                color: '#e65100'
              }}>
                ⚠️ <strong>v3.0 Fix:</strong> Missing data now correctly appears in the dataset!
              </div>
              
              <p style={{ fontSize: '12px', color: '#666', marginBottom: '15px', lineHeight: '1.5' }}>
                Simulate missing values in features to test imputation methods. Missing values are at the feature level, not sample level.
              </p>
              
              <label style={labelStyle}>
                Missing Mechanism:
                <select 
                  value={missingMechanism} 
                  onChange={(e) => setMissingMechanism(e.target.value)}
                  style={selectStyle}
                >
                  <option value="none">None</option>
                  <option value="MCAR">MCAR (Missing Completely at Random)</option>
                  <option value="MAR">MAR (Missing at Random)</option>
                  <option value="MNAR">MNAR (Missing Not at Random)</option>
                  <option value="block">Block (specific features)</option>
                </select>
                <small style={{ color: '#888', fontSize: '11px', display: 'block', marginTop: '4px' }}>
                  {missingMechanism === 'none' && 'No missing values'}
                  {missingMechanism === 'MCAR' && 'Random missing, no bias'}
                  {missingMechanism === 'MAR' && 'Missing depends on observed features'}
                  {missingMechanism === 'MNAR' && 'Missing depends on the value itself'}
                  {missingMechanism === 'block' && 'Entire features missing for some samples'}
                </small>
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
                  <small style={{ color: '#888', fontSize: '11px' }}>Proportion of feature values that will be missing</small>
                </label>
              )}
            </div>
          )}

          {/* Action Buttons */}
          <div style={{ marginTop: '20px', paddingTop: '20px', borderTop: '1px solid #e0e0e0' }}>
            <button
              onClick={generateData}
              disabled={loading}
              style={{
                ...buttonStyle,
                opacity: loading ? 0.6 : 1,
                cursor: loading ? 'not-allowed' : 'pointer'
              }}
            >
              {loading ? 'Generating...' : 'Generate Data'}
            </button>

            {data && (
              <button
                onClick={downloadCSV}
                style={{
                  ...buttonStyle,
                  backgroundColor: '#2196F3'
                }}
              >
                Download CSV + Config
              </button>
            )}
          </div>
        </div>

        {/* Visualization Panel */}
        <div style={{ flex: 1 }}>
          <div style={{
            backgroundColor: 'white',
            borderRadius: '8px',
            padding: '20px',
            boxShadow: '0 2px 4px rgba(0,0,0,0.1)',
            marginBottom: '20px'
          }}>
            <h2 style={{ marginTop: 0, color: '#333' }}>Visualization (First 2 Dimensions)</h2>
            
            {chartData && (
              <div style={{ marginBottom: '10px', display: 'flex', gap: '10px' }}>
                <button
                  onClick={downloadSVG}
                  style={{
                    padding: '8px 16px',
                    backgroundColor: '#2196F3',
                    color: 'white',
                    border: 'none',
                    borderRadius: '4px',
                    cursor: 'pointer',
                    fontSize: '13px',
                    fontWeight: 'bold'
                  }}
                >
                  📥 Download SVG
                </button>
                <button
                  onClick={downloadPNG}
                  style={{
                    padding: '8px 16px',
                    backgroundColor: '#FF9800',
                    color: 'white',
                    border: 'none',
                    borderRadius: '4px',
                    cursor: 'pointer',
                    fontSize: '13px',
                    fontWeight: 'bold'
                  }}
                >
                  📥 Download PNG
                </button>
              </div>
            )}
            
            {chartData ? (() => {
              // Calculate proper bounds
              const allX = chartData.data.map(p => p.x);
              const allY = chartData.data.map(p => p.y);
              const minX = Math.min(...allX);
              const maxX = Math.max(...allX);
              const minY = Math.min(...allY);
              const maxY = Math.max(...allY);
              
              // Add padding (10% on each side)
              const rangeX = maxX - minX;
              const rangeY = maxY - minY;
              const padX = rangeX * 0.1;
              const padY = rangeY * 0.1;
              
              const viewMinX = minX - padX;
              const viewMaxX = maxX + padX;
              const viewMinY = minY - padY;
              const viewMaxY = maxY + padY;
              const viewRangeX = viewMaxX - viewMinX;
              const viewRangeY = viewMaxY - viewMinY;
              
              // SVG dimensions
              const width = 700;
              const height = 600;
              const margin = { top: 20, right: 150, bottom: 60, left: 60 };
              const plotWidth = width - margin.left - margin.right;
              const plotHeight = height - margin.top - margin.bottom;
              
              // Scale functions
              const scaleX = (x) => margin.left + ((x - viewMinX) / viewRangeX) * plotWidth;
              const scaleY = (y) => margin.top + plotHeight - ((y - viewMinY) / viewRangeY) * plotHeight;
              
              // Generate axis ticks
              const numTicks = 5;
              const xTicks = Array.from({length: numTicks}, (_, i) => 
                viewMinX + (viewRangeX * i / (numTicks - 1))
              );
              const yTicks = Array.from({length: numTicks}, (_, i) => 
                viewMinY + (viewRangeY * i / (numTicks - 1))
              );
              
              // Colors for clusters
              const clusterColors = [
                '#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6',
                '#1abc9c', '#e67e22', '#34495e', '#16a085', '#c0392b'
              ];
              
              // Get unique clusters for legend
              const uniqueClusters = [...new Set(chartData.data.map(p => p.cluster))].sort((a, b) => a - b);
              
              // Extract centers from metadata (if available)
              const centers = data?.metadata?.centers_scaled || [];
              const showCenters = centers.length > 0 && centers.length >= K;
              
              // Log for debugging
              if (centers.length === 0) {
                console.log('No centers found in metadata');
              } else {
                console.log(`Found ${centers.length} centers, showing: ${showCenters}`);
              }
              
              return (
                <svg 
                  id="cluster-viz-svg"
                  width={width} 
                  height={height} 
                  style={{ border: '1px solid #e0e0e0', borderRadius: '4px' }}
                >
                  {/* Plot area background */}
                  <rect
                    x={margin.left}
                    y={margin.top}
                    width={plotWidth}
                    height={plotHeight}
                    fill="#fafafa"
                    stroke="#e0e0e0"
                  />
                  
                  {/* Grid lines */}
                  {xTicks.map((tick, i) => (
                    <line
                      key={`xgrid-${i}`}
                      x1={scaleX(tick)}
                      y1={margin.top}
                      x2={scaleX(tick)}
                      y2={margin.top + plotHeight}
                      stroke="#e0e0e0"
                      strokeWidth="1"
                    />
                  ))}
                  {yTicks.map((tick, i) => (
                    <line
                      key={`ygrid-${i}`}
                      x1={margin.left}
                      y1={scaleY(tick)}
                      x2={margin.left + plotWidth}
                      y2={scaleY(tick)}
                      stroke="#e0e0e0"
                      strokeWidth="1"
                    />
                  ))}
                  
                  {/* Data points */}
                  {chartData.data.map((point, i) => (
                    <circle
                      key={i}
                      cx={scaleX(point.x)}
                      cy={scaleY(point.y)}
                      r={3}
                      fill={point.is_noise ? '#999' : clusterColors[point.cluster % 10]}
                      opacity={0.7}
                      stroke={point.is_noise ? '#666' : 'none'}
                      strokeWidth={point.is_noise ? 0.5 : 0}
                    />
                  ))}
                  
                  {/* Cluster Centers */}
                  {showCenters && centers.slice(0, K).map((center, k) => {
                    if (!center || center.length < 2) return null;
                    const cx = scaleX(center[0]);
                    const cy = scaleY(center[1]);
                    return (
                      <g key={`center-${k}`}>
                        {/* Outer circle */}
                        <circle
                          cx={cx}
                          cy={cy}
                          r={10}
                          fill="white"
                          stroke={clusterColors[k % 10]}
                          strokeWidth={3}
                          opacity={0.95}
                        />
                        {/* Inner cross */}
                        <line
                          x1={cx - 5}
                          y1={cy}
                          x2={cx + 5}
                          y2={cy}
                          stroke={clusterColors[k % 10]}
                          strokeWidth={2.5}
                        />
                        <line
                          x1={cx}
                          y1={cy - 5}
                          x2={cx}
                          y2={cy + 5}
                          stroke={clusterColors[k % 10]}
                          strokeWidth={2.5}
                        />
                        {/* Label */}
                        <text
                          x={cx + 14}
                          y={cy + 5}
                          fontSize="12"
                          fontWeight="bold"
                          fill={clusterColors[k % 10]}
                        >
                          C{k}
                        </text>
                      </g>
                    );
                  })}
                  
                  {/* X axis */}
                  <line
                    x1={margin.left}
                    y1={margin.top + plotHeight}
                    x2={margin.left + plotWidth}
                    y2={margin.top + plotHeight}
                    stroke="#333"
                    strokeWidth="2"
                  />
                  
                  {/* Y axis */}
                  <line
                    x1={margin.left}
                    y1={margin.top}
                    x2={margin.left}
                    y2={margin.top + plotHeight}
                    stroke="#333"
                    strokeWidth="2"
                  />
                  
                  {/* X axis ticks and labels */}
                  {xTicks.map((tick, i) => (
                    <g key={`xtick-${i}`}>
                      <line
                        x1={scaleX(tick)}
                        y1={margin.top + plotHeight}
                        x2={scaleX(tick)}
                        y2={margin.top + plotHeight + 5}
                        stroke="#333"
                        strokeWidth="1"
                      />
                      <text
                        x={scaleX(tick)}
                        y={margin.top + plotHeight + 20}
                        textAnchor="middle"
                        fontSize="12"
                        fill="#666"
                      >
                        {tick.toFixed(2)}
                      </text>
                    </g>
                  ))}
                  
                  {/* Y axis ticks and labels */}
                  {yTicks.map((tick, i) => (
                    <g key={`ytick-${i}`}>
                      <line
                        x1={margin.left - 5}
                        y1={scaleY(tick)}
                        x2={margin.left}
                        y2={scaleY(tick)}
                        stroke="#333"
                        strokeWidth="1"
                      />
                      <text
                        x={margin.left - 10}
                        y={scaleY(tick)}
                        textAnchor="end"
                        alignmentBaseline="middle"
                        fontSize="12"
                        fill="#666"
                      >
                        {tick.toFixed(2)}
                      </text>
                    </g>
                  ))}
                  
                  {/* X axis label */}
                  <text
                    x={margin.left + plotWidth / 2}
                    y={height - 10}
                    textAnchor="middle"
                    fontSize="14"
                    fontWeight="bold"
                    fill="#333"
                  >
                    Dimension 1 (x0)
                  </text>
                  
                  {/* Y axis label */}
                  <text
                    x={-margin.top - plotHeight / 2}
                    y={15}
                    textAnchor="middle"
                    fontSize="14"
                    fontWeight="bold"
                    fill="#333"
                    transform={`rotate(-90)`}
                  >
                    Dimension 2 (x1)
                  </text>
                  
                  {/* Legend */}
                  <g transform={`translate(${margin.left + plotWidth + 20}, ${margin.top})`}>
                    <text x="0" y="0" fontSize="14" fontWeight="bold" fill="#333">
                      Legend
                    </text>
                    {uniqueClusters.map((cluster, i) => {
                      const isNoise = cluster === -1;
                      return (
                        <g key={cluster} transform={`translate(0, ${25 + i * 25})`}>
                          <circle
                            cx="8"
                            cy="0"
                            r="5"
                            fill={isNoise ? '#999' : clusterColors[cluster % 10]}
                            opacity={0.7}
                            stroke={isNoise ? '#666' : 'none'}
                            strokeWidth={isNoise ? 0.5 : 0}
                          />
                          <text x="20" y="0" alignmentBaseline="middle" fontSize="12" fill="#333">
                            {isNoise ? 'Noise' : `Cluster ${cluster}`}
                          </text>
                        </g>
                      );
                    })}
                    
                    {/* Center marker in legend */}
                    {showCenters && (
                      <g transform={`translate(0, ${25 + uniqueClusters.length * 25 + 10})`}>
                        <circle
                          cx="8"
                          cy="0"
                          r="6"
                          fill="white"
                          stroke="#333"
                          strokeWidth={2}
                        />
                        <line x1="4" y1="0" x2="12" y2="0" stroke="#333" strokeWidth={1.5} />
                        <line x1="8" y1="-4" x2="8" y2="4" stroke="#333" strokeWidth={1.5} />
                        <text x="20" y="0" alignmentBaseline="middle" fontSize="12" fill="#333">
                          Center
                        </text>
                      </g>
                    )}
                  </g>
                </svg>
              );
            })() : (
              <div style={{ 
                height: '600px', 
                display: 'flex', 
                alignItems: 'center', 
                justifyContent: 'center',
                color: '#999',
                border: '1px solid #e0e0e0',
                borderRadius: '4px'
              }}>
                Generate data to see visualization
              </div>
            )}
          </div>

          {/* v3.0 Statistics Panel */}
          {v3Stats && (
            <div style={{
              backgroundColor: 'white',
              borderRadius: '8px',
              padding: '20px',
              boxShadow: '0 2px 4px rgba(0,0,0,0.1)'
            }}>
              <h3 style={{ marginTop: 0, color: '#333' }}>
                Dataset Statistics
                <span style={{ 
                  backgroundColor: '#4CAF50', 
                  color: 'white', 
                  padding: '2px 6px', 
                  borderRadius: '3px', 
                  fontSize: '11px',
                  marginLeft: '8px'
                }}>v3.0</span>
              </h3>
              
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '15px' }}>
                <div>
                  <div style={{ fontSize: '12px', color: '#666' }}>Cluster Samples</div>
                  <div style={{ fontSize: '20px', fontWeight: 'bold', color: '#4CAF50' }}>
                    {v3Stats.cluster_samples}
                  </div>
                </div>
                
                <div>
                  <div style={{ fontSize: '12px', color: '#666' }}>Noise Samples</div>
                  <div style={{ fontSize: '20px', fontWeight: 'bold', color: '#FF9800' }}>
                    {v3Stats.noise_samples}
                  </div>
                </div>
                
                <div>
                  <div style={{ fontSize: '12px', color: '#666' }}>Missing Values (Total)</div>
                  <div style={{ fontSize: '20px', fontWeight: 'bold', color: '#2196F3' }}>
                    {v3Stats.missing_values}
                    {v3Stats.missing_values > 0 && (
                      <span style={{ 
                        fontSize: '12px', 
                        color: '#4CAF50', 
                        marginLeft: '8px' 
                      }}>
                        ✓
                      </span>
                    )}
                  </div>
                </div>
                
                <div>
                  <div style={{ fontSize: '12px', color: '#666' }}>Total Samples</div>
                  <div style={{ fontSize: '20px', fontWeight: 'bold', color: '#333' }}>
                    {v3Stats.cluster_samples + v3Stats.noise_samples}
                  </div>
                </div>
              </div>

              {/* Missing value details */}
              {v3Stats.missing_values > 0 && (
                <div style={{ 
                  marginTop: '15px', 
                  paddingTop: '15px', 
                  borderTop: '1px solid #e0e0e0' 
                }}>
                  <div style={{ fontSize: '13px', fontWeight: 'bold', color: '#666', marginBottom: '8px' }}>
                    Missing Value Details:
                  </div>
                  <div style={{ fontSize: '12px', color: '#666', lineHeight: '1.6' }}>
                    • Total missing values: {v3Stats.missing_values}<br/>
                    • x0 (dim 1) missing: {v3Stats.x0_missing}<br/>
                    • x1 (dim 2) missing: {v3Stats.x1_missing}<br/>
                    • Points hidden in visualization: {v3Stats.visualization_affected}<br/>
                    • Points shown: {v3Stats.points_shown} / {v3Stats.total_points}
                  </div>
                  
                  {v3Stats.visualization_affected > 0 && (
                    <div style={{
                      marginTop: '10px',
                      padding: '8px',
                      backgroundColor: '#fff3e0',
                      borderRadius: '4px',
                      fontSize: '12px',
                      color: '#e65100'
                    }}>
                      ⓘ {v3Stats.visualization_affected} points are not shown in the 2D plot 
                      because their x0 or x1 values are missing. This is expected behavior!
                    </div>
                  )}
                </div>
              )}

              <div style={{ marginTop: '15px', paddingTop: '15px', borderTop: '1px solid #e0e0e0' }}>
                <div style={{ fontSize: '12px', color: '#666', marginBottom: '8px' }}>
                  Cluster Sizes:
                </div>
                <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
                  {v3Stats.cluster_sizes.map((size, i) => (
                    <div
                      key={i}
                      style={{
                        padding: '4px 8px',
                        backgroundColor: '#f5f5f5',
                        borderRadius: '4px',
                        fontSize: '13px'
                      }}
                    >
                      C{i}: {size}
                    </div>
                  ))}
                </div>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

export default ClusteringVizApp;
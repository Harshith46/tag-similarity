import React, { useState, useEffect } from 'react';
import './App.css';

function App() {
  const [similarTagGroups, setSimilarTagGroups] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [progress, setProgress] = useState(0);
  const [isProcessing, setIsProcessing] = useState(false);
  const [publishers, setPublishers] = useState([]);
  const [selectedPublisher, setSelectedPublisher] = useState('');
  const [file, setFile] = useState(null);
  const [newPublisher, setNewPublisher] = useState('');
  const [timeTaken, setTimeTaken] = useState(0);
  const [similarityThreshold, setSimilarityThreshold] = useState(0.9);
  const [generatingCsv, setGeneratingCsv] = useState(false);
  const [currentOperation, setCurrentOperation] = useState('');
  const [processedGroups, setProcessedGroups] = useState(0);
  const [totalGroups, setTotalGroups] = useState(0);

  useEffect(() => {
    fetchPublishers();
  }, []);

  useEffect(() => {
    let progressInterval;
    
    if (isProcessing) {
      progressInterval = setInterval(async () => {
        try {
          const response = await fetch('/api/progress');
          const data = await response.json();
          setProgress(data.progress);
          setTimeTaken(data.time_taken);
          setCurrentOperation(data.current_operation);
          if (data.processed_groups !== undefined) {
            setProcessedGroups(data.processed_groups);
          }
          if (data.total_groups !== undefined) {
            setTotalGroups(data.total_groups);
          }
          if (!data.is_processing) {
            setIsProcessing(false);
            clearInterval(progressInterval);
            if (data.current_operation === 'Creating embeddings') {
              fetchPublishers();
            }
          }
        } catch (err) {
          console.error('Error fetching progress:', err);
        }
      }, 1000);
    }

    return () => {
      if (progressInterval) {
        clearInterval(progressInterval);
      }
    };
  }, [isProcessing]);

  const fetchPublishers = async () => {
    try {
      console.log('Fetching publishers...');  // Debug log
      const response = await fetch('/api/publishers');
      if (!response.ok) {
        throw new Error('Failed to fetch publishers');
      }
      const data = await response.json();
      console.log('Received publishers:', data);  // Debug log
      setPublishers(data);
    } catch (err) {
      console.error('Error fetching publishers:', err);
      setError('Failed to fetch publishers: ' + err.message);
    }
  };

  const handleFileChange = (event) => {
    setFile(event.target.files[0]);
  };

  const handlePublisherChange = (event) => {
    setSelectedPublisher(event.target.value);
  };

  const handleNewPublisherChange = (event) => {
    setNewPublisher(event.target.value);
  };

  const handleThresholdChange = (event) => {
    setSimilarityThreshold(parseFloat(event.target.value));
  };

  const handleUpload = async () => {
    if (!file || !newPublisher) {
      setError('Please select a file and enter a publisher name');
      return;
    }

    setLoading(true);
    setError(null);
    setProgress(0);
    setIsProcessing(true);
    setTimeTaken(0);

    const formData = new FormData();
    formData.append('file', file);
    formData.append('publisher_name', newPublisher);

    try {
      console.log('Uploading file for publisher:', newPublisher);  // Debug log
      const response = await fetch('/api/upload', {
        method: 'POST',
        body: formData,
      });

      if (!response.ok) {
        throw new Error('Failed to upload file');
      }

      const data = await response.json();
      console.log('Upload response:', data);  // Debug log
      setNewPublisher('');
      setFile(null);
      
      // Refresh publisher list after successful upload
      await fetchPublishers();
    } catch (err) {
      console.error('Upload error:', err);  // Debug log
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const fetchSimilarTags = async () => {
    if (!selectedPublisher) {
      setError('Please select a publisher');
      return;
    }

    setLoading(true);
    setError(null);
    setProgress(0);
    setIsProcessing(true);
    setTimeTaken(0);
    
    try {
      const response = await fetch(
        `/api/clusters?publisher=${selectedPublisher}&threshold=${similarityThreshold}`
      );
      if (!response.ok) {
        throw new Error('Failed to fetch similar tags');
      }
      const data = await response.json();
      setSimilarTagGroups(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handleGenerateCsv = async () => {
    if (!selectedPublisher) {
      setError('Please select a publisher');
      return;
    }

    setGeneratingCsv(true);
    setError(null);

    try {
      const response = await fetch('/api/generate-merge-csv', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ publisher: selectedPublisher }),
      });

      if (!response.ok) {
        throw new Error('Failed to generate CSV');
      }

      const data = await response.json();
      
      // Create a download link
      const blob = new Blob([data.content], { type: 'text/csv' });
      const url = window.URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = data.filename;
      document.body.appendChild(a);
      a.click();
      window.URL.revokeObjectURL(url);
      document.body.removeChild(a);
      
    } catch (err) {
      setError(err.message);
    } finally {
      setGeneratingCsv(false);
    }
  };

  return (
    <div className="app">
      <h1>Tag Similarity Explorer</h1>

      <div className="upload-section">
        <h2>Upload New Tags</h2>
        <div className="upload-form">
          <input
            type="file"
            accept=".csv"
            onChange={handleFileChange}
            className="file-input"
          />
          <input
            type="text"
            placeholder="Enter publisher name"
            value={newPublisher}
            onChange={handleNewPublisherChange}
            className="publisher-input"
          />
          <button
            onClick={handleUpload}
            disabled={loading || isProcessing || !file || !newPublisher}
            className="upload-button"
          >
            Upload and Process
          </button>
        </div>
      </div>

      <div className="search-section">
        <h2>Search Similar Tags</h2>
        <div className="search-form">
          <select
            value={selectedPublisher}
            onChange={handlePublisherChange}
            className="publisher-select"
          >
            <option value="">Select a publisher</option>
            {publishers.map((publisher) => (
              <option key={publisher} value={publisher}>
                {publisher}
              </option>
            ))}
          </select>
          <div className="threshold-control">
            <label htmlFor="threshold">Similarity Threshold: {(similarityThreshold * 100).toFixed(0)}%</label>
            <input
              type="range"
              id="threshold"
              min="0.5"
              max="1"
              step="0.01"
              value={similarityThreshold}
              onChange={handleThresholdChange}
              className="threshold-slider"
            />
          </div>
          <button
            onClick={fetchSimilarTags}
            disabled={loading || isProcessing || !selectedPublisher}
            className="search-button"
          >
            Show Similar Tags
          </button>
          <button
            onClick={handleGenerateCsv}
            disabled={loading || isProcessing || !selectedPublisher || generatingCsv}
            className="csv-button"
          >
            {generatingCsv ? 'Generating CSV...' : 'Generate Merge CSV'}
          </button>
        </div>
      </div>

      {error && <div className="error">{error}</div>}

      {isProcessing && (
        <div className="progress-container">
          <div className="progress-bar">
            <div 
              className="progress-fill" 
              style={{ width: `${progress}%` }}
            ></div>
          </div>
          <div className="progress-text">
            {currentOperation && <div className="operation">{currentOperation}</div>}
            {totalGroups > 0 && (
              <div className="groups-progress">
                Processing group {processedGroups} of {totalGroups}
              </div>
            )}
            <div className="progress-details">
              {progress.toFixed(1)}% - {timeTaken.toFixed(1)}s
            </div>
          </div>
        </div>
      )}

      {similarTagGroups.length > 0 && (
        <div className="groups-summary">
          <h2>Total Groups Created: {similarTagGroups.length}</h2>
        </div>
      )}

      <div className="tag-groups">
        {similarTagGroups.map((group, index) => (
          <div key={index} className="tag-group">
            <h2>Group {index + 1}</h2>
            <div className="main-tag">
              <h3>Main Tag:</h3>
              <p>{group.main_tag.name}</p>
              <p>ID: {group.main_tag.id}</p>
              <p>Stories: {group.main_tag.story_count}</p>
            </div>
            <div className="similar-tags">
              <h3>Similar Tags:</h3>
              {group.similar_tags.map((tag, tagIndex) => (
                <div key={tagIndex} className="similar-tag">
                  <p>{tag.name}</p>
                  <p>ID: {tag.id}</p>
                  <p>Stories: {tag.story_count}</p>
                  <p className="similarity">Similarity: {(tag.similarity * 100).toFixed(1)}%</p>
                </div>
              ))}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

export default App; 
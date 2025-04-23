import React, { useState, useEffect } from 'react';
import './App.css';

function App() {
  const [similarTagGroups, setSimilarTagGroups] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [progress, setProgress] = useState(0);
  const [isProcessing, setIsProcessing] = useState(false);

  useEffect(() => {
    let progressInterval;
    
    if (isProcessing) {
      progressInterval = setInterval(async () => {
        try {
          const response = await fetch('http://localhost:5000/api/progress');
          const data = await response.json();
          setProgress(data.progress);
          if (!data.is_processing) {
            setIsProcessing(false);
            clearInterval(progressInterval);
          }
        } catch (err) {
          console.error('Error fetching progress:', err);
        }
      }, 1000); // Check progress every second
    }

    return () => {
      if (progressInterval) {
        clearInterval(progressInterval);
      }
    };
  }, [isProcessing]);

  const fetchSimilarTags = async () => {
    setLoading(true);
    setError(null);
    setProgress(0);
    setIsProcessing(true);
    
    try {
      const response = await fetch('http://localhost:5000/api/clusters');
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

  return (
    <div className="app">
      <h1>Tag Similarity Explorer</h1>
      <button 
        onClick={fetchSimilarTags} 
        disabled={loading || isProcessing}
        className="fetch-button"
      >
        {loading ? 'Loading...' : 'Show Similar Tags'}
      </button>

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
            Processing: {progress.toFixed(1)}%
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
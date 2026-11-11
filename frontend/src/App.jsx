import React, { useRef, useState, useEffect } from 'react';
import axios from 'axios';
import { Camera, AlertCircle, Leaf, Trash2, Zap, Play, Square } from 'lucide-react';
import { motion, AnimatePresence } from 'framer-motion';
import './App.css';

function App() {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const [isProcessing, setIsProcessing] = useState(false);
  const [results, setResults] = useState(null);
  const [error, setError] = useState(null);
  const [active, setActive] = useState(false);

  // Initialize camera
  const startCamera = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ 
        video: { facingMode: 'environment', width: { ideal: 640 }, height: { ideal: 480 } } 
      });
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
      }
      setActive(true);
      setError(null);
    } catch (err) {
      setError("Camera access denied or unavailable.");
      console.error(err);
    }
  };

  const stopCamera = () => {
    if (videoRef.current && videoRef.current.srcObject) {
      const tracks = videoRef.current.srcObject.getTracks();
      tracks.forEach(track => track.stop());
    }
    setActive(false);
    setResults(null);
    
    // Clear canvas
    if (canvasRef.current) {
      const ctx = canvasRef.current.getContext('2d');
      ctx.clearRect(0, 0, canvasRef.current.width, canvasRef.current.height);
    }
  };

  // Processing Loop
  useEffect(() => {
    let intervalId;
    if (active) {
      intervalId = setInterval(processFrame, 1500); // Check every 1.5s
    }
    return () => clearInterval(intervalId);
  }, [active]);

  const processFrame = async () => {
    if (!videoRef.current || !canvasRef.current || isProcessing) return;
    
    const video = videoRef.current;
    if (video.videoWidth === 0) return;

    // Set canvas dimensions
    canvasRef.current.width = video.videoWidth;
    canvasRef.current.height = video.videoHeight;
    
    const ctx = canvasRef.current.getContext('2d');
    // Draw current frame to offscreen canvas to get base64
    const offscreenCanvas = document.createElement('canvas');
    offscreenCanvas.width = video.videoWidth;
    offscreenCanvas.height = video.videoHeight;
    const offCtx = offscreenCanvas.getContext('2d');
    offCtx.drawImage(video, 0, 0, video.videoWidth, video.videoHeight);
    
    const base64Image = offscreenCanvas.toDataURL('image/jpeg', 0.8);

    try {
      // We assume backend is running on the same network or localhost:8000
      // If deployed, this should be the actual API URL.
      const API_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000';
      const response = await axios.post(`${API_URL}/detect`, { image: base64Image });
      
      setResults(response.data);
      drawBoundingBoxes(response.data.items, video.videoWidth, video.videoHeight);
    } catch (err) {
      console.error("Detection error:", err);
    }
  };

  const drawBoundingBoxes = (items, vw, vh) => {
    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, vw, vh);

    if (!items || items.length === 0) return;

    items.forEach(item => {
      const [x1, y1, x2, y2] = item.box;
      const { category, label, confidence } = item;
      
      // Determine color
      let color = '#ffb142';
      if (category === 'Biodegradable') color = '#50c878';
      if (category === 'Non-Biodegradable') color = '#ff6b6b';

      ctx.strokeStyle = color;
      ctx.lineWidth = 3;
      
      // Since video is mirrored in CSS (transform: scaleX(-1)), we need to mirror coordinates on canvas
      const mirroredX1 = vw - x2;
      
      ctx.strokeRect(mirroredX1, y1, x2 - x1, y2 - y1);
      
      // Draw Label Background
      ctx.fillStyle = color;
      ctx.font = '16px Outfit';
      const text = `${label} ${(confidence * 100).toFixed(0)}%`;
      const textWidth = ctx.measureText(text).width;
      ctx.fillRect(mirroredX1, y1 - 25, textWidth + 10, 25);
      
      // Draw text
      ctx.fillStyle = '#fff';
      ctx.fillText(text, mirroredX1 + 5, y1 - 7);
    });
  };

  return (
    <div className="app-container">
      <header className="header">
        <h1 className="text-gradient">EcoVision AI</h1>
        <Zap color="#66fcf1" size={28} />
      </header>

      <main className="main-content">
        <section className="camera-section glass-panel">
          <div className="video-container">
            <video 
              ref={videoRef} 
              autoPlay 
              playsInline 
              muted 
              className="video-feed"
              style={{ display: active ? 'block' : 'none' }}
            />
            <canvas ref={canvasRef} className="overlay-canvas" />
            
            {!active && (
              <div className="loading-overlay" style={{ background: 'rgba(0,0,0,0.5)' }}>
                <Camera size={48} color="#66fcf1" />
                <p>Start camera to scan waste</p>
              </div>
            )}
            
            {error && (
              <div className="loading-overlay" style={{ background: 'rgba(255,0,0,0.2)' }}>
                <AlertCircle size={48} color="#ff6b6b" />
                <p>{error}</p>
              </div>
            )}
          </div>

          <div className="camera-controls">
            {!active ? (
              <button className="btn-primary" onClick={startCamera}>
                <Play size={20} /> Start Scan
              </button>
            ) : (
              <button className="btn-danger" onClick={stopCamera}>
                <Square size={20} /> Stop Scan
              </button>
            )}
          </div>
        </section>

        <section className="results-section glass-panel">
          <h2 style={{ fontSize: '1.4rem', fontWeight: 600 }}>Live Analysis</h2>
          
          <AnimatePresence>
            {results && results.mixed_waste && (
              <motion.div 
                initial={{ opacity: 0, y: -20 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, scale: 0.9 }}
                className="status-card mixed-alert"
              >
                <div className="status-icon">
                  <AlertCircle size={32} color="var(--mixed-color)" />
                </div>
                <div className="status-info">
                  <h3 style={{ color: 'var(--mixed-color)' }}>Mixed Waste Detected!</h3>
                  <p>Please separate biodegradable and non-biodegradable items.</p>
                </div>
              </motion.div>
            )}
          </AnimatePresence>

          <AnimatePresence>
            {results && results.detected_bio?.length > 0 && (
              <motion.div 
                initial={{ opacity: 0, x: 20 }}
                animate={{ opacity: 1, x: 0 }}
                className="status-card bio-status"
              >
                <div className="status-icon">
                  <Leaf size={28} color="var(--bio-color)" />
                </div>
                <div className="status-info">
                  <h3 style={{ color: 'var(--bio-color)' }}>Biodegradable</h3>
                  <p>{results.detected_bio.join(', ').replace(/_/g, ' ')}</p>
                </div>
              </motion.div>
            )}
          </AnimatePresence>

          <AnimatePresence>
            {results && results.detected_nonbio?.length > 0 && (
              <motion.div 
                initial={{ opacity: 0, x: 20 }}
                animate={{ opacity: 1, x: 0 }}
                className="status-card nonbio-status"
              >
                <div className="status-icon">
                  <Trash2 size={28} color="var(--nonbio-color)" />
                </div>
                <div className="status-info">
                  <h3 style={{ color: 'var(--nonbio-color)' }}>Non-Biodegradable</h3>
                  <p>{results.detected_nonbio.join(', ').replace(/_/g, ' ')}</p>
                </div>
              </motion.div>
            )}
          </AnimatePresence>

          {results && results.items?.length > 0 && (
            <div className="detection-list">
              <h4 style={{ color: 'var(--text-primary)', marginTop: '1rem', fontSize: '0.9rem', textTransform: 'uppercase' }}>Detected Objects</h4>
              {results.items.map((item, i) => (
                <div className="detection-item" key={i}>
                  <span className="item-name">{item.label.replace(/_/g, ' ')}</span>
                  <div style={{ display: 'flex', gap: '0.5rem', alignItems: 'center' }}>
                    <span style={{ fontSize: '0.8rem', color: item.category === 'Biodegradable' ? 'var(--bio-color)' : 'var(--nonbio-color)' }}>
                      {item.category}
                    </span>
                    <span className="item-conf">{(item.confidence * 100).toFixed(0)}%</span>
                  </div>
                </div>
              ))}
            </div>
          )}
          
          {(!results || results.items?.length === 0) && active && (
            <div style={{ textAlign: 'center', padding: '2rem 0', color: 'var(--text-primary)', opacity: 0.7 }}>
              <p>Scanning for waste items...</p>
            </div>
          )}
        </section>
      </main>
    </div>
  );
}

export default App;

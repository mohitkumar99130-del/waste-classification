import { useEffect, useRef, useState } from 'react';
import axios from 'axios';
import { AlertTriangle, ArrowDownRight, Camera, CircleHelp, FlaskConical, Leaf, Recycle, ScanLine, Square, Trash2 } from 'lucide-react';
import './App.css';

const isLocal = ['localhost', '127.0.0.1', '[::1]'].includes(window.location.hostname);
const productionHosts = ['waste-classification-two.vercel.app', 'waste-classification-akatsuki-853b.vercel.app'];
const hostedAPI = productionHosts.includes(window.location.hostname) ? 'https://ecovision-detector.vercel.app' : '';
const API = (import.meta.env.VITE_API_URL?.trim() || (isLocal || import.meta.env.DEV ? 'http://localhost:8000' : hostedAPI)).replace(/\/$/, '');
const photoTypes = new Set(['image/jpeg', 'image/png', 'image/webp']);
const BIO = 'Biodegradable';
const NONBIO = 'Non-Biodegradable';
const demoItems = [
  { label: 'food_waste', category: BIO, box: [109, 110, 277, 275] },
  { label: 'plastic_bottle', category: NONBIO, box: [378, 71, 499, 277] },
];
const demoResult = { detected_bio: ['food_waste'], detected_nonbio: ['plastic_bottle'], mixed_waste: true, items: demoItems };
const format = (label) => label.replaceAll('_', ' ');
const kind = (category) => category === BIO ? 'bio' : category === NONBIO ? 'nonbio' : 'unknown';
const percent = (confidence) => Number.isFinite(confidence) ? `${Math.round(confidence * 100)}%` : null;

function Boxes({ items = [], width, height, mirrored = false }) {
  if (!width || !height) return null;
  return <svg className="boxes" viewBox={`0 0 ${width} ${height}`} aria-hidden="true">
    {items.map((item, index) => {
      if (!Array.isArray(item.box) || item.box.length !== 4 || !item.box.every(Number.isFinite)) return null;
      const [x1, y1, x2, y2] = item.box;
      const x = mirrored ? width - x2 : x1;
      const y = Math.max(0, y1 - 20);
      const confidence = percent(item.confidence);
      const label = format(item.label) + (confidence ? ' · ' + confidence : '');
      const w = Math.min(width, Math.max(62, label.length * 6.8 + 16));
      const labelX = Math.min(Math.max(0, x), width - w);
      return <g key={index} className={kind(item.category)}>
        <rect className="outline" x={x} y={y1} width={x2-x1} height={y2-y1} rx="5" />
        <rect className="tag" x={labelX} y={y} width={w} height="20" rx="4" />
        <text x={labelX+8} y={y+14}>{label}</text>
      </g>;
    })}
  </svg>;
}

function DemoScene() {
  return <div className="demo-scene">
    <svg viewBox="0 0 608 340" aria-label="Illustrated demo of food waste and a plastic bottle" role="img">
      <ellipse cx="304" cy="278" rx="230" ry="31" fill="#102d23" />
      <path d="M195 143c-69-43-94 47-51 97 15 18 29 16 48 8 22 9 40 11 53-7 38-51 16-135-50-98Z" fill="#a25347" />
      <path d="M196 144c-39-19-63 7-65 36-2 33 27 74 48 71-29-18-39-76 17-107Z" fill="#c57b63" />
      <path d="M194 147c2-23 2-35 16-47" fill="none" stroke="#d0a981" strokeWidth="6" strokeLinecap="round" />
      <path d="M202 127c11-26 33-26 44-20-12 15-27 23-44 20Z" fill="#79aa61" />
      <path d="M426 95h29v20c0 10 20 17 24 32l8 95c1 16-8 24-21 24h-51c-16 0-23-8-21-24l8-95c2-15 24-22 24-32Z" fill="#729b92" />
      <path d="M433 105v17c-5 15-20 15-24 33l-7 85c-1 12 1 18 8 22" stroke="#b1cebf" strokeWidth="5" fill="none" strokeLinecap="round" />
      <rect x="424" y="83" width="33" height="18" rx="4" fill="#e5b876" />
      <path d="M400 171h81l4 41h-89Z" fill="#d6e2a9" />
      <path d="M437 185h14m-19 9h22" stroke="#395a44" strokeWidth="3" strokeLinecap="round" />
    </svg>
    <Boxes items={demoItems} width={608} height={340} />
  </div>;
}

function Category({ category, labels }) {
  const isBio = category === BIO;
  const Icon = isBio ? Leaf : Trash2;
  return <article className={`category ${kind(category)}`}>
    <div className="category-head">
      <span className="category-icon"><Icon size={18} /></span>
      <h3>{category}</h3>
      <span className="count" aria-label={`${labels.length} unique labels`}>{labels.length}</span>
    </div>
    <p>{labels.length ? labels.map(format).join(', ') : 'No matches in this frame'}</p>
  </article>;
}

export default function App() {
  const videoRef = useRef(null);
  const streamRef = useRef(null);
  const attempt = useRef(0);
  const imageInput = useRef(null);
  const fileRequest = useRef(null);
  const [photoUrl, setPhotoUrl] = useState('');
  const [scanKind, setScanKind] = useState('single');
  const [mode, setMode] = useState('idle');
  const [frame, setFrame] = useState(null);
  const [videoSize, setVideoSize] = useState(null);
  const [error, setError] = useState('');
  const active = mode === 'live';
  const demo = mode === 'demo';
  const results = demo ? demoResult : frame;

  function reset() {
    attempt.current += 1;
    fileRequest.current?.abort();
    setPhotoUrl('');
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    setError('');
    setFrame(null);
    setVideoSize(null);
    setMode('idle');
  }

  async function startCamera() {
    reset();
    setMode('starting');
    const token = attempt.current;
    try {
      if (!navigator.mediaDevices?.getUserMedia) throw new Error('unavailable');
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: 'environment' }, width: { ideal: 640 }, height: { ideal: 480 } },
        audio: false,
      });
      if (token !== attempt.current || !videoRef.current) {
        stream.getTracks().forEach((track) => track.stop());
        return;
      }
      streamRef.current = stream;
      videoRef.current.srcObject = stream;
      stream.getVideoTracks()[0]?.addEventListener('ended', () => { if (token !== attempt.current) return; reset(); setError('Camera disconnected. Reopen it or choose a photo.'); }, { once: true });
      setMode('live');
    } catch (err) {
      if (token !== attempt.current) return;
      setMode('idle');
      setError(err.name === 'NotAllowedError'
        ? 'Camera permission was denied. Allow access in your browser and try again.'
        : 'Camera unavailable. Use HTTPS or localhost and check that a camera is connected.');
    }
  }

  async function scanPhoto(event) {
    const file = event.target.files?.[0];
    event.target.value = '';
    if (!file) return;
    reset();
    if (file.type && !photoTypes.has(file.type)) { setError('Choose a still JPG, PNG, or WebP photo.'); return; }
    if (file.size > 12_000_000) {
      setError('Choose a photo smaller than 12 MB.');
      return;
    }
    const token = attempt.current;
    const request = new AbortController();
    fileRequest.current = request;
    setMode('uploading');
    let bitmap;
    let photoPrepared = false;
    try {
      bitmap = await createImageBitmap(file);
      if (token !== attempt.current) return;
      const scale = Math.min(1, 960 / Math.max(bitmap.width, bitmap.height));
      const canvas = document.createElement('canvas');
      canvas.width = Math.max(1, Math.round(bitmap.width * scale));
      canvas.height = Math.max(1, Math.round(bitmap.height * scale));
      if (Math.min(canvas.width, canvas.height) < 16) { setError('Choose a photo with at least 16 pixels on its shorter side.'); setMode('idle'); return; }
      const context = canvas.getContext('2d');
      if (!context) throw new Error('Image processing unsupported');
      context.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
      const jpeg = canvas.toDataURL('image/jpeg', 0.8);
      // Display the exact orientation and crop submitted to the detector.
      photoPrepared = true;
      setPhotoUrl(jpeg);
      const response = await axios.post(`${API}/detect`, { image: jpeg, mode: scanKind }, { signal: request.signal, timeout: 50000 });
      if (!response.data?.success || response.data.mode !== scanKind || !Array.isArray(response.data.items)) throw new Error('Invalid response');
      if (request.signal.aborted || token !== attempt.current) return;
      setFrame(response.data);
      setMode('photo');
    } catch {
      if (request.signal.aborted || token !== attempt.current) return;
      if (!photoPrepared) {
        setError('Could not read this photo. Try a still JPG, PNG, or WebP.');
        setMode('idle');
      } else {
        setError('The photo could not be analyzed. Try a clearer photo or try again.');
        setMode('photo');
      }
    } finally {
      bitmap?.close();
      if (fileRequest.current === request) fileRequest.current = null;
    }
  }

  useEffect(() => () => {
    attempt.current += 1;
    fileRequest.current?.abort();
    streamRef.current?.getTracks().forEach((track) => track.stop());
  }, []);

  useEffect(() => {
    if (!active) return;
    const controller = new AbortController();
    const token = attempt.current;
    const canvas = document.createElement('canvas');
    const context = canvas.getContext('2d');
    let timer, failures = 0;
    const next = (delay = 1500) => {
      if (!controller.signal.aborted && token === attempt.current) timer = setTimeout(scan, delay);
    };

    async function scan() {
      if (token !== attempt.current) return;
      const video = videoRef.current;
      if (document.hidden) return next();
      if (!video?.videoWidth || video.readyState < 2) return next(250);
      if (!context) { streamRef.current?.getTracks().forEach(track => track.stop()); streamRef.current = null; video.srcObject = null; setFrame(null); setMode('idle'); setError('This browser could not process camera frames. Choose a photo instead.'); return; }
      const scale = Math.min(1, 960 / Math.max(video.videoWidth, video.videoHeight));
      const width = Math.max(1, Math.round(video.videoWidth * scale));
      const height = Math.max(1, Math.round(video.videoHeight * scale));
      canvas.width = width;
      canvas.height = height;
      try {
        context.drawImage(video, 0, 0, width, height);
        const response = await axios.post(`${API}/detect`, { image: canvas.toDataURL('image/jpeg', 0.8), mode: scanKind },
          { signal: controller.signal, timeout: 50000 });
        if (response.data?.success !== true || response.data.mode !== scanKind || !Array.isArray(response.data.items)) throw new Error('Invalid response');
        if (controller.signal.aborted || token !== attempt.current) return;
        failures = 0;
        setFrame(response.data);
        setError('');
      } catch {
        if (controller.signal.aborted || token !== attempt.current) return;
        failures += 1;
        setFrame(null);
        setError('Can’t reach the detector. Check that the detection API is running. Retrying automatically.');
      } finally {
        next(failures ? Math.min(12000, 1500 * 2 ** failures) : 1500);
      }
    }
    next(0);
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [active, scanKind]);

  const dimensions = frame?.image_size || (videoSize ? [videoSize.width, videoSize.height] : []);
  const items = results?.items || [];
  const photo = mode === 'photo' || mode === 'uploading';
  const busy = active || mode === 'starting' || mode === 'uploading';
  const singleResult = !demo && results?.mode === 'single';
  const guidedResult = !demo && results?.mode === 'guided';
  const estimate = singleResult ? results.frame_estimate : null;
  const noDetail = !demo && results?.quality === 'no_visual_detail';
  const status = demo || results?.mock ? 'Demo mode' : active ? (error ? 'Reconnecting' : 'Camera live') : mode === 'starting' ? 'Connecting' : mode === 'uploading' ? 'Analyzing photo' : photo ? 'Photo' : 'Standby';

  return (
    <div className="site">
      <header className="topbar">
        <div className="shell topbar-inner">
          <div className="brand"><span className="brand-mark"><Recycle size={21} /></span><span>EcoVision <b>AI</b></span></div>
          <a href="#guide" className="guide-link"><CircleHelp size={16} /> <span>Sorting guide</span></a>
        </div>
      </header>
      <main className="shell">
        <section className="intro" aria-labelledby="page-title">
          <p className="eyebrow"><span /> SMART WASTE CLASSIFICATION</p>
          <h1 id="page-title">Sort waste <em>smarter.</em></h1>
          <p className="intro-copy">Point your camera at waste to tell biodegradable and non-biodegradable items apart in real time.</p>
        </section>

        <div className="workspace">
          <section className="panel scanner" aria-labelledby="scanner-title">
            <div className="panel-head">
              <div className="panel-heading"><span className="panel-icon"><ScanLine size={21} /></span>
                <div><h2 id="scanner-title">Waste scanner</h2><p>Scan with your camera or choose a photo</p></div>
              </div>
              <span className={`status ${active && !error ? 'live' : ''} ${demo ? 'is-demo' : ''}`}><i />{status}</span>
            </div>
            <div className="mode-group" role="group" aria-label="Scan mode">
              <button type="button" aria-pressed={scanKind === 'single'} disabled={busy} onClick={() => { reset(); setScanKind('single'); }}>Single item</button>
              <button type="button" aria-pressed={scanKind === 'guided'} disabled={busy} onClick={() => { reset(); setScanKind('guided'); }}>Two items (guided)</button>
              <button type="button" aria-pressed={scanKind === 'objects'} disabled={busy} onClick={() => { reset(); setScanKind('objects'); }}>Multiple items</button>
            </div>
            <p className="mode-help">{scanKind === 'single' ? 'Center one waste item. The model estimates the material group for the whole frame.' : scanKind === 'guided' ? 'Place one item on each side of the line. Keep the middle empty.' : 'Experimental: separate visible items for boxes. Use Guided mode for a two-item mixed check.'}</p>
            <div className="preview">
              <div className="preview-top"><span><span className="feed-dot" /> {demo ? 'SAMPLE FRAME' : photo ? 'PHOTO' : 'CAMERA VIEW'}</span><span>{demo ? 'SIMULATED' : photo ? 'SELECTED FILE' : '01 / LIVE FEED'}</span></div>
              <div className="preview-body">
                <div className="live-frame" hidden={!active} style={{ aspectRatio: videoSize ? `${videoSize.width} / ${videoSize.height}` : '4 / 3' }}>
                  <video ref={videoRef} autoPlay playsInline muted aria-label="Live camera"
                    onLoadedMetadata={(event) => {
                      const video = event.currentTarget;
                      if (!video.videoWidth) return;
                      const facing = streamRef.current?.getVideoTracks()[0]?.getSettings().facingMode;
                      setVideoSize({ width: video.videoWidth, height: video.videoHeight, mirrored: facing === 'user' });
                    }}
                    className={videoSize?.mirrored ? 'mirror' : ''} />
                  <Boxes items={frame?.items} width={dimensions[0]} height={dimensions[1]} mirrored={videoSize?.mirrored} />
                  {scanKind === 'guided' && <div className="guide-divider" aria-hidden="true" />}
                </div>
                {demo && <DemoScene />}
                {photoUrl && photo && <div className="photo-frame"><img src={photoUrl} alt="Selected waste photo" /><Boxes items={frame?.items} width={dimensions[0]} height={dimensions[1]} />{scanKind === 'guided' && <div className="guide-divider" aria-hidden="true" />}</div>}
                {!active && !demo && !(photo && photoUrl) && <div className="standby">
                  <div className="focus-frame"><Camera size={31} strokeWidth={1.5} /></div>
                  <strong>{mode === 'starting' ? 'Connecting to camera' : mode === 'uploading' ? 'Preparing photo' : 'Camera is off'}</strong>
                  <p>{mode === 'starting' ? 'Allow camera access when your browser asks.' : API ? 'Start a scan to see what belongs in each group.' : 'Try the demo to see how waste is sorted.'}</p>
                </div>}
              </div>
            </div>
            {error && <p className="error" role="alert"><AlertTriangle size={17} />{error}</p>}
            <div className="controls">
              {busy
                ? <button type="button" className="button button-stop" onClick={reset}><Square size={16} />{active ? 'Stop scan' : 'Cancel'}</button>
                : <button type="button" className="button button-primary" disabled={!API} onClick={startCamera}><Camera size={18} />Start scan</button>}
              <input ref={imageInput} type="file" hidden aria-label="Waste photo" accept="image/jpeg,image/png,image/webp" onChange={scanPhoto} />
              <button type="button" className="button button-secondary" disabled={!API || busy} onClick={() => imageInput.current?.click()}>Choose photo</button>
              <button type="button" className="button button-secondary" onClick={() => { reset(); if (!demo) setMode('demo'); }}><FlaskConical size={17} />{demo ? 'Exit demo' : 'Try demo'}</button>
            </div>
            <p className="scanner-note">{demo ? 'Sample results only. No camera or detection API is used.' : !API ? 'Live detection is not connected on this site. Try the sample demo.' : 'Live scanning sends camera frames to the configured detection API.'}</p>
          </section>

          <section className="panel analysis" aria-labelledby="analysis-title">
            <div className="panel-head">
              <div className="panel-heading"><span className="panel-icon"><ArrowDownRight size={21} /></span>
                <div><h2 id="analysis-title">Scan results</h2><p>{demo || results?.mock ? 'Simulated results' : 'Updates with each detection'}</p></div>
              </div>
            </div>
            {results?.mixed_waste && <div className="mixed" role="status"><AlertTriangle size={18} /><div><strong>Mixed waste detected</strong><p>Separate the two categories before disposal.</p></div></div>}
            {noDetail && <div className="estimate" role="status"><p className="estimate-label">No usable visual detail</p><p>Show a waste item in better light and make sure the camera is uncovered.</p></div>}
            {!noDetail && !demo && results?.mode === 'objects' && !results.mixed_waste && (
              <div className="estimate" role="status">
                <p className="estimate-label">Mixed waste not confirmed</p>
                <p>Items can be missed when they overlap. Separate two items and use Guided mode to check.</p>
              </div>
            )}
            {noDetail ? null : singleResult ? (
              <div className="estimate" role="status">
                <p className="estimate-label">Whole-frame estimate</p>
                <h3>{estimate?.category || 'Uncertain'}</h3>
                <p>{estimate ? `Model score: ${percent(estimate.confidence)}. This is a frame-level estimate, not an object box.` : 'Center one waste item in better light and try again.'}</p>
              </div>
            ) : guidedResult ? <div className="estimate" role="status">
              <p className="estimate-label">Guided two-item estimates</p>
              <p><b>Left:</b> {(videoSize?.mirrored ? results.slot_estimates?.right : results.slot_estimates?.left)?.category || 'Uncertain'}</p>
              <p><b>Right:</b> {(videoSize?.mirrored ? results.slot_estimates?.left : results.slot_estimates?.right)?.category || 'Uncertain'}</p>
              <p>These are side-of-frame estimates. Use one item on each side.</p>
            </div> : <>
              <div className="categories">
                <Category category={BIO} labels={results?.detected_bio || []} />
                <Category category={NONBIO} labels={results?.detected_nonbio || []} />
              </div>
              <div className="detections">
                <h3>Detected objects <span>{items.length}</span></h3>
                {items.length ? <ul>{items.map((item, index) => (
                  <li key={index}><span className={`item-dot ${kind(item.category)}`} /><div><strong>{format(item.label)}</strong><small>{item.category}</small></div><span className="confidence">{percent(item.confidence) || (demo ? 'Sample' : '—')}</span></li>
                ))}</ul> : <p className="empty" role="status">{error && active ? 'Waiting for the API to reconnect.' : mode === 'uploading' ? 'Analyzing your photo…' : results ? 'No confident waste objects detected. Try better light or bring the camera closer.' : active ? 'Waiting for the first camera frame…' : API ? 'Start a scan or choose a waste photo.' : 'Try the demo to see sample results here.'}</p>}
              </div>
            </>}
          </section>
        </div>
        <section id="guide" className="sorting-guide" aria-labelledby="guide-title">
          <h2 id="guide-title">Sorting guide</h2>
          <div><Leaf size={18} /><p><strong>Biodegradable</strong><span>Food scraps and dry leaves break down naturally.</span></p></div>
          <div><Trash2 size={18} /><p><strong>Non-biodegradable</strong><span>Plastic and glass don’t break down quickly. Check local recycling rules.</span></p></div>
        </section>
      </main>
      <footer className="shell footer"><span>ECOVISION AI</span><span>Check local rules before disposing of waste.</span></footer>
    </div>
  );
}

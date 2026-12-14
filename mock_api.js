'use strict';
// Local UI fixture only. Never use this server for model quality evaluations.
const http = require('node:http');
const server = http.createServer((req, res) => {
  res.setHeader('Access-Control-Allow-Origin', '*');
  res.setHeader('Access-Control-Allow-Methods', 'OPTIONS, GET, POST');
  res.setHeader('Access-Control-Allow-Headers', 'Content-Type');
  res.setHeader('Content-Type', 'application/json');
  if (req.method === 'OPTIONS') return res.writeHead(204).end();
  if (req.method === 'GET' && req.url === '/healthz') return res.end(JSON.stringify({ status: 'mock', model_version: 'mock' }));
  if (req.method !== 'POST' || req.url !== '/detect') return res.writeHead(404).end(JSON.stringify({detail:'Not found'}));
  let body = '';
  req.setEncoding('utf8');
  req.on('data', chunk => {
    body += chunk;
    if (body.length > 2_030_000) {
      res.writeHead(413).end(JSON.stringify({detail:'Image request is too large'}));
      req.destroy();
    }
  });
  req.on('end', () => {
    if (res.writableEnded) return;
    let mode;
    try { mode = JSON.parse(body).mode || 'objects'; }
    catch { return res.writeHead(400).end(JSON.stringify({detail:'Expected an image request'})); }
    if (!['single','guided','objects'].includes(mode)) return res.writeHead(422).end(JSON.stringify({detail:'Invalid scan mode'}));
    const single = mode === 'single';
    const guided = mode === 'guided';
    const objects = mode === 'objects';
    res.end(JSON.stringify({
      success: true, mock: true, mode, model_version: 'mock', image_size: [640,480],
      frame_estimate: single ? {category:'Biodegradable',confidence:.8,source:'whole_frame'} : null,
      slot_estimates: guided ? {left:{category:'Biodegradable',confidence:.8},right:{category:'Non-Biodegradable',confidence:.82}} : null,
      detected_bio: objects ? ['Sample biodegradable item'] : [],
      detected_nonbio: objects ? ['Sample non-biodegradable item'] : [],
      mixed_waste: !single,
      items: objects ? [
        {box:[100,100,230,260],label:'Sample biodegradable item',confidence:.8,category:'Biodegradable'},
        {box:[340,140,540,350],label:'Sample non-biodegradable item',confidence:.82,category:'Non-Biodegradable'},
      ] : [],
    }));
  });
});
server.listen(8000, '127.0.0.1', () => console.log('EcoVision fixture API: http://127.0.0.1:8000 (simulated only)'));

const http = require('http');

const server = http.createServer((req, res) => {
  // CORS headers
  res.setHeader('Access-Control-Allow-Origin', '*');
  res.setHeader('Access-Control-Allow-Methods', 'OPTIONS, POST');
  res.setHeader('Access-Control-Allow-Headers', 'Content-Type');

  if (req.method === 'OPTIONS') {
    res.writeHead(200);
    res.end();
    return;
  }

  if (req.method === 'POST' && req.url === '/detect') {
    let body = '';
    req.on('data', chunk => {
      body += chunk.toString();
    });
    req.on('end', () => {
      // Mock a detection randomly (Biodegradable vs Non-Biodegradable)
      const isBio = Math.random() > 0.5;
      const isMixed = Math.random() > 0.8;
      
      const response = {
        success: true,
        detected_bio: isBio || isMixed ? ["apple_core", "paper"] : [],
        detected_nonbio: !isBio || isMixed ? ["plastic_bottle"] : [],
        mixed_waste: isMixed,
        items: [],
        image_size: [640, 480]
      };

      if (isBio || isMixed) {
        response.items.push({
          box: [100, 100, 300, 300], // x1, y1, x2, y2
          label: "apple_core",
          confidence: 0.92,
          category: "Biodegradable"
        });
      }
      
      if (!isBio || isMixed) {
         response.items.push({
          box: [320, 150, 500, 350],
          label: "plastic_bottle",
          confidence: 0.88,
          category: "Non-Biodegradable"
        });
      }

      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify(response));
    });
  } else {
    res.writeHead(404);
    res.end();
  }
});

server.listen(8000, () => {
  console.log('Mock API server listening on port 8000');
});

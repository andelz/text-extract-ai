import express from 'express';
import multer from 'multer';
import http from 'node:http';
import { WebSocketServer, type WebSocket } from 'ws';
import { getModelManager } from './model-manager.js';
import { getInferenceService } from './inference.js';
import {
  extractInvoiceWithRegex,
  type SchemaField,
} from '@text-extract-ai/shared';

const BASE_PORT = 32189;
const MAX_PORT = 32199;

let httpServer: http.Server | null = null;
let wss: WebSocketServer | null = null;
const wsClients = new Set<WebSocket>();

export function broadcastWs(event: string, data: unknown): void {
  const message = JSON.stringify({ event, data });
  for (const client of wsClients) {
    if (client.readyState === 1) {
      client.send(message);
    }
  }
}

async function tryListen(server: http.Server, port: number): Promise<boolean> {
  return new Promise((resolve) => {
    server.once('error', () => resolve(false));
    server.listen(port, '127.0.0.1', () => resolve(true));
  });
}

export async function startServer(): Promise<{ port: number }> {
  const app = express();
  const upload = multer({ storage: multer.memoryStorage() });
  const modelManager = getModelManager();
  const inference = getInferenceService();

  // CORS — allow localhost and common dev/prod origins
  app.use((_req, res, next) => {
    const origin = _req.headers.origin;
    if (
      origin &&
      (origin.startsWith('http://localhost') ||
        origin.startsWith('http://127.0.0.1') ||
        origin.startsWith('https://localhost'))
    ) {
      res.setHeader('Access-Control-Allow-Origin', origin);
    }
    res.setHeader('Access-Control-Allow-Methods', 'GET, POST, DELETE, OPTIONS');
    res.setHeader('Access-Control-Allow-Headers', 'Content-Type, Authorization');
    if (_req.method === 'OPTIONS') {
      res.status(204).end();
      return;
    }
    next();
  });

  app.use(express.json());

  // ─── Health / Discovery ───────────────────────────────────────────────

  app.get('/health', (_req, res) => {
    res.json({
      status: 'ready',
      version: '1.0.0',
      models: modelManager.listModels(),
      inference: {
        loaded: inference.isLoaded(),
        modelId: inference.getLoadedModelId(),
        device: inference.getDevice(),
      },
    });
  });

  // ─── Extraction ───────────────────────────────────────────────────────

  app.post('/extract', upload.single('file'), async (req, res) => {
    if (!req.file) {
      res.status(400).json({ error: 'No file uploaded' });
      return;
    }

    const schemaJson = req.body?.schema;
    if (!schemaJson) {
      res.status(400).json({ error: 'No schema provided' });
      return;
    }

    try {
      const schema: SchemaField[] = JSON.parse(schemaJson);
      broadcastWs('extraction:progress', { stage: 'parsing', progress: 0 });

      // Parse document to get text (using sharp for images, or basic buffer for PDFs)
      const fileBuffer = req.file.buffer;
      const fileName = req.file.originalname.toLowerCase();

      broadcastWs('extraction:progress', { stage: 'regex', progress: 0.2 });

      // For now, extract text from the buffer (basic approach)
      // Full PDF parsing will be added when we integrate document-parser
      const text = fileBuffer.toString('utf-8');

      // Step 1: Regex extraction
      const regexResults = extractInvoiceWithRegex(text, schema);
      const method: Record<string, string> = {};
      for (const key of Object.keys(regexResults)) method[key] = 'regex';

      broadcastWs('extraction:progress', { stage: 'llm', progress: 0.4 });

      // Step 2: LLM extraction (if model loaded)
      let llmResults: Record<string, unknown> = {};
      if (inference.isLoaded()) {
        try {
          llmResults = await inference.extractFields(
            fileBuffer,
            fileName,
            schema,
            regexResults,
            (progress) => broadcastWs('extraction:progress', { stage: 'llm', progress: 0.4 + progress * 0.5 })
          );
          for (const key of Object.keys(llmResults)) {
            method[key] = 'gemma3n-native';
          }
        } catch (err) {
          console.warn('LLM extraction failed:', (err as Error).message);
        }
      }

      // Merge: LLM takes precedence
      const extraction = { ...regexResults, ...llmResults };

      broadcastWs('extraction:complete', { fieldCount: Object.keys(extraction).length });
      res.json({ extraction, method });
    } catch (err) {
      const message = (err as Error).message;
      broadcastWs('extraction:error', { error: message });
      res.status(500).json({ error: message });
    }
  });

  // ─── Model Management ─────────────────────────────────────────────────

  app.get('/models', (_req, res) => {
    res.json(modelManager.listModels());
  });

  app.post('/models/:id/download', async (req, res) => {
    const modelId = decodeURIComponent(req.params['id']);
    try {
      await modelManager.downloadModel(modelId, (progress) => {
        broadcastWs('model:download-progress', { modelId, progress });
      });
      res.json({ status: 'downloaded', modelId });
    } catch (err) {
      res.status(500).json({ error: (err as Error).message });
    }
  });

  app.post('/models/:id/load', async (req, res) => {
    const modelId = decodeURIComponent(req.params['id']);
    try {
      broadcastWs('model:load-progress', { modelId, progress: 0 });
      await inference.loadModel(modelId, (progress) => {
        broadcastWs('model:load-progress', { modelId, progress });
      });
      broadcastWs('model:load-progress', { modelId, progress: 1 });
      res.json({ status: 'loaded', modelId });
    } catch (err) {
      res.status(500).json({ error: (err as Error).message });
    }
  });

  app.delete('/models/:id', async (req, res) => {
    const modelId = decodeURIComponent(req.params['id']);
    try {
      await modelManager.deleteModel(modelId);
      res.json({ status: 'deleted', modelId });
    } catch (err) {
      res.status(500).json({ error: (err as Error).message });
    }
  });

  // ─── Simple Models UI ─────────────────────────────────────────────────

  app.get('/ui/models', (_req, res) => {
    res.send(`<!DOCTYPE html>
<html><head><title>Models</title>
<style>body{font-family:system-ui;padding:20px;background:#1e1e2e;color:#cdd6f4}
h2{margin-top:0}.model{padding:12px;background:#313244;border-radius:8px;margin:8px 0}
.model-name{font-weight:600}.model-status{color:#a6adc8;font-size:0.9em}
button{background:#89b4fa;color:#1e1e2e;border:none;padding:6px 16px;border-radius:4px;cursor:pointer;margin-top:6px}
button:hover{background:#74c7ec}</style></head>
<body><h2>Model Management</h2><div id="models">Loading...</div>
<script>
async function refresh(){
  const r=await fetch('/models');const models=await r.json();
  const el=document.getElementById('models');
  el.innerHTML=models.map(m=>\`<div class="model">
    <div class="model-name">\${m.id}</div>
    <div class="model-status">Status: \${m.status} | Size: \${m.size||'unknown'}</div>
    \${m.status==='available'?'<button onclick="dl(\\''+m.id+'\\')">Download</button>':''}
    \${m.status==='downloaded'?'<button onclick="load(\\''+m.id+'\\')">Load</button>':''}
  </div>\`).join('');
}
async function dl(id){await fetch('/models/'+encodeURIComponent(id)+'/download',{method:'POST'});refresh()}
async function load(id){await fetch('/models/'+encodeURIComponent(id)+'/load',{method:'POST'});refresh()}
refresh();
</script></body></html>`);
  });

  // ─── Start server ─────────────────────────────────────────────────────

  httpServer = http.createServer(app);

  // WebSocket server on the same port
  wss = new WebSocketServer({ server: httpServer, path: '/ws' });
  wss.on('connection', (ws) => {
    wsClients.add(ws);
    ws.on('close', () => wsClients.delete(ws));
  });

  // Try ports in range
  for (let port = BASE_PORT; port <= MAX_PORT; port++) {
    if (await tryListen(httpServer, port)) {
      return { port };
    }
  }

  throw new Error(`Could not bind to any port in range ${BASE_PORT}-${MAX_PORT}`);
}

export function stopServer(): void {
  if (wss) {
    for (const client of wsClients) client.close();
    wsClients.clear();
    wss.close();
    wss = null;
  }
  if (httpServer) {
    httpServer.close();
    httpServer = null;
  }
}

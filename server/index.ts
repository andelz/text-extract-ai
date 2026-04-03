import express from 'express';
import cors from 'cors';
import multer from 'multer';
import { readFile } from 'fs/promises';
import { LiteParse } from '@llamaindex/liteparse';
import { extractInvoice } from './extract.js';

const app = express();
const upload = multer({ storage: multer.memoryStorage() });
const liteParse = new LiteParse({ ocrEnabled: true, outputFormat: 'json' });

// Load invoice schema
const schemaPath = new URL('../src/app/invoice.schema.json', import.meta.url);
const invoiceSchema = JSON.parse(await readFile(schemaPath, 'utf-8'));

app.use(cors());
app.use(express.json());

// Parse only
app.post('/api/parse', upload.single('file'), async (req, res) => {
  if (!req.file) {
    res.status(400).json({ error: 'No file uploaded' });
    return;
  }
  try {
    const result = await liteParse.parse(req.file.buffer);
    res.json(result);
  } catch (err: unknown) {
    const message = err instanceof Error ? err.message : 'Parse failed';
    console.error('Parse error:', message);
    res.status(500).json({ error: message });
  }
});

// Parse + extract invoice fields
app.post('/api/extract', upload.single('file'), async (req, res) => {
  if (!req.file) {
    res.status(400).json({ error: 'No file uploaded' });
    return;
  }
  try {
    const name = req.file.originalname;
    console.log(`\n[${name}] Parsing...`);
    const parseResult = await liteParse.parse(req.file.buffer);
    console.log(`[${name}] Extracting fields...`);
    const { extraction, method } = await extractInvoice(parseResult.text, invoiceSchema, parseResult.pages);
    console.log(`[${name}] Done — ${Object.keys(extraction).length} fields extracted.`);
    res.json({ parseResult, extraction, method, schema: invoiceSchema });
  } catch (err: unknown) {
    const message = err instanceof Error ? err.message : 'Extraction failed';
    console.error('Extract error:', message);
    res.status(500).json({ error: message });
  }
});

// Schema endpoint
app.get('/api/schema', (_req, res) => {
  res.json(invoiceSchema);
});

const port = 3000;
app.listen(port, () => {
  console.log(`Extraction server running on http://localhost:${port}`);
});

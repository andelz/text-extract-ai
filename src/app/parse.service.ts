import { Injectable, inject } from '@angular/core';
import { DocumentParserService } from './document-parser.service';
import { LocalLlmService } from './local-llm.service';
import { extractInvoiceWithRegex } from './extract';

export interface TextItem {
  text: string;
  x: number;
  y: number;
  width: number;
  height: number;
  fontName?: string;
  fontSize?: number;
}

export interface ParsedPage {
  pageNum: number;
  text: string;
  textItems: TextItem[];
  width: number;
  height: number;
}

export interface ParseResult {
  text: string;
  pages: ParsedPage[];
  totalPages: number;
}

export interface SchemaField {
  id: string;
  description: string;
  propertyType: string;
  cardinality: string;
  required: boolean;
  columnDefinitions?: SchemaField[];
}

export interface ExtractionResult {
  parseResult: ParseResult;
  extraction: Record<string, unknown>;
  method: Record<string, string>;
  schema: SchemaField[];
  llmError?: string;
}

@Injectable({ providedIn: 'root' })
export class ParseService {
  private parser = inject(DocumentParserService);
  private llm = inject(LocalLlmService);

  async extract(file: File, schema: SchemaField[]): Promise<ExtractionResult> {
    const isPdf = file.type === 'application/pdf' || file.name.toLowerCase().endsWith('.pdf');

    // Step 1: Parse document text (PDF.js or Tesseract.js) — used for regex + WASM fallback
    const parseResult = await this.parser.parse(file);

    // Step 2: Optional regex pre-extraction for invoice schemas
    const regexResults = extractInvoiceWithRegex(parseResult.text, schema, parseResult.pages);
    const method: Record<string, string> = {};
    for (const key of Object.keys(regexResults)) method[key] = 'regex';

    // Step 3: LLM extraction
    //   WebGPU → Gemma 4 vision (page images)
    //   WASM   → Gemma 3 text (extracted text)
    let llmResults: Record<string, unknown> = {};
    if (this.llm.isReady()) {
      try {
        let pageImages: Blob[] | undefined;
        if (this.llm.isVision()) {
          pageImages = isPdf
            ? await this.parser.renderPagesToImages(file)
            : await this.parser.fileToImageBlob(file);
        }

        llmResults = await this.llm.extractFields(parseResult.text, schema, regexResults, pageImages);
        const llmMethod = this.llm.isVision() ? 'gemma4-vision' : 'smollm2-wasm';
        for (const key of Object.keys(llmResults)) {
          method[key] = llmMethod;
        }
      } catch (err) {
        const msg = (err as Error).message;
        console.warn('LLM extraction failed:', msg);
        return { parseResult, extraction: regexResults, method, schema, llmError: msg };
      }
    }

    // Merge: LLM takes precedence, regex fills in gaps
    const extraction = { ...regexResults, ...llmResults };

    return { parseResult, extraction, method, schema };
  }
}

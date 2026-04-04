import { Injectable, inject } from '@angular/core';
import { DocumentParserService } from './document-parser.service';
import { LocalLlmService } from './local-llm.service';
import { CompanionService } from './companion.service';
import { extractInvoiceWithRegex } from './extract';
import type {
  TextItem,
  ParsedPage,
  ParseResult,
  SchemaField,
  ExtractionResult,
} from '@text-extract-ai/shared';

// Re-export types for consumers that import from here
export type { TextItem, ParsedPage, ParseResult, SchemaField, ExtractionResult };

@Injectable({ providedIn: 'root' })
export class ParseService {
  private parser = inject(DocumentParserService);
  private llm = inject(LocalLlmService);
  private companion = inject(CompanionService);

  async extract(file: File, schema: SchemaField[]): Promise<ExtractionResult> {
    // Prefer companion (native Electron app) when connected and model loaded
    if (this.companion.connected() && this.companion.loadedModel()) {
      return this.extractViaCompanion(file, schema);
    }

    // Fallback: browser-based extraction pipeline
    return this.extractInBrowser(file, schema);
  }

  private async extractViaCompanion(file: File, schema: SchemaField[]): Promise<ExtractionResult> {
    // Parse locally for the parseResult (we still need it for the UI)
    const parseResult = await this.parser.parse(file);

    try {
      const { extraction, method } = await this.companion.extract(file, schema);
      return { parseResult, extraction, method, schema };
    } catch (err) {
      const msg = (err as Error).message;
      console.warn('Companion extraction failed, falling back to browser:', msg);
      // Fall back to browser pipeline
      return this.extractInBrowser(file, schema, parseResult);
    }
  }

  private async extractInBrowser(
    file: File,
    schema: SchemaField[],
    existingParseResult?: ParseResult
  ): Promise<ExtractionResult> {
    const isPdf = file.type === 'application/pdf' || file.name.toLowerCase().endsWith('.pdf');

    // Step 1: Parse document text (PDF.js or Tesseract.js) — used for regex + WASM fallback
    const parseResult = existingParseResult ?? await this.parser.parse(file);

    // Step 2: Optional regex pre-extraction for invoice schemas
    const regexResults = extractInvoiceWithRegex(parseResult.text, schema, parseResult.pages);
    const method: Record<string, string> = {};
    for (const key of Object.keys(regexResults)) method[key] = 'regex';

    // Step 3: LLM extraction
    //   WebGPU → Gemma 4 vision (page images)
    //   WASM   → SmolLM2 text (extracted text)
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

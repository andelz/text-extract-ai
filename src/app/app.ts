import { DecimalPipe, KeyValuePipe } from '@angular/common';
import { Component, inject, signal } from '@angular/core';
import { FormsModule } from '@angular/forms';
import {
  ExtractionResult,
  ParsedPage,
  ParseResult,
  ParseService,
  SchemaField,
} from './parse.service';
import { LocalLlmService } from './local-llm.service';
import invoiceSchema from './invoice.schema.json';

@Component({
  selector: 'app-root',
  imports: [DecimalPipe, KeyValuePipe, FormsModule],
  templateUrl: './app.html',
  styleUrl: './app.scss',
})
export class App {
  private parseService = inject(ParseService);
  protected llm = inject(LocalLlmService);
  protected readonly fileName = signal('');
  protected readonly parsing = signal(false);
  protected readonly extracting = signal(false);
  protected readonly extractionStep = signal('');
  protected readonly error = signal('');
  protected readonly result = signal<ParseResult | null>(null);
  protected readonly selectedPage = signal<ParsedPage | null>(null);
  protected readonly extraction = signal<Record<string, unknown> | null>(null);
  protected readonly schema = signal<SchemaField[]>(invoiceSchema as SchemaField[]);
  protected readonly schemaName = signal('Invoice (default)');
  protected readonly method = signal<Record<string, string>>({});

  protected onFileSelected(event: Event): void {
    const input = event.target as HTMLInputElement;
    const file = input.files?.[0];
    if (file) {
      this.extractFile(file);
    }
  }

  protected onDrop(event: DragEvent): void {
    event.preventDefault();
    const file = event.dataTransfer?.files[0];
    if (file) {
      this.extractFile(file);
    }
  }

  protected onDragOver(event: DragEvent): void {
    event.preventDefault();
  }

  protected async onSchemaSelected(event: Event): Promise<void> {
    const input = event.target as HTMLInputElement;
    const file = input.files?.[0];
    if (!file) return;

    try {
      const text = await file.text();
      const parsed = JSON.parse(text);
      const fields: SchemaField[] = Array.isArray(parsed) ? parsed : parsed.fields ?? parsed.schema ?? [];
      if (!fields.length || !fields[0].id || !fields[0].description) {
        throw new Error('Invalid schema: expected array of { id, description, propertyType, ... }');
      }
      this.schema.set(fields);
      this.schemaName.set(file.name);
    } catch (err) {
      this.error.set(`Schema error: ${(err as Error).message}`);
    }
  }

  protected resetSchema(): void {
    this.schema.set(invoiceSchema as SchemaField[]);
    this.schemaName.set('Invoice (default)');
  }

  protected selectPage(page: ParsedPage): void {
    this.selectedPage.set(page);
  }

  protected fieldLabel(id: string): string {
    return id.replace(/^[^:]+:/, '');
  }

  protected isTable(value: unknown): value is Record<string, unknown>[] {
    return Array.isArray(value) && value.length > 0 && typeof value[0] === 'object';
  }

  protected tableColumns(rows: Record<string, unknown>[]): string[] {
    return Object.keys(rows[0]);
  }

  protected async loadModel(): Promise<void> {
    try {
      await this.llm.loadModel();
    } catch {
      // error is already set in the service
    }
  }

  protected async switchModel(): Promise<void> {
    await this.llm.unload();
  }

  private async extractFile(file: File): Promise<void> {
    this.fileName.set(file.name);
    this.parsing.set(true);
    this.extracting.set(true);
    this.error.set('');
    this.result.set(null);
    this.selectedPage.set(null);
    this.extraction.set(null);

    try {
      this.extractionStep.set('Parsing document...');
      const res = await this.parseService.extract(file, this.schema());
      this.result.set(res.parseResult);
      this.extraction.set(res.extraction);
      this.method.set(res.method);
      if (res.llmError) {
        this.error.set(`LLM extraction failed: ${res.llmError}`);
      }
      if (res.parseResult.pages?.length) {
        this.selectedPage.set(res.parseResult.pages[0]);
      }
    } catch (err) {
      this.error.set((err as Error).message || 'Failed to extract document');
    } finally {
      this.parsing.set(false);
      this.extracting.set(false);
      this.extractionStep.set('');
    }
  }
}

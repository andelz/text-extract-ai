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
  cardinality?: string;
  required?: boolean;
  columnDefinitions?: SchemaField[];
}

export interface ExtractionResult {
  parseResult: ParseResult;
  extraction: Record<string, unknown>;
  method: Record<string, string>;
  schema: SchemaField[];
  llmError?: string;
}

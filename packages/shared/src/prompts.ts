import type { SchemaField } from './types.js';

// ─── Generic LLM prompt builder ─────────────────────────────────────────────

export function buildExtractionPrompt(
  text: string,
  schema: SchemaField[],
  alreadyExtracted?: Record<string, unknown>
): string {
  const fieldDescriptions = schema.map((f) => {
    if (f.columnDefinitions) {
      const cols = f.columnDefinitions
        .map((c) => `    - "${c.id}": ${c.description} (${c.propertyType})`)
        .join('\n');
      return `- "${f.id}": ${f.description} (table)\n  Columns:\n${cols}`;
    }
    return `- "${f.id}": ${f.description} (${f.propertyType})`;
  });

  const alreadySection = alreadyExtracted && Object.keys(alreadyExtracted).length > 0
    ? `\nALREADY EXTRACTED (do not re-extract these):\n${JSON.stringify(alreadyExtracted, null, 2)}\n`
    : '';

  return `Extract the following fields from this document text. Return ONLY a JSON object.

FIELDS TO EXTRACT:
${fieldDescriptions.join('\n')}
${alreadySection}
DOCUMENT TEXT:
${text}

Rules:
- Return valid JSON only, no markdown.
- For "datetime" fields use YYYY-MM-DD.
- For "decimal" fields use numbers.
- For "table" fields return arrays of row objects with column IDs as keys.
- Omit fields not found in the text.`;
}

// ─── Vision prompt for multimodal models ────────────────────────────────────

export function buildVisionExtractionPrompt(
  schema: SchemaField[],
  alreadyExtracted?: Record<string, unknown>
): string {
  const fieldDescriptions = schema.map((f) => {
    if (f.columnDefinitions) {
      const cols = f.columnDefinitions
        .map((c) => `    - "${c.id}": ${c.description} (${c.propertyType})`)
        .join('\n');
      return `- "${f.id}": ${f.description} (table)\n  Columns:\n${cols}`;
    }
    return `- "${f.id}": ${f.description} (${f.propertyType})`;
  });

  const alreadySection = alreadyExtracted && Object.keys(alreadyExtracted).length > 0
    ? `\nALREADY EXTRACTED (do not re-extract these):\n${JSON.stringify(alreadyExtracted, null, 2)}\n`
    : '';

  return `You are a data extraction agent. Extract the following fields from the provided document image into a valid JSON object.

FIELDS TO EXTRACT:
${fieldDescriptions.join('\n')}
${alreadySection}
Rules:
- Return valid JSON only, no markdown, no explanation.
- For "datetime" fields use YYYY-MM-DD.
- For "decimal" fields use numbers.
- For "table" fields return arrays of row objects with column IDs as keys.
- Omit fields not found in the document.`;
}

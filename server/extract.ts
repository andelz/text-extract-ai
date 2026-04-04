/**
 * Hybrid invoice field extraction:
 * 1. Regex patterns for structured fields (shared package)
 * 2. Claude API for ambiguous fields (names, addresses, descriptions)
 */

import Anthropic from '@anthropic-ai/sdk';
import {
  extractInvoiceWithRegex,
  type SchemaField,
  type ParsedPage,
  type TextItem,
} from '@text-extract-ai/shared';

const hasApiKey = !!process.env['ANTHROPIC_API_KEY'];
const anthropic = hasApiKey ? new Anthropic() : null;

if (hasApiKey) {
  console.log('Claude API key found — hybrid extraction enabled.');
} else {
  console.log('No ANTHROPIC_API_KEY set — using regex-only extraction.');
}

/**
 * Adapt LiteParse pages (which use `str`) to shared TextItem format (which uses `text`).
 */
function normalizePagesFromLiteParse(pages?: any[]): ParsedPage[] | undefined {
  if (!pages?.length) return undefined;
  return pages.map((page) => ({
    ...page,
    textItems: page.textItems?.map((item: any) => ({
      ...item,
      text: item.str ?? item.text,
    })) as TextItem[],
  }));
}

// --- Claude API for ambiguous fields ---

const CLAUDE_FIELDS = [
  'appSysteminvoice:sellerName',
  'appSysteminvoice:sellerAddressLine1',
  'appSysteminvoice:sellerAddressLine2',
  'appSysteminvoice:sellerCity',
  'appSysteminvoice:sellerPostCode',
  'appSysteminvoice:sellerCountryCode',
  'appSysteminvoice:sellerCountrySubdivision',
  'appSysteminvoice:sellerTaxRegistrationIdentifier',
  'appSysteminvoice:paymentAccountName',
  'appSysteminvoice:paymentTerms',
  'appSysteminvoice:buyerReference',
  'appSysteminvoice:purchaseOrderReference',
  'appSysteminvoice:buyerName',
  'appSysteminvoice:buyerAddressLine1',
  'appSysteminvoice:buyerAddressLine2',
  'appSysteminvoice:buyerCity',
  'appSysteminvoice:buyerPostCode',
  'appSysteminvoice:buyerCountryCode',
  'appSysteminvoice:buyerCountrySubdivision',
  'appSysteminvoice:deliverToPartyName',
  'appSysteminvoice:deliverToAddressLine1',
  'appSysteminvoice:deliverToCity',
  'appSysteminvoice:deliverToPostCode',
  'appSysteminvoice:deliverToCountryCode',
  'appSysteminvoice:VATBreakdown',
  'appSysteminvoice:invoiceLine',
];

export async function extractWithClaude(
  text: string,
  schema: SchemaField[],
  regexResults: Record<string, unknown>
): Promise<Record<string, unknown>> {
  const fieldsToExtract = schema.filter((f) => CLAUDE_FIELDS.includes(f.id));

  const fieldDescriptions = fieldsToExtract.map((f) => {
    if (f.columnDefinitions) {
      const cols = f.columnDefinitions
        .map((c) => `    - "${c.id}": ${c.description} (${c.propertyType})`)
        .join('\n');
      return `- "${f.id}": ${f.description} (table)\n  Columns:\n${cols}`;
    }
    return `- "${f.id}": ${f.description} (${f.propertyType})`;
  });

  const prompt = `Extract the following fields from this invoice text. Return ONLY a JSON object.

FIELDS TO EXTRACT:
${fieldDescriptions.join('\n')}

ALREADY EXTRACTED (do not re-extract these):
${JSON.stringify(regexResults, null, 2)}

INVOICE TEXT:
${text}

Rules:
- Return valid JSON only, no markdown.
- For "datetime" fields use YYYY-MM-DD.
- For "decimal" fields use numbers.
- For "table" fields return arrays of row objects with column IDs as keys.
- Omit fields not found in the text.`;

  const response = await anthropic!.messages.create({
    model: 'claude-sonnet-4-20250514',
    max_tokens: 2048,
    messages: [{ role: 'user', content: prompt }],
  });

  const content = response.content[0];
  if (content.type !== 'text') return {};

  // Strip potential markdown fences
  const jsonStr = content.text.replace(/^```(?:json)?\n?|\n?```$/g, '').trim();
  return JSON.parse(jsonStr);
}

export async function extractInvoice(
  text: string,
  schema: SchemaField[],
  rawPages?: any[]
): Promise<{ extraction: Record<string, unknown>; method: Record<string, string> }> {
  // Normalize LiteParse pages (str → text)
  const pages = normalizePagesFromLiteParse(rawPages);

  // Step 1: Regex + spatial extraction (instant) — from shared package
  console.log('  [1/2] Regex + spatial extraction...');
  const regexResults = extractInvoiceWithRegex(text, schema, pages);
  console.log(`  [1/2] Extracted ${Object.keys(regexResults).length} fields`);

  // Track which method found each field
  const method: Record<string, string> = {};
  for (const key of Object.keys(regexResults)) method[key] = 'regex';

  // Step 2: Claude for remaining fields (if API key available)
  let claudeResults: Record<string, unknown> = {};
  if (anthropic) {
    console.log('  [2/2] Claude API extraction...');
    try {
      claudeResults = await extractWithClaude(text, schema, regexResults);
      console.log(`  [2/2] Claude extracted ${Object.keys(claudeResults).length} fields`);
      for (const key of Object.keys(claudeResults)) {
        if (!method[key]) method[key] = 'claude';
      }
    } catch (err) {
      console.warn('  [2/2] Claude API failed, continuing with regex results only:', (err as Error).message);
    }
  } else {
    console.log('  [2/2] Skipped (no API key)');
  }

  // Merge: regex results take precedence for fields they handle
  const extraction = { ...claudeResults, ...regexResults };

  return { extraction, method };
}

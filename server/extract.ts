/**
 * Hybrid invoice field extraction:
 * 1. Regex patterns for structured fields (dates, amounts, IBANs, VAT IDs, etc.)
 * 2. Claude API for ambiguous fields (names, addresses, descriptions)
 */

import Anthropic from '@anthropic-ai/sdk';

const hasApiKey = !!process.env['ANTHROPIC_API_KEY'];
const anthropic = hasApiKey ? new Anthropic() : null;

if (hasApiKey) {
  console.log('Claude API key found — hybrid extraction enabled.');
} else {
  console.log('No ANTHROPIC_API_KEY set — using regex-only extraction.');
}

// --- Spatial types ---

interface TextItem {
  str: string;
  x: number;
  y: number;
  width: number;
  height: number;
  fontName?: string;
  fontSize?: number;
}

interface ParsedPage {
  pageNum: number;
  text: string;
  textItems: TextItem[];
  width: number;
  height: number;
}

// --- Spatial grouping utilities ---

/**
 * Find text items whose text matches a regex pattern.
 */
function findItemsByPattern(items: TextItem[], pattern: RegExp): TextItem[] {
  return items.filter((item) => pattern.test(item.str));
}

/**
 * Find the closest value near a label item — to its right or below it.
 * Returns the matching text item or null.
 */
function findNearbyValue(
  label: TextItem,
  allItems: TextItem[],
  valuePattern: RegExp,
  pageHeight: number
): TextItem | null {
  // Tolerance: items on the "same line" if y difference < this fraction of page height
  const lineThreshold = pageHeight * 0.015;
  // Max vertical distance to search below a label
  const belowMaxDistance = pageHeight * 0.06;

  type Candidate = { item: TextItem; priority: number; distance: number };
  const candidates: Candidate[] = [];

  for (const item of allItems) {
    if (item === label) continue;
    if (!valuePattern.test(item.str.trim())) continue;

    const dy = item.y - label.y;
    const dx = item.x - label.x;

    // Right of label, same line
    if (Math.abs(dy) < lineThreshold && dx > 0) {
      candidates.push({ item, priority: 0, distance: dx });
    }
    // Below label, roughly same x column or indented right
    else if (dy > 0 && dy < belowMaxDistance && dx > -label.width) {
      candidates.push({ item, priority: 1, distance: dy });
    }
  }

  // Sort by priority (right first), then by distance
  candidates.sort((a, b) => a.priority - b.priority || a.distance - b.distance);
  return candidates[0]?.item ?? null;
}

/**
 * Spatial extraction: find a keyword label in the text items, then locate its value nearby.
 */
function spatialExtractValue(
  pages: ParsedPage[],
  labelKeywords: string[],
  valuePattern: RegExp
): string | null {
  const labelPattern = new RegExp(`(?:${labelKeywords.join('|')})`, 'i');

  for (const page of pages) {
    const labels = findItemsByPattern(page.textItems, labelPattern);
    for (const label of labels) {
      const value = findNearbyValue(label, page.textItems, valuePattern, page.height);
      if (value) return value.str.trim();
    }
  }
  return null;
}

// --- Regex-based extractors ---

// --- Multilingual keyword groups ---

const keywords = {
  invoiceNumber: [
    // German
    'Rechnungsnr\\.?', 'Rechnung\\s*Nr\\.?', 'Rechnungsnummer', 'Beleg-?Nr\\.?',
    // English
    'Invoice\\s*(?:No\\.?|Number|#|Num\\.?)', 'Bill\\s*(?:No\\.?|Number)',
    // French
    'Facture\\s*(?:No\\.?|N°|Numéro)', 'N°\\s*(?:de\\s*)?facture',
    // Spanish
    'Factura\\s*(?:No\\.?|Nº|Número)', 'N°?\\s*(?:de\\s*)?factura',
    // Italian
    'Fattura\\s*(?:No\\.?|N\\.|Numero)', 'N\\.?\\s*fattura',
    // Portuguese
    'Fatura\\s*(?:No\\.?|Nº|Número)',
    // Dutch
    'Factuur(?:nummer|\\s*Nr\\.?)',
    // Polish
    'Faktura\\s*(?:Nr\\.?|Numer)',
    // Czech/Slovak
    'Faktura\\s*č\\.?',
    // Turkish
    'Fatura\\s*(?:No\\.?|Numarası)',
  ],
  totalWithVat: [
    // German
    'Gesamtbetrag', 'Rechnungsbetrag', 'Bruttobetrag', 'Endbetrag', 'Zahlbetrag',
    // English
    'Total', 'Amount\\s*due', 'Grand\\s*Total', 'Total\\s*amount', 'Balance\\s*due',
    // French
    'Montant\\s*total', 'Total\\s*TTC', 'Net\\s*[àa]\\s*payer',
    // Spanish
    'Total\\s*factura', 'Importe\\s*total', 'Total\\s*a\\s*pagar',
    // Italian
    'Totale\\s*fattura', 'Importo\\s*totale', 'Totale\\s*da\\s*pagare',
    // Portuguese
    'Total\\s*da\\s*fatura', 'Valor\\s*total',
    // Dutch
    'Totaalbedrag', 'Totaal',
    // Polish
    'Razem', 'Do\\s*zapłaty', 'Suma',
    // Turkish
    'Toplam', 'Genel\\s*Toplam',
  ],
  netAmount: [
    // German
    'Nettobetrag', 'Netto', 'Summe\\s*netto',
    // English
    'Net\\s*(?:total|amount)', 'Subtotal', 'Sub-total', 'Total\\s*excl\\.?\\s*(?:VAT|tax)',
    // French
    'Total\\s*HT', 'Montant\\s*HT', 'Sous-total',
    // Spanish
    'Base\\s*imponible', 'Subtotal', 'Total\\s*sin\\s*IVA',
    // Italian
    'Imponibile', 'Totale\\s*imponibile', 'Subtotale',
    // Portuguese
    'Subtotal', 'Total\\s*sem\\s*IVA',
    // Dutch
    'Nettobedrag', 'Subtotaal', 'Excl\\.?\\s*BTW',
    // Polish
    'Netto', 'Wartość\\s*netto',
    // Turkish
    'Ara\\s*Toplam', 'KDV\\s*Hariç',
  ],
  vatAmount: [
    // German
    'MwSt\\.?', 'USt\\.?', 'Mehrwertsteuer', 'Umsatzsteuer',
    // English
    'VAT', 'Value\\s*Added\\s*Tax', 'Sales\\s*Tax', 'Tax\\s*amount',
    // French
    'TVA', 'Taxe',
    // Spanish
    'IVA', 'Impuesto',
    // Italian
    'IVA', 'Imposta',
    // Portuguese
    'IVA', 'Imposto',
    // Dutch
    'BTW',
    // Polish
    'VAT', 'Podatek',
    // Czech/Slovak
    'DPH',
    // Turkish
    'KDV',
    // Romanian
    'TVA',
    // Swedish/Norwegian/Danish
    'Moms', 'MVA', 'Mva',
  ],
};

function buildKeywordPattern(keys: string[]): RegExp {
  return new RegExp(`(?:${keys.join('|')})[^0-9]*(\\d{1,3}(?:[.,]\\d{3})*[.,]\\d{2})`, 'i');
}

function buildLabelPattern(keys: string[]): RegExp {
  return new RegExp(`(?:${keys.join('|')})\\s*[:\\-]?\\s*([\\w\\-/.]+)`, 'i');
}

// --- Format-based patterns (language-agnostic) ---

const patterns = {
  iban: /\b[A-Z]{2}\d{2}\s?[\dA-Z]{4}\s?[\dA-Z]{4}\s?[\dA-Z]{4}\s?[\dA-Z]{0,4}\s?[\dA-Z]{0,4}\s?[\dA-Z]{0,4}\b/,
  bic: /\b[A-Z]{4}[A-Z]{2}[\dA-Z]{2}(?:[\dA-Z]{3})?\b/,
  vatId: /\b[A-Z]{2}\s?\d{2,12}\b/,
  date: /\b(\d{1,2})[./\-](\d{1,2})[./\-](\d{2,4})\b/g,
  isoDate: /\b(\d{4})-(\d{2})-(\d{2})\b/g,
  currency: /\b(EUR|USD|GBP|CHF|SEK|NOK|DKK|PLN|CZK|HUF|RON|BGN|TRY|BRL|JPY|CNY|INR|AUD|CAD|NZD)\b/i,
  invoiceNumber: buildLabelPattern(keywords.invoiceNumber),
  totalWithVat: buildKeywordPattern(keywords.totalWithVat),
  netAmount: buildKeywordPattern(keywords.netAmount),
  vatAmount: buildKeywordPattern(keywords.vatAmount),
};

function parseDate(match: RegExpMatchArray): string | null {
  const [, a, b, c] = match;
  if (!a || !b || !c) return null;
  const year = c.length === 2 ? `20${c}` : c;
  // Assume DD.MM.YYYY (European format)
  return `${year}-${b.padStart(2, '0')}-${a.padStart(2, '0')}`;
}

function parseAmount(s: string): number {
  // Handle European format: 1.234,56 → 1234.56
  if (s.includes(',') && s.indexOf(',') > s.lastIndexOf('.')) {
    return parseFloat(s.replace(/\./g, '').replace(',', '.'));
  }
  // Handle US format: 1,234.56 → 1234.56
  return parseFloat(s.replace(/,/g, ''));
}

interface SchemaField {
  id: string;
  description: string;
  propertyType: string;
  columnDefinitions?: SchemaField[];
}

// Amount pattern for spatial lookup: matches numbers like 1.234,56 or 1234.56
const AMOUNT_RE = /\d{1,3}(?:[.,]\d{3})*[.,]\d{2}/;
// Alphanumeric value pattern for spatial lookup (invoice numbers, etc.)
const ALPHANUM_RE = /[\w\-/.]+/;

export function extractWithRegex(
  text: string,
  schema: SchemaField[],
  pages?: ParsedPage[]
): Record<string, unknown> {
  const result: Record<string, unknown> = {};

  // Invoice number — spatial first, then regex fallback
  const spatialInvNum = pages?.length
    ? spatialExtractValue(pages, keywords.invoiceNumber, ALPHANUM_RE)
    : null;
  if (spatialInvNum) {
    result['appSysteminvoice:invoiceNumber'] = spatialInvNum;
  } else {
    const invMatch = text.match(patterns.invoiceNumber);
    if (invMatch?.[1]) result['appSysteminvoice:invoiceNumber'] = invMatch[1].trim();
  }

  // Dates — collect all, assign by context
  const dates: string[] = [];
  for (const m of text.matchAll(patterns.date)) {
    const d = parseDate(m);
    if (d) dates.push(d);
  }
  for (const m of text.matchAll(patterns.isoDate)) {
    dates.push(m[0]);
  }
  // First date is usually invoice date, second is often due date
  if (dates[0]) result['appSysteminvoice:invoiceIssueDate'] = dates[0];
  if (dates[1]) result['appSysteminvoice:paymentDueDate'] = dates[1];
  if (dates[2]) result['appSysteminvoice:actualDeliveryDate'] = dates[2];

  // IBAN
  const ibanMatch = text.match(patterns.iban);
  if (ibanMatch) result['appSysteminvoice:paymentAccountIdentifier'] = ibanMatch[0].replace(/\s/g, '');

  // BIC
  const bicMatch = text.match(patterns.bic);
  if (bicMatch) result['appSysteminvoice:paymentServiceProviderIdentifier'] = bicMatch[0];

  // VAT IDs — first is usually seller, second buyer
  const vatMatches = [...text.matchAll(new RegExp(patterns.vatId, 'g'))];
  if (vatMatches[0]) result['appSysteminvoice:sellerVATIdentifier'] = vatMatches[0][0].replace(/\s/g, '');
  if (vatMatches[1]) result['appSysteminvoice:buyerVATIdentifier'] = vatMatches[1][0].replace(/\s/g, '');

  // Currency
  const currMatch = text.match(patterns.currency);
  if (currMatch) result['appSysteminvoice:invoiceCurrencyCode'] = currMatch[1].toUpperCase();

  // Amounts — spatial first, then regex fallback
  const amountFields: Array<{
    key: string;
    keywords: string[];
    pattern: RegExp;
  }> = [
    { key: 'appSysteminvoice:invoiceTotalAmountWithVAT', keywords: keywords.totalWithVat, pattern: patterns.totalWithVat },
    { key: 'appSysteminvoice:invoiceTotalAmountWithoutVAT', keywords: keywords.netAmount, pattern: patterns.netAmount },
    { key: 'appSysteminvoice:invoiceTotalVATAmount', keywords: keywords.vatAmount, pattern: patterns.vatAmount },
  ];

  for (const { key, keywords: kw, pattern } of amountFields) {
    const spatialValue = pages?.length
      ? spatialExtractValue(pages, kw, AMOUNT_RE)
      : null;
    if (spatialValue) {
      result[key] = parseAmount(spatialValue);
    } else {
      const match = text.match(pattern);
      if (match?.[1]) result[key] = parseAmount(match[1]);
    }
  }

  return result;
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

  const response = await anthropic.messages.create({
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
  pages?: ParsedPage[]
): Promise<{ extraction: Record<string, unknown>; method: Record<string, string> }> {
  // Step 1: Regex + spatial extraction (instant)
  console.log('  [1/2] Regex + spatial extraction...');
  const regexResults = extractWithRegex(text, schema, pages);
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

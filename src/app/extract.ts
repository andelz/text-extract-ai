/**
 * Schema-driven document field extraction:
 * 1. Generic LLM prompt builder — works with any schema
 * 2. Optional invoice-specific regex enhancer for common structured fields
 */

import type { ParsedPage, SchemaField, TextItem } from './parse.service';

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

// ─── Invoice-specific regex enhancer (optional) ─────────────────────────────

function findItemsByPattern(items: TextItem[], pattern: RegExp): TextItem[] {
  return items.filter((item) => pattern.test(item.text));
}

function findNearbyValue(
  label: TextItem,
  allItems: TextItem[],
  valuePattern: RegExp,
  pageHeight: number
): TextItem | null {
  const lineThreshold = pageHeight * 0.015;
  const belowMaxDistance = pageHeight * 0.06;

  type Candidate = { item: TextItem; priority: number; distance: number };
  const candidates: Candidate[] = [];

  for (const item of allItems) {
    if (item === label) continue;
    if (!valuePattern.test(item.text.trim())) continue;

    const dy = item.y - label.y;
    const dx = item.x - label.x;

    if (Math.abs(dy) < lineThreshold && dx > 0) {
      candidates.push({ item, priority: 0, distance: dx });
    } else if (dy > 0 && dy < belowMaxDistance && dx > -label.width) {
      candidates.push({ item, priority: 1, distance: dy });
    }
  }

  candidates.sort((a, b) => a.priority - b.priority || a.distance - b.distance);
  return candidates[0]?.item ?? null;
}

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
      if (value) return value.text.trim();
    }
  }
  return null;
}

const invoiceKeywords = {
  invoiceNumber: [
    'Rechnungsnr\\.?', 'Rechnung\\s*Nr\\.?', 'Rechnungsnummer', 'Beleg-?Nr\\.?',
    'Invoice\\s*(?:No\\.?|Number|#|Num\\.?)', 'Bill\\s*(?:No\\.?|Number)',
    'Facture\\s*(?:No\\.?|N°|Numéro)', 'N°\\s*(?:de\\s*)?facture',
    'Factura\\s*(?:No\\.?|Nº|Número)', 'N°?\\s*(?:de\\s*)?factura',
    'Fattura\\s*(?:No\\.?|N\\.|Numero)', 'N\\.?\\s*fattura',
    'Fatura\\s*(?:No\\.?|Nº|Número)',
    'Factuur(?:nummer|\\s*Nr\\.?)',
    'Faktura\\s*(?:Nr\\.?|Numer)',
    'Faktura\\s*č\\.?',
    'Fatura\\s*(?:No\\.?|Numarası)',
  ],
  totalWithVat: [
    'Gesamtbetrag', 'Rechnungsbetrag', 'Bruttobetrag', 'Endbetrag', 'Zahlbetrag',
    'Total', 'Amount\\s*due', 'Grand\\s*Total', 'Total\\s*amount', 'Balance\\s*due',
    'Montant\\s*total', 'Total\\s*TTC', 'Net\\s*[àa]\\s*payer',
    'Total\\s*factura', 'Importe\\s*total', 'Total\\s*a\\s*pagar',
    'Totale\\s*fattura', 'Importo\\s*totale', 'Totale\\s*da\\s*pagare',
    'Total\\s*da\\s*fatura', 'Valor\\s*total',
    'Totaalbedrag', 'Totaal',
    'Razem', 'Do\\s*zapłaty', 'Suma',
    'Toplam', 'Genel\\s*Toplam',
  ],
  netAmount: [
    'Nettobetrag', 'Netto', 'Summe\\s*netto',
    'Net\\s*(?:total|amount)', 'Subtotal', 'Sub-total', 'Total\\s*excl\\.?\\s*(?:VAT|tax)',
    'Total\\s*HT', 'Montant\\s*HT', 'Sous-total',
    'Base\\s*imponible', 'Subtotal', 'Total\\s*sin\\s*IVA',
    'Imponibile', 'Totale\\s*imponibile', 'Subtotale',
    'Subtotal', 'Total\\s*sem\\s*IVA',
    'Nettobedrag', 'Subtotaal', 'Excl\\.?\\s*BTW',
    'Netto', 'Wartość\\s*netto',
    'Ara\\s*Toplam', 'KDV\\s*Hariç',
  ],
  vatAmount: [
    'MwSt\\.?', 'USt\\.?', 'Mehrwertsteuer', 'Umsatzsteuer',
    'VAT', 'Value\\s*Added\\s*Tax', 'Sales\\s*Tax', 'Tax\\s*amount',
    'TVA', 'Taxe',
    'IVA', 'Impuesto',
    'IVA', 'Imposta',
    'IVA', 'Imposto',
    'BTW',
    'VAT', 'Podatek',
    'DPH',
    'KDV',
    'TVA',
    'Moms', 'MVA', 'Mva',
  ],
};

function buildKeywordPattern(keys: string[]): RegExp {
  return new RegExp(`(?:${keys.join('|')})[^0-9]*(\\d{1,3}(?:[.,]\\d{3})*[.,]\\d{2})`, 'i');
}

function buildLabelPattern(keys: string[]): RegExp {
  return new RegExp(`(?:${keys.join('|')})\\s*[:\\-]?\\s*([\\w\\-/.]+)`, 'i');
}

const invoicePatterns = {
  iban: /\b[A-Z]{2}\d{2}\s?[\dA-Z]{4}\s?[\dA-Z]{4}\s?[\dA-Z]{4}\s?[\dA-Z]{0,4}\s?[\dA-Z]{0,4}\s?[\dA-Z]{0,4}\b/,
  bic: /\b[A-Z]{4}[A-Z]{2}[\dA-Z]{2}(?:[\dA-Z]{3})?\b/,
  vatId: /\b[A-Z]{2}\s?\d{2,12}\b/,
  date: /\b(\d{1,2})[./\-](\d{1,2})[./\-](\d{2,4})\b/g,
  isoDate: /\b(\d{4})-(\d{2})-(\d{2})\b/g,
  currency: /\b(EUR|USD|GBP|CHF|SEK|NOK|DKK|PLN|CZK|HUF|RON|BGN|TRY|BRL|JPY|CNY|INR|AUD|CAD|NZD)\b/i,
  invoiceNumber: buildLabelPattern(invoiceKeywords.invoiceNumber),
  totalWithVat: buildKeywordPattern(invoiceKeywords.totalWithVat),
  netAmount: buildKeywordPattern(invoiceKeywords.netAmount),
  vatAmount: buildKeywordPattern(invoiceKeywords.vatAmount),
};

function parseDate(match: RegExpMatchArray): string | null {
  const [, a, b, c] = match;
  if (!a || !b || !c) return null;
  const year = c.length === 2 ? `20${c}` : c;
  return `${year}-${b.padStart(2, '0')}-${a.padStart(2, '0')}`;
}

function parseAmount(s: string): number {
  if (s.includes(',') && s.indexOf(',') > s.lastIndexOf('.')) {
    return parseFloat(s.replace(/\./g, '').replace(',', '.'));
  }
  return parseFloat(s.replace(/,/g, ''));
}

const AMOUNT_RE = /\d{1,3}(?:[.,]\d{3})*[.,]\d{2}/;
const ALPHANUM_RE = /[\w\-/.]+/;

/**
 * Invoice-specific regex extraction. Only useful when the schema contains
 * fields with `appSysteminvoice:` prefix. Returns empty object otherwise.
 */
export function extractInvoiceWithRegex(
  text: string,
  schema: SchemaField[],
  pages?: ParsedPage[]
): Record<string, unknown> {
  const hasInvoiceFields = schema.some((f) => f.id.startsWith('appSysteminvoice:'));
  if (!hasInvoiceFields) return {};

  const result: Record<string, unknown> = {};

  // Invoice number
  const spatialInvNum = pages?.length
    ? spatialExtractValue(pages, invoiceKeywords.invoiceNumber, ALPHANUM_RE)
    : null;
  if (spatialInvNum) {
    result['appSysteminvoice:invoiceNumber'] = spatialInvNum;
  } else {
    const invMatch = text.match(invoicePatterns.invoiceNumber);
    if (invMatch?.[1]) result['appSysteminvoice:invoiceNumber'] = invMatch[1].trim();
  }

  // Dates
  const dates: string[] = [];
  for (const m of text.matchAll(invoicePatterns.date)) {
    const d = parseDate(m);
    if (d) dates.push(d);
  }
  for (const m of text.matchAll(invoicePatterns.isoDate)) {
    dates.push(m[0]);
  }
  if (dates[0]) result['appSysteminvoice:invoiceIssueDate'] = dates[0];
  if (dates[1]) result['appSysteminvoice:paymentDueDate'] = dates[1];
  if (dates[2]) result['appSysteminvoice:actualDeliveryDate'] = dates[2];

  // IBAN
  const ibanMatch = text.match(invoicePatterns.iban);
  if (ibanMatch) result['appSysteminvoice:paymentAccountIdentifier'] = ibanMatch[0].replace(/\s/g, '');

  // BIC
  const bicMatch = text.match(invoicePatterns.bic);
  if (bicMatch) result['appSysteminvoice:paymentServiceProviderIdentifier'] = bicMatch[0];

  // VAT IDs
  const vatMatches = [...text.matchAll(new RegExp(invoicePatterns.vatId, 'g'))];
  if (vatMatches[0]) result['appSysteminvoice:sellerVATIdentifier'] = vatMatches[0][0].replace(/\s/g, '');
  if (vatMatches[1]) result['appSysteminvoice:buyerVATIdentifier'] = vatMatches[1][0].replace(/\s/g, '');

  // Currency
  const currMatch = text.match(invoicePatterns.currency);
  if (currMatch) result['appSysteminvoice:invoiceCurrencyCode'] = currMatch[1].toUpperCase();

  // Amounts
  const amountFields: Array<{ key: string; keywords: string[]; pattern: RegExp }> = [
    { key: 'appSysteminvoice:invoiceTotalAmountWithVAT', keywords: invoiceKeywords.totalWithVat, pattern: invoicePatterns.totalWithVat },
    { key: 'appSysteminvoice:invoiceTotalAmountWithoutVAT', keywords: invoiceKeywords.netAmount, pattern: invoicePatterns.netAmount },
    { key: 'appSysteminvoice:invoiceTotalVATAmount', keywords: invoiceKeywords.vatAmount, pattern: invoicePatterns.vatAmount },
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

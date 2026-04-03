import { Injectable, signal } from '@angular/core';
import * as pdfjsLib from 'pdfjs-dist';
import Tesseract from 'tesseract.js';
import type { ParsedPage, ParseResult, TextItem } from './parse.service';

pdfjsLib.GlobalWorkerOptions.workerSrc = new URL(
  'pdfjs-dist/build/pdf.worker.min.mjs',
  import.meta.url
).toString();

@Injectable({ providedIn: 'root' })
export class DocumentParserService {
  readonly status = signal<'idle' | 'parsing'>('idle');

  async parse(file: File): Promise<ParseResult> {
    this.status.set('parsing');
    try {
      const isPdf = file.type === 'application/pdf' || file.name.toLowerCase().endsWith('.pdf');
      const pages = isPdf ? await this.parsePdf(file) : await this.parseImage(file);
      const text = pages.map((p) => p.text).join('\n\n');
      return { text, pages, totalPages: pages.length };
    } finally {
      this.status.set('idle');
    }
  }

  /** Render all pages of a PDF to image blobs (PNG) for vision-based extraction. */
  async renderPagesToImages(file: File, scale = 2): Promise<Blob[]> {
    const arrayBuffer = await file.arrayBuffer();
    const pdf = await pdfjsLib.getDocument({ data: arrayBuffer }).promise;
    const blobs: Blob[] = [];

    for (let i = 1; i <= pdf.numPages; i++) {
      const page = await pdf.getPage(i);
      const viewport = page.getViewport({ scale });
      const canvas = document.createElement('canvas');
      canvas.width = viewport.width;
      canvas.height = viewport.height;
      const ctx = canvas.getContext('2d')!;
      await page.render({ canvas, canvasContext: ctx, viewport }).promise;
      const blob = await new Promise<Blob>((resolve) =>
        canvas.toBlob((b) => resolve(b!), 'image/png')
      );
      blobs.push(blob);
    }

    return blobs;
  }

  /** Convert a single image file to a Blob (already is one, but normalize). */
  async fileToImageBlob(file: File): Promise<Blob[]> {
    return [file.slice(0, file.size, file.type)];
  }

  private async parsePdf(file: File): Promise<ParsedPage[]> {
    const arrayBuffer = await file.arrayBuffer();
    const pdf = await pdfjsLib.getDocument({ data: arrayBuffer }).promise;
    const pages: ParsedPage[] = [];

    for (let i = 1; i <= pdf.numPages; i++) {
      const page = await pdf.getPage(i);
      const viewport = page.getViewport({ scale: 1 });
      const content = await page.getTextContent();

      const textItems: TextItem[] = [];
      for (const item of content.items) {
        if (!('str' in item) || !item.str.trim()) continue;
        const tx = (item as any).transform as number[];
        const height = (item as any).height ?? tx[3];
        textItems.push({
          text: item.str,
          x: tx[4],
          y: viewport.height - tx[5],
          width: (item as any).width ?? 0,
          height: height ?? 0,
        });
      }

      const pageText = this.reconstructText(textItems, viewport.height);
      pages.push({
        pageNum: i,
        text: pageText,
        textItems,
        width: viewport.width,
        height: viewport.height,
      });
    }

    return pages;
  }

  /**
   * Group text items into lines by Y-coordinate, sort left-to-right,
   * and insert appropriate whitespace/newlines.
   */
  private reconstructText(items: TextItem[], pageHeight: number): string {
    if (!items.length) return '';

    // Sort top-to-bottom, then left-to-right
    const sorted = [...items].sort((a, b) => a.y - b.y || a.x - b.x);

    // Group into lines: items within a Y-threshold belong to the same line
    const avgHeight = sorted.reduce((s, t) => s + t.height, 0) / sorted.length || 12;
    const lineThreshold = avgHeight * 0.45;

    const lines: TextItem[][] = [];
    let currentLine: TextItem[] = [sorted[0]];

    for (let i = 1; i < sorted.length; i++) {
      const prev = currentLine[0];
      const curr = sorted[i];
      if (Math.abs(curr.y - prev.y) <= lineThreshold) {
        currentLine.push(curr);
      } else {
        lines.push(currentLine);
        currentLine = [curr];
      }
    }
    lines.push(currentLine);

    // Build text from lines
    const result: string[] = [];
    let prevLineY = -Infinity;

    for (const line of lines) {
      // Sort items within line left-to-right
      line.sort((a, b) => a.x - b.x);

      // Detect paragraph break: gap between lines > 1.8x average line height
      const lineY = line[0].y;
      if (prevLineY !== -Infinity) {
        const gap = lineY - prevLineY;
        if (gap > avgHeight * 1.8) {
          result.push('');
        }
      }
      prevLineY = lineY;

      // Join items with appropriate spacing
      let lineText = '';
      for (let i = 0; i < line.length; i++) {
        const item = line[i];
        if (i === 0) {
          lineText = item.text;
          continue;
        }
        const prev = line[i - 1];
        const gapX = item.x - (prev.x + prev.width);
        // Large horizontal gap → tab-like separation
        if (gapX > avgHeight * 2) {
          lineText += '\t' + item.text;
        } else if (gapX > avgHeight * 0.3) {
          lineText += ' ' + item.text;
        } else {
          // Items are touching or overlapping — no separator needed
          lineText += item.text;
        }
      }
      result.push(lineText);
    }

    return result.join('\n');
  }

  private async parseImage(file: File): Promise<ParsedPage[]> {
    const url = URL.createObjectURL(file);
    try {
      const worker = await Tesseract.createWorker(['eng', 'deu']);
      const { data } = await worker.recognize(url);
      await worker.terminate();

      const words = (data as any).words ?? [];
      const textItems: TextItem[] = words
        .filter((w: any) => w.text.trim() && w.bbox)
        .map((w: any) => ({
          text: w.text,
          x: w.bbox.x0,
          y: w.bbox.y0,
          width: w.bbox.x1 - w.bbox.x0,
          height: w.bbox.y1 - w.bbox.y0,
        }));

      // Estimate page dimensions from the bounding boxes
      const width = Math.max(...textItems.map((t) => t.x + t.width), 800);
      const height = Math.max(...textItems.map((t) => t.y + t.height), 1200);

      return [
        {
          pageNum: 1,
          text: data.text,
          textItems,
          width,
          height,
        },
      ];
    } finally {
      URL.revokeObjectURL(url);
    }
  }
}

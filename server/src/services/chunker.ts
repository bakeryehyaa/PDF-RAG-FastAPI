import type { PageText, TextChunk } from '../types/index.js';

export interface ChunkOptions {
  chunkSize?: number;
  chunkOverlap?: number;
}

/**
 * Normalizes extracted PDF text by collapsing erratic whitespace and
 * joining hyphenated line breaks while preserving paragraph breaks.
 */
export function normalizeText(raw: string): string {
  return raw
    .replace(/\r\n/g, '\n')
    .replace(/-\n(?=[a-z])/g, '')
    .replace(/[ \t]+/g, ' ')
    .replace(/\n{3,}/g, '\n\n')
    .trim();
}

/**
 * Splits a single page's text into overlapping chunks, preferring sentence
 * or paragraph boundaries instead of cutting blindly mid-word (an upgrade
 * over v1 Python's `textwrap.wrap(text, 500)`).
 */
export function chunkText(
  text: string,
  options: ChunkOptions = {},
): string[] {
  const chunkSize = options.chunkSize ?? 700;
  const chunkOverlap = options.chunkOverlap ?? 120;

  if (chunkSize <= 0) {
    throw new Error('chunkSize must be a positive number.');
  }
  if (chunkOverlap < 0 || chunkOverlap >= chunkSize) {
    throw new Error('chunkOverlap must be >= 0 and strictly less than chunkSize.');
  }

  const cleaned = normalizeText(text);
  if (!cleaned) return [];
  if (cleaned.length <= chunkSize) return [cleaned];

  const chunks: string[] = [];
  let start = 0;

  while (start < cleaned.length) {
    let end = Math.min(start + chunkSize, cleaned.length);

    if (end < cleaned.length) {
      const slice = cleaned.slice(start, end);
      const minBreak = Math.floor(chunkSize * 0.5);

      const paragraphBreak = slice.lastIndexOf('\n\n');
      const sentenceBreak = Math.max(
        slice.lastIndexOf('. '),
        slice.lastIndexOf('? '),
        slice.lastIndexOf('! '),
      );
      const wordBreak = slice.lastIndexOf(' ');

      if (paragraphBreak >= minBreak) {
        end = start + paragraphBreak + 2;
      } else if (sentenceBreak >= minBreak) {
        end = start + sentenceBreak + 2;
      } else if (wordBreak >= minBreak) {
        end = start + wordBreak + 1;
      }
    }

    const chunk = cleaned.slice(start, end).trim();
    if (chunk.length > 0) {
      chunks.push(chunk);
    }

    if (end >= cleaned.length) break;

    const nextStart = end - chunkOverlap;
    start = nextStart > start ? nextStart : end;
  }

  return chunks;
}

/**
 * Chunks an array of extracted PDF pages while keeping exact page numbers
 * attached to every chunk for citation support.
 */
export function chunkPages(
  pages: PageText[],
  options: ChunkOptions = {},
): TextChunk[] {
  const results: TextChunk[] = [];
  let chunkIndex = 0;

  for (const page of pages) {
    const pageChunks = chunkText(page.text, options);
    for (const content of pageChunks) {
      results.push({
        pageNumber: page.pageNumber,
        chunkIndex,
        content,
      });
      chunkIndex += 1;
    }
  }

  return results;
}

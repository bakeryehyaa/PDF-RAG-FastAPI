import { describe, expect, it } from 'vitest';
import { chunkPages, chunkText, normalizeText } from '../services/chunker.js';

describe('chunker service', () => {
  it('normalizes whitespace and hyphenated line breaks', () => {
    const raw = 'Docu-\nment   text\r\n\r\n\r\nwith   extra\tspaces.';
    expect(normalizeText(raw)).toBe('Document text\n\nwith extra spaces.');
  });

  it('returns empty array for blank input', () => {
    expect(chunkText('   \n\n\t  ')).toEqual([]);
  });

  it('returns a single chunk when text fits within chunkSize', () => {
    const text = 'Short sentence about RAG retrieval.';
    expect(chunkText(text, { chunkSize: 100, chunkOverlap: 20 })).toEqual([text]);
  });

  it('splits long text with overlap and prefers sentence boundaries', () => {
    const text = [
      'First sentence introduces the architecture cleanly.',
      'Second sentence explains PostgreSQL and pgvector storage.',
      'Third sentence describes how Groq streams answers back to React.',
      'Fourth sentence ensures the final chunk still carries context.',
    ].join(' ');

    const chunks = chunkText(text, { chunkSize: 110, chunkOverlap: 25 });

    expect(chunks.length).toBeGreaterThan(2);
    for (const chunk of chunks) {
      expect(chunk.length).toBeLessThanOrEqual(115);
    }
    // Consecutive chunks should share overlapping content
    const overlapCheck = chunks[0].slice(-15).trim();
    expect(chunks[1]).toContain(overlapCheck.split(' ').at(-1)!);
  });

  it('throws on invalid chunkSize or chunkOverlap', () => {
    expect(() => chunkText('hello', { chunkSize: 0 })).toThrow();
    expect(() => chunkText('hello', { chunkSize: 100, chunkOverlap: 100 })).toThrow();
    expect(() => chunkText('hello', { chunkSize: 100, chunkOverlap: -5 })).toThrow();
  });

  it('preserves page numbers and sequential chunk indices across pages', () => {
    const chunks = chunkPages(
      [
        { pageNumber: 1, text: 'Alpha content on page one.' },
        { pageNumber: 2, text: 'Beta content on page two.' },
      ],
      { chunkSize: 100, chunkOverlap: 10 },
    );

    expect(chunks).toEqual([
      { pageNumber: 1, chunkIndex: 0, content: 'Alpha content on page one.' },
      { pageNumber: 2, chunkIndex: 1, content: 'Beta content on page two.' },
    ]);
  });
});

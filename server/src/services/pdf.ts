import pdfParse from 'pdf-parse';
import type { PageText } from '../types/index.js';
import { normalizeText } from './chunker.js';

interface PdfPageData {
  getTextContent: () => Promise<{ items: Array<{ str?: string }> }>;
}

/**
 * Extracts text from a PDF buffer page-by-page so each chunk retains
 * its exact source page number for citations.
 */
export async function extractPagesFromPdf(buffer: Buffer): Promise<PageText[]> {
  const pages: PageText[] = [];
  let currentPage = 0;

  await pdfParse(buffer, {
    pagerender: async (pageData: PdfPageData) => {
      currentPage += 1;
      const content = await pageData.getTextContent();
      const rawText = content.items
        .map((item) => item.str ?? '')
        .join(' ');
      const cleaned = normalizeText(rawText);
      pages.push({ pageNumber: currentPage, text: cleaned });
      return cleaned;
    },
  });

  return pages.filter((p) => p.text.length > 0);
}

import { useEffect, useRef, useState } from 'react';
import {
  AlertCircle,
  BookOpen,
  ExternalLink,
  Eye,
  FileText,
  Layers,
  Loader2,
  Sparkles,
  X,
} from 'lucide-react';
import { fetchDocumentSignedUrl } from '../lib/api';
import type { Citation, MatchSource } from '../types';

interface SourceInspectorProps {
  open: boolean;
  accessToken: string | null;
  citations: Citation[];
  highlightedPage: number | null;
  fallbackDocumentId?: string | null;
  fallbackDocumentTitle?: string | null;
  onClose: () => void;
}

function getRelevanceStyle(similarity: number): {
  color: string;
  label: string;
} {
  if (similarity >= 0.65) {
    return { color: 'var(--success)', label: 'Strong match' };
  }
  if (similarity >= 0.4) {
    return { color: 'var(--accent)', label: 'Good match' };
  }
  return { color: 'var(--warning)', label: 'Partial match' };
}

function MatchBadge({ source }: { source?: MatchSource }) {
  if (!source) return null;

  if (source === 'both') {
    return (
      <span
        className="inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 text-[10px] font-medium"
        style={{
          backgroundColor: 'var(--success-soft)',
          color: 'var(--success)',
        }}
        title="Matched by both pgvector semantic similarity and PostgreSQL full-text search"
      >
        <Layers className="h-2.5 w-2.5" />
        Vector + Keyword
      </span>
    );
  }

  if (source === 'keyword') {
    return (
      <span
        className="inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 text-[10px] font-medium"
        style={{
          backgroundColor: 'var(--warning-soft)',
          color: 'var(--warning)',
        }}
        title="Matched by PostgreSQL full-text keyword search (tsvector)"
      >
        Keyword
      </span>
    );
  }

  return (
    <span
      className="inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 text-[10px] font-medium"
      style={{
        backgroundColor: 'var(--accent-soft)',
        color: 'var(--accent)',
      }}
      title="Matched by pgvector semantic similarity"
    >
      <Sparkles className="h-2.5 w-2.5" />
      Semantic
    </span>
  );
}

export function SourceInspector({
  open,
  accessToken,
  citations,
  highlightedPage,
  fallbackDocumentId,
  fallbackDocumentTitle,
  onClose,
}: SourceInspectorProps) {
  const [activeTab, setActiveTab] = useState<'citations' | 'pdf'>('citations');
  const [previewDocId, setPreviewDocId] = useState<string | null>(null);
  const [previewDocTitle, setPreviewDocTitle] = useState<string>('');
  const [previewPage, setPreviewPage] = useState<number>(1);
  const [signedUrls, setSignedUrls] = useState<Record<string, string>>({});
  const [pdfLoading, setPdfLoading] = useState(false);
  const [pdfError, setPdfError] = useState<string | null>(null);

  const highlightedRef = useRef<HTMLDivElement>(null);

  // Sync default preview document when citations or fallback changes
  useEffect(() => {
    if (highlightedPage !== null && citations.length > 0) {
      const target =
        citations.find((c) => c.pageNumber === highlightedPage) ?? citations[0];
      setPreviewDocId(target.documentId);
      setPreviewDocTitle(target.documentTitle);
      setPreviewPage(target.pageNumber);
      setActiveTab('citations');
    } else if (!previewDocId) {
      if (citations.length > 0) {
        setPreviewDocId(citations[0].documentId);
        setPreviewDocTitle(citations[0].documentTitle);
        setPreviewPage(citations[0].pageNumber);
      } else if (fallbackDocumentId) {
        setPreviewDocId(fallbackDocumentId);
        setPreviewDocTitle(fallbackDocumentTitle ?? 'Document');
        setPreviewPage(1);
      }
    }
  }, [highlightedPage, citations, fallbackDocumentId, fallbackDocumentTitle]);

  // Scroll highlighted citation card into view
  useEffect(() => {
    if (open && activeTab === 'citations' && highlightedPage !== null) {
      const timer = setTimeout(() => {
        highlightedRef.current?.scrollIntoView({
          behavior: 'smooth',
          block: 'center',
        });
      }, 120);
      return () => clearTimeout(timer);
    }
  }, [open, activeTab, highlightedPage, citations]);

  // Lazy-fetch signed URL when PDF Preview tab is opened
  useEffect(() => {
    if (!open || activeTab !== 'pdf' || !previewDocId || !accessToken) return;
    if (signedUrls[previewDocId]) {
      setPdfError(null);
      return;
    }

    let cancelled = false;
    setPdfLoading(true);
    setPdfError(null);

    fetchDocumentSignedUrl(accessToken, previewDocId)
      .then((res) => {
        if (cancelled) return;
        setSignedUrls((prev) => ({ ...prev, [previewDocId]: res.url }));
        setPreviewDocTitle(res.title);
      })
      .catch((err) => {
        if (cancelled) return;
        setPdfError(
          err instanceof Error ? err.message : 'Could not load PDF preview.',
        );
      })
      .finally(() => {
        if (!cancelled) setPdfLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [open, activeTab, previewDocId, accessToken, signedUrls]);

  if (!open) return null;

  function openPdfAt(citation: Citation) {
    setPreviewDocId(citation.documentId);
    setPreviewDocTitle(citation.documentTitle);
    setPreviewPage(citation.pageNumber);
    setActiveTab('pdf');
  }

  const activeUrl = previewDocId ? signedUrls[previewDocId] : null;
  const pdfSrc = activeUrl ? `${activeUrl}#page=${previewPage}&view=FitH` : null;

  return (
    <>
      {/* Mobile backdrop */}
      <div
        className="fixed inset-0 z-30 lg:hidden"
        style={{ backgroundColor: 'var(--bg-overlay)' }}
        onClick={onClose}
        aria-hidden="true"
      />

      <aside
        className={`animate-slide-right fixed inset-y-0 right-0 z-40 flex h-full w-full flex-col border-l safe-pt lg:static lg:z-auto lg:shrink-0 transition-[width] duration-200 ${
          activeTab === 'pdf'
            ? 'sm:max-w-[560px] lg:w-[480px]'
            : 'sm:max-w-[380px] lg:w-[360px]'
        }`}
        style={{
          backgroundColor: 'var(--bg-sidebar)',
          borderColor: 'var(--border-subtle)',
        }}
        aria-label="Source citations and PDF preview"
      >
        {/* Header with tabs */}
        <div
          className="flex h-14 shrink-0 items-center justify-between gap-2 border-b px-3.5"
          style={{ borderColor: 'var(--border-subtle)' }}
        >
          <div
            className="grid grid-cols-2 rounded-lg border p-0.5"
            style={{
              backgroundColor: 'var(--bg-elevated)',
              borderColor: 'var(--border-subtle)',
            }}
          >
            <button
              type="button"
              onClick={() => setActiveTab('citations')}
              className="inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 text-xs font-medium transition cursor-pointer"
              style={{
                backgroundColor:
                  activeTab === 'citations' ? 'var(--bg-surface)' : 'transparent',
                color:
                  activeTab === 'citations'
                    ? 'var(--text-primary)'
                    : 'var(--text-muted)',
              }}
            >
              <BookOpen className="h-3.5 w-3.5" />
              Sources
              {citations.length > 0 && (
                <span className="text-[10.5px] opacity-75">
                  ({citations.length})
                </span>
              )}
            </button>
            <button
              type="button"
              onClick={() => setActiveTab('pdf')}
              className="inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 text-xs font-medium transition cursor-pointer"
              style={{
                backgroundColor:
                  activeTab === 'pdf' ? 'var(--bg-surface)' : 'transparent',
                color:
                  activeTab === 'pdf'
                    ? 'var(--text-primary)'
                    : 'var(--text-muted)',
              }}
            >
              <Eye className="h-3.5 w-3.5" />
              PDF View
            </button>
          </div>

          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1.5 transition hover:opacity-80 cursor-pointer"
            style={{ color: 'var(--text-muted)' }}
            aria-label="Close source inspector"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Tab 1: Citations list */}
        {activeTab === 'citations' && (
          <div className="flex-1 overflow-y-auto p-4 space-y-3">
            {citations.length === 0 ? (
              <div className="flex flex-col items-center justify-center py-16 text-center px-4">
                <div
                  className="mb-3 flex h-11 w-11 items-center justify-center rounded-xl border"
                  style={{
                    backgroundColor: 'var(--bg-elevated)',
                    borderColor: 'var(--border-subtle)',
                    color: 'var(--text-muted)',
                  }}
                >
                  <FileText className="h-5 w-5" />
                </div>
                <p
                  className="text-sm font-medium"
                  style={{ color: 'var(--text-primary)' }}
                >
                  No sources selected
                </p>
                <p
                  className="mt-1 text-xs leading-relaxed"
                  style={{ color: 'var(--text-muted)' }}
                >
                  Click any inline page badge like <code>p.3</code> or the
                  sources button under an answer to inspect retrieved chunks and
                  jump straight to the PDF page.
                </p>
              </div>
            ) : (
              citations.map((citation, idx) => {
                const pct = Math.max(
                  0,
                  Math.min(100, Math.round(citation.similarity * 100)),
                );
                const rel = getRelevanceStyle(citation.similarity);
                const isHighlighted =
                  highlightedPage !== null &&
                  citation.pageNumber === highlightedPage;

                return (
                  <div
                    key={`${citation.documentId}-${citation.pageNumber}-${idx}`}
                    ref={isHighlighted ? highlightedRef : undefined}
                    className={`rounded-xl border p-3.5 transition ${
                      isHighlighted ? 'animate-highlight' : ''
                    }`}
                    style={{
                      backgroundColor: isHighlighted
                        ? 'var(--accent-soft)'
                        : 'var(--bg-surface)',
                      borderColor: isHighlighted
                        ? 'var(--accent-border)'
                        : 'var(--border-subtle)',
                    }}
                  >
                    <div className="flex items-start justify-between gap-2 mb-2">
                      <div className="flex items-center gap-1.5 min-w-0">
                        <span
                          className="inline-flex h-5 w-5 shrink-0 items-center justify-center rounded-md text-[10px] font-semibold"
                          style={{
                            backgroundColor: 'var(--bg-elevated)',
                            color: 'var(--text-secondary)',
                          }}
                        >
                          {idx + 1}
                        </span>
                        <span
                          className="truncate text-xs font-semibold"
                          style={{ color: 'var(--text-primary)' }}
                        >
                          {citation.documentTitle}
                        </span>
                      </div>
                      <span
                        className="shrink-0 rounded-md px-1.5 py-0.5 text-[11px] font-medium"
                        style={{
                          backgroundColor: 'var(--bg-elevated)',
                          color: 'var(--text-secondary)',
                        }}
                      >
                        Page {citation.pageNumber}
                      </span>
                    </div>

                    {/* Match source + similarity */}
                    <div className="mb-2 flex items-center justify-between gap-2">
                      <MatchBadge source={citation.matchSource} />
                      <span
                        className="font-mono text-[10.5px]"
                        style={{ color: rel.color }}
                      >
                        {pct}% · {rel.label}
                      </span>
                    </div>

                    <div
                      className="mb-2.5 h-1.5 w-full overflow-hidden rounded-full"
                      style={{ backgroundColor: 'var(--bg-elevated)' }}
                    >
                      <div
                        className="h-full rounded-full transition-all duration-500"
                        style={{ width: `${pct}%`, backgroundColor: rel.color }}
                      />
                    </div>

                    <p
                      className="text-xs leading-relaxed border-l-2 pl-2.5"
                      style={{
                        borderColor: 'var(--border-strong)',
                        color: 'var(--text-secondary)',
                      }}
                    >
                      “{citation.excerpt}”
                    </p>

                    <button
                      type="button"
                      onClick={() => openPdfAt(citation)}
                      className="mt-3 inline-flex items-center gap-1.5 text-[11px] font-medium transition hover:underline cursor-pointer"
                      style={{ color: 'var(--accent)' }}
                    >
                      <Eye className="h-3 w-3" />
                      Open page {citation.pageNumber} in PDF preview
                    </button>
                  </div>
                );
              })
            )}
          </div>
        )}

        {/* Tab 2: Inline PDF Viewer */}
        {activeTab === 'pdf' && (
          <div className="flex flex-1 flex-col min-h-0">
            <div
              className="flex shrink-0 items-center justify-between gap-2 border-b px-3.5 py-2 text-xs"
              style={{
                backgroundColor: 'var(--bg-elevated)',
                borderColor: 'var(--border-subtle)',
              }}
            >
              <div className="flex items-center gap-2 min-w-0">
                <FileText
                  className="h-3.5 w-3.5 shrink-0"
                  style={{ color: 'var(--accent)' }}
                />
                <span
                  className="truncate font-medium"
                  style={{ color: 'var(--text-primary)' }}
                >
                  {previewDocTitle || 'Select a document'}
                </span>
                {previewDocId && (
                  <span
                    className="shrink-0 rounded px-1.5 py-0.5 text-[10.5px] font-mono"
                    style={{
                      backgroundColor: 'var(--bg-surface)',
                      color: 'var(--text-secondary)',
                    }}
                  >
                    p.{previewPage}
                  </span>
                )}
              </div>

              {pdfSrc && (
                <a
                  href={pdfSrc}
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex shrink-0 items-center gap-1 rounded-md px-2 py-1 text-[11px] font-medium transition hover:opacity-80"
                  style={{ color: 'var(--accent)' }}
                >
                  <ExternalLink className="h-3 w-3" />
                  Open
                </a>
              )}
            </div>

            <div className="flex-1 min-h-0 flex flex-col items-center justify-center">
              {pdfSrc && (
                <div
                  className="sm:hidden w-full border-b px-3.5 py-1.5 text-[11px] text-center"
                  style={{
                    borderColor: 'var(--border-subtle)',
                    backgroundColor: 'var(--bg-surface)',
                    color: 'var(--text-muted)',
                  }}
                >
                  Tap <strong>Open</strong> above for full-page PDF scrolling on mobile.
                </div>
              )}
              {!previewDocId ? (
                <p
                  className="px-6 text-center text-xs"
                  style={{ color: 'var(--text-muted)' }}
                >
                  Select a document or click “Open page in PDF preview” on a
                  citation card to view it here.
                </p>
              ) : pdfLoading ? (
                <div className="flex flex-col items-center gap-2">
                  <Loader2
                    className="h-5 w-5 animate-spin"
                    style={{ color: 'var(--accent)' }}
                  />
                  <span
                    className="text-xs"
                    style={{ color: 'var(--text-muted)' }}
                  >
                    Loading secure PDF preview…
                  </span>
                </div>
              ) : pdfError ? (
                <div
                  className="mx-4 flex items-start gap-2 rounded-xl border p-3 text-xs"
                  style={{
                    backgroundColor: 'var(--danger-soft)',
                    borderColor:
                      'color-mix(in srgb, var(--danger) 35%, transparent)',
                    color: 'var(--danger)',
                  }}
                >
                  <AlertCircle className="h-4 w-4 shrink-0 mt-0.5" />
                  <span>{pdfError}</span>
                </div>
              ) : pdfSrc ? (
                <iframe
                  key={pdfSrc}
                  src={pdfSrc}
                  title={`PDF preview: ${previewDocTitle} (page ${previewPage})`}
                  className="h-full w-full border-0 bg-white"
                />
              ) : null}
            </div>
          </div>
        )}
      </aside>
    </>
  );
}

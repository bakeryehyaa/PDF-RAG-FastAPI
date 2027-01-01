import { useEffect, useRef } from 'react';
import { BookOpen, FileText, X } from 'lucide-react';
import type { Citation } from '../types';

interface SourceInspectorProps {
  open: boolean;
  citations: Citation[];
  highlightedPage: number | null;
  onClose: () => void;
}

function getRelevanceStyle(similarity: number): {
  color: string;
  bg: string;
  label: string;
} {
  if (similarity >= 0.65) {
    return {
      color: 'var(--success)',
      bg: 'var(--success-soft)',
      label: 'Strong match',
    };
  }
  if (similarity >= 0.4) {
    return {
      color: 'var(--accent)',
      bg: 'var(--accent-soft)',
      label: 'Good match',
    };
  }
  return {
    color: 'var(--warning)',
    bg: 'var(--warning-soft)',
    label: 'Partial match',
  };
}

export function SourceInspector({
  open,
  citations,
  highlightedPage,
  onClose,
}: SourceInspectorProps) {
  const highlightedRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (open && highlightedPage !== null) {
      const timer = setTimeout(() => {
        highlightedRef.current?.scrollIntoView({
          behavior: 'smooth',
          block: 'center',
        });
      }, 120);
      return () => clearTimeout(timer);
    }
  }, [open, highlightedPage, citations]);

  if (!open) return null;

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
        className="animate-slide-right fixed inset-y-0 right-0 z-40 flex h-full w-full max-w-[360px] flex-col border-l lg:static lg:z-auto lg:w-[340px] lg:shrink-0"
        style={{
          backgroundColor: 'var(--bg-sidebar)',
          borderColor: 'var(--border-subtle)',
        }}
        aria-label="Source citations inspector"
      >
        {/* Header */}
        <div
          className="flex h-14 shrink-0 items-center justify-between border-b px-4"
          style={{ borderColor: 'var(--border-subtle)' }}
        >
          <div className="flex items-center gap-2">
            <BookOpen className="h-4 w-4" style={{ color: 'var(--accent)' }} />
            <h2
              className="text-sm font-semibold"
              style={{ color: 'var(--text-primary)' }}
            >
              Source Citations
            </h2>
            {citations.length > 0 && (
              <span
                className="rounded-full px-2 py-0.5 text-[11px] font-medium"
                style={{
                  backgroundColor: 'var(--bg-elevated)',
                  color: 'var(--text-secondary)',
                }}
              >
                {citations.length}
              </span>
            )}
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

        {/* Body */}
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
                Click any inline page badge like <code>p.3</code> or the sources
                button under an answer to inspect retrieved PDF chunks.
              </p>
            </div>
          ) : (
            citations.map((citation, idx) => {
              const pct = Math.max(0, Math.min(100, Math.round(citation.similarity * 100)));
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
                    <div className="min-w-0">
                      <div className="flex items-center gap-1.5">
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

                  {/* Relevance bar */}
                  <div className="mb-2.5">
                    <div className="flex items-center justify-between text-[11px] mb-1">
                      <span style={{ color: rel.color, fontWeight: 500 }}>
                        {rel.label}
                      </span>
                      <span
                        className="font-mono text-[10.5px]"
                        style={{ color: 'var(--text-muted)' }}
                      >
                        {pct}% similarity
                      </span>
                    </div>
                    <div
                      className="h-1.5 w-full overflow-hidden rounded-full"
                      style={{ backgroundColor: 'var(--bg-elevated)' }}
                    >
                      <div
                        className="h-full rounded-full transition-all duration-500"
                        style={{
                          width: `${pct}%`,
                          backgroundColor: rel.color,
                        }}
                      />
                    </div>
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
                </div>
              );
            })
          )}
        </div>
      </aside>
    </>
  );
}

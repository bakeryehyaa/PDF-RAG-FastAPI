import {
  useEffect,
  useRef,
  useState,
  type FormEvent,
  type KeyboardEvent,
} from 'react';
import {
  ArrowDown,
  ArrowUp,
  BookOpen,
  CalendarClock,
  Check,
  CheckSquare,
  Copy,
  FileSearch,
  FileText,
  Layers,
  ListChecks,
  Menu,
  Sparkles,
  Square,
  Upload,
} from 'lucide-react';
import { formatTime } from '../lib/utils';
import type {
  ChatMessage,
  Citation,
  DocumentItem,
  SearchMode,
} from '../types';
import { MarkdownRenderer } from './MarkdownRenderer';

interface ChatViewProps {
  userName?: string | null;
  messages: ChatMessage[];
  selectedDocument: DocumentItem | null;
  readyDocCount: number;
  sending: boolean;
  inspectorOpen: boolean;
  latestCitationCount: number;
  searchMode: SearchMode;
  onChangeSearchMode: (mode: SearchMode) => void;
  onSend: (question: string) => void;
  onStop: () => void;
  onOpenMobileMenu: () => void;
  onToggleInspector: () => void;
  onInspectCitations: (citations: Citation[], highlightPage?: number) => void;
  onTriggerUpload?: () => void;
}

const STARTER_PROMPTS = [
  {
    icon: FileSearch,
    title: 'Executive summary',
    prompt: 'Summarize the main points and conclusions of this document.',
  },
  {
    icon: ListChecks,
    title: 'Key requirements',
    prompt: 'What are the key requirements, terms, or recommendations mentioned?',
  },
  {
    icon: CalendarClock,
    title: 'Dates & numbers',
    prompt: 'List all important dates, deadlines, and figures with page citations.',
  },
  {
    icon: CheckSquare,
    title: 'Action items',
    prompt: 'Extract concrete action items and next steps from the text.',
  },
];

function AssistantActions({
  message,
  onInspectCitations,
}: {
  message: ChatMessage;
  onInspectCitations: (citations: Citation[], highlightPage?: number) => void;
}) {
  const [copied, setCopied] = useState(false);

  function handleCopy() {
    navigator.clipboard.writeText(message.content).catch(() => {});
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  }

  return (
    <div className="mt-2.5 flex flex-wrap items-center gap-2">
      {message.citations.length > 0 && (
        <button
          type="button"
          onClick={() => onInspectCitations(message.citations)}
          className="inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-[11px] font-medium transition cursor-pointer hover:brightness-110"
          style={{
            backgroundColor: 'var(--accent-soft)',
            borderColor: 'var(--accent-border)',
            color: 'var(--accent)',
          }}
        >
          <BookOpen className="h-3 w-3" />
          {message.citations.length} source
          {message.citations.length > 1 ? 's' : ''}
        </button>
      )}

      <button
        type="button"
        onClick={handleCopy}
        className="inline-flex items-center gap-1 rounded-lg px-2 py-1 text-[11px] transition cursor-pointer hover:opacity-100 opacity-75"
        style={{
          color: copied ? 'var(--success)' : 'var(--text-muted)',
        }}
        aria-label="Copy answer"
      >
        {copied ? (
          <>
            <Check className="h-3 w-3" />
            Copied
          </>
        ) : (
          <>
            <Copy className="h-3 w-3" />
            Copy
          </>
        )}
      </button>

      {message.stopped && (
        <span
          className="text-[10.5px] italic"
          style={{ color: 'var(--text-muted)' }}
        >
          Generation stopped
        </span>
      )}

      {message.created_at && (
        <span
          className="ml-auto text-[10.5px]"
          style={{ color: 'var(--text-muted)' }}
        >
          {formatTime(message.created_at)}
        </span>
      )}
    </div>
  );
}

export function ChatView({
  userName,
  messages,
  selectedDocument,
  readyDocCount,
  sending,
  inspectorOpen,
  latestCitationCount,
  searchMode,
  onChangeSearchMode,
  onSend,
  onStop,
  onOpenMobileMenu,
  onToggleInspector,
  onInspectCitations,
  onTriggerUpload,
}: ChatViewProps) {
  const [input, setInput] = useState('');
  const [showScrollBtn, setShowScrollBtn] = useState(false);

  const feedRef = useRef<HTMLDivElement>(null);
  const bottomRef = useRef<HTMLDivElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const isNearBottomRef = useRef(true);

  const hasDocuments = readyDocCount > 0;

  // Auto-resize textarea
  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = 'auto';
    el.style.height = `${Math.min(el.scrollHeight, 160)}px`;
  }, [input]);

  // Smart auto-scroll while streaming
  useEffect(() => {
    if (isNearBottomRef.current) {
      bottomRef.current?.scrollIntoView({ behavior: 'auto' });
    }
  }, [messages]);

  function handleScroll() {
    const el = feedRef.current;
    if (!el) return;
    const distance = el.scrollHeight - el.scrollTop - el.clientHeight;
    const nearBottom = distance < 120;
    isNearBottomRef.current = nearBottom;
    setShowScrollBtn(!nearBottom && messages.length > 0);
  }

  function scrollToBottom() {
    isNearBottomRef.current = true;
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }

  function submitMessage() {
    const trimmed = input.trim();
    if (!trimmed || sending) return;
    setInput('');
    if (textareaRef.current) textareaRef.current.style.height = 'auto';
    isNearBottomRef.current = true;
    onSend(trimmed);
  }

  function handleSubmit(e: FormEvent) {
    e.preventDefault();
    submitMessage();
  }

  function handleKeyDown(e: KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      submitMessage();
    }
  }

  return (
    <div
      className="relative flex h-full flex-1 flex-col min-w-0"
      style={{ backgroundColor: 'var(--bg-app)' }}
    >
      {/* Top Bar */}
      <header
        className="flex h-14 shrink-0 items-center justify-between gap-2 border-b px-3 sm:px-6 safe-pt"
        style={{
          backgroundColor: 'var(--bg-app)',
          borderColor: 'var(--border-subtle)',
        }}
      >
        <div className="flex items-center gap-2 sm:gap-3 min-w-0">
          <button
            type="button"
            onClick={onOpenMobileMenu}
            className="rounded-lg p-1.5 lg:hidden cursor-pointer shrink-0"
            style={{ color: 'var(--text-secondary)' }}
            aria-label="Open menu"
          >
            <Menu className="h-5 w-5" />
          </button>

          <div
            className="inline-flex items-center gap-1.5 sm:gap-2 rounded-full border px-2.5 sm:px-3 py-1 text-xs font-medium min-w-0"
            style={{
              backgroundColor: 'var(--bg-surface)',
              borderColor: 'var(--border-subtle)',
              color: 'var(--text-primary)',
            }}
          >
            {selectedDocument ? (
              <>
                <FileText
                  className="h-3.5 w-3.5 shrink-0"
                  style={{ color: 'var(--accent)' }}
                />
                <span className="truncate max-w-[130px] sm:max-w-[300px]">
                  {selectedDocument.title}
                </span>
              </>
            ) : (
              <>
                <Layers
                  className="h-3.5 w-3.5 shrink-0"
                  style={{ color: 'var(--accent)' }}
                />
                <span className="truncate">
                  {hasDocuments
                    ? `All (${readyDocCount})`
                    : 'No PDFs'}
                </span>
              </>
            )}
          </div>
        </div>

        <div className="flex shrink-0 items-center gap-1.5 sm:gap-2">
          {/* Hybrid vs Semantic search mode toggle (always accessible on mobile) */}
          <div
            className="grid grid-cols-2 rounded-lg border p-0.5 text-[10.5px] sm:text-[11px] font-medium"
            style={{
              backgroundColor: 'var(--bg-elevated)',
              borderColor: 'var(--border-subtle)',
            }}
            role="group"
            aria-label="Retrieval mode"
          >
            <button
              type="button"
              onClick={() => onChangeSearchMode('hybrid')}
              title="Hybrid search: pgvector cosine + PostgreSQL full-text search (RRF)"
              className="rounded-md px-1.5 sm:px-2 py-1 transition cursor-pointer"
              style={{
                backgroundColor:
                  searchMode === 'hybrid' ? 'var(--bg-surface)' : 'transparent',
                color:
                  searchMode === 'hybrid'
                    ? 'var(--accent)'
                    : 'var(--text-muted)',
              }}
            >
              Hybrid
            </button>
            <button
              type="button"
              onClick={() => onChangeSearchMode('semantic')}
              title="Semantic search: pgvector cosine similarity only"
              className="rounded-md px-1.5 sm:px-2 py-1 transition cursor-pointer"
              style={{
                backgroundColor:
                  searchMode === 'semantic'
                    ? 'var(--bg-surface)'
                    : 'transparent',
                color:
                  searchMode === 'semantic'
                    ? 'var(--accent)'
                    : 'var(--text-muted)',
              }}
            >
              Semantic
            </button>
          </div>

          <button
            type="button"
            onClick={onToggleInspector}
            className="inline-flex shrink-0 items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition cursor-pointer"
            style={{
              backgroundColor: inspectorOpen
                ? 'var(--accent-soft)'
                : 'var(--bg-surface)',
              borderColor: inspectorOpen
                ? 'var(--accent-border)'
                : 'var(--border-subtle)',
              color: inspectorOpen ? 'var(--accent)' : 'var(--text-secondary)',
            }}
            aria-label="Toggle source citations panel"
          >
            <BookOpen className="h-3.5 w-3.5" />
            <span className="hidden sm:inline">Sources</span>
            {latestCitationCount > 0 && (
              <span
                className="rounded-full px-1.5 py-0 text-[10.5px] font-semibold"
                style={{
                  backgroundColor: inspectorOpen
                    ? 'var(--accent)'
                    : 'var(--bg-elevated)',
                  color: inspectorOpen
                    ? 'var(--accent-contrast)'
                    : 'var(--text-secondary)',
                }}
              >
                {latestCitationCount}
              </span>
            )}
          </button>
        </div>
      </header>

      {/* Scrollable Feed */}
      <div
        ref={feedRef}
        onScroll={handleScroll}
        className="flex-1 overflow-y-auto px-4 sm:px-6 py-6"
      >
        {messages.length === 0 ? (
          <div className="mx-auto flex min-h-full max-w-2xl flex-col items-center justify-center py-4 sm:py-8 animate-fade-up">
            <div
              className="mb-5 flex h-12 w-12 items-center justify-center rounded-2xl border"
              style={{
                backgroundColor: 'var(--accent-soft)',
                borderColor: 'var(--accent-border)',
                color: 'var(--accent)',
              }}
            >
              <Sparkles className="h-6 w-6" />
            </div>

            <h2
              className="text-center text-2xl font-semibold tracking-tight"
              style={{ color: 'var(--text-primary)' }}
            >
              {hasDocuments
                ? userName
                  ? `Hi, ${userName.split(/\s+/)[0]} — what would you like to know?`
                  : 'What would you like to know?'
                : userName
                  ? `Welcome, ${userName.split(/\s+/)[0]} — upload your first PDF`
                  : 'Upload your first PDF to begin'}
            </h2>
            <p
              className="mt-2 max-w-md text-center text-sm leading-relaxed"
              style={{ color: 'var(--text-secondary)' }}
            >
              {hasDocuments
                ? selectedDocument
                  ? `Ask questions strictly grounded in “${selectedDocument.title}”.`
                  : `Search across ${readyDocCount} indexed document${readyDocCount > 1 ? 's' : ''} with clickable page citations.`
                : 'Drop a PDF anywhere in this window or use the upload button to index pages into PostgreSQL (pgvector).'}
            </p>

            {hasDocuments ? (
              <div className="mt-8 grid w-full gap-3 sm:grid-cols-2">
                {STARTER_PROMPTS.map(({ icon: Icon, title, prompt }) => (
                  <button
                    key={title}
                    type="button"
                    onClick={() => onSend(prompt)}
                    className="group flex flex-col items-start rounded-2xl border p-4 text-left transition cursor-pointer hover:-translate-y-0.5"
                    style={{
                      backgroundColor: 'var(--bg-surface)',
                      borderColor: 'var(--border-subtle)',
                    }}
                  >
                    <div
                      className="mb-2.5 flex h-8 w-8 items-center justify-center rounded-lg border transition"
                      style={{
                        backgroundColor: 'var(--bg-elevated)',
                        borderColor: 'var(--border-subtle)',
                        color: 'var(--accent)',
                      }}
                    >
                      <Icon className="h-4 w-4" />
                    </div>
                    <div
                      className="text-xs font-semibold"
                      style={{ color: 'var(--text-primary)' }}
                    >
                      {title}
                    </div>
                    <div
                      className="mt-1 text-xs leading-relaxed"
                      style={{ color: 'var(--text-muted)' }}
                    >
                      {prompt}
                    </div>
                  </button>
                ))}
              </div>
            ) : (
              onTriggerUpload && (
                <button
                  type="button"
                  onClick={onTriggerUpload}
                  className="mt-7 inline-flex items-center gap-2 rounded-xl px-5 py-2.5 text-sm font-semibold transition cursor-pointer hover:brightness-110"
                  style={{
                    backgroundColor: 'var(--accent)',
                    color: 'var(--accent-contrast)',
                  }}
                >
                  <Upload className="h-4 w-4" />
                  Upload PDF document
                </button>
              )
            )}
          </div>
        ) : (
          <div className="mx-auto max-w-3xl space-y-6 pb-4">
            {messages.map((msg) => {
              const isUser = msg.role === 'user';

              if (isUser) {
                return (
                  <div
                    key={msg.id}
                    className="animate-fade-up flex justify-end"
                  >
                    <div
                      className="max-w-[82%] sm:max-w-[75%] rounded-2xl rounded-br-md px-4 py-2.5 text-[14px] leading-relaxed whitespace-pre-wrap"
                      style={{
                        backgroundColor: 'var(--user-bubble)',
                        color: 'var(--user-bubble-text)',
                      }}
                    >
                      {msg.content}
                    </div>
                  </div>
                );
              }

              return (
                <div
                  key={msg.id}
                  className="animate-fade-up flex items-start gap-3"
                >
                  <div
                    className="mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-xl border"
                    style={{
                      backgroundColor: 'var(--accent-soft)',
                      borderColor: 'var(--accent-border)',
                      color: 'var(--accent)',
                    }}
                  >
                    <Sparkles className="h-4 w-4" />
                  </div>

                  <div className="min-w-0 flex-1 pt-0.5">
                    <div
                      className="text-[11px] font-semibold mb-1.5 flex items-center gap-2"
                      style={{ color: 'var(--text-secondary)' }}
                    >
                      DocuChat
                      {msg.streaming && (
                        <span
                          className="text-[10.5px] font-normal"
                          style={{ color: 'var(--text-muted)' }}
                        >
                          Streaming answer…
                        </span>
                      )}
                    </div>

                    {msg.content ? (
                      <div style={{ color: 'var(--text-primary)' }}>
                        <MarkdownRenderer
                          content={msg.content}
                          onPageClick={(page) =>
                            onInspectCitations(msg.citations, page)
                          }
                        />
                        {msg.streaming && (
                          <span
                            className="ml-0.5 inline-block h-4 w-1.5 rounded-sm animate-pulse align-text-bottom"
                            style={{ backgroundColor: 'var(--accent)' }}
                          />
                        )}
                      </div>
                    ) : (
                      <div className="flex items-center gap-1.5 py-2">
                        <span
                          className="typing-dot h-2 w-2 rounded-full"
                          style={{ backgroundColor: 'var(--accent)' }}
                        />
                        <span
                          className="typing-dot h-2 w-2 rounded-full"
                          style={{ backgroundColor: 'var(--accent)' }}
                        />
                        <span
                          className="typing-dot h-2 w-2 rounded-full"
                          style={{ backgroundColor: 'var(--accent)' }}
                        />
                      </div>
                    )}

                    {!msg.streaming && msg.content && (
                      <AssistantActions
                        message={msg}
                        onInspectCitations={onInspectCitations}
                      />
                    )}
                  </div>
                </div>
              );
            })}
            <div ref={bottomRef} />
          </div>
        )}
      </div>

      {/* Scroll-to-bottom pill */}
      {showScrollBtn && (
        <button
          type="button"
          onClick={scrollToBottom}
          aria-label="Scroll to latest message"
          className="absolute bottom-28 left-1/2 -translate-x-1/2 flex h-8 w-8 items-center justify-center rounded-full border transition cursor-pointer hover:scale-105"
          style={{
            backgroundColor: 'var(--bg-surface)',
            borderColor: 'var(--border-default)',
            color: 'var(--text-secondary)',
            boxShadow: 'var(--shadow-pop)',
          }}
        >
          <ArrowDown className="h-4 w-4" />
        </button>
      )}

      {/* Composer */}
      <div
        className="shrink-0 px-3 sm:px-6 pt-2 safe-pb"
        style={{ backgroundColor: 'var(--bg-app)' }}
      >
        <form
          onSubmit={handleSubmit}
          className="mx-auto max-w-3xl rounded-2xl border p-2 transition focus-within:ring-2"
          style={{
            backgroundColor: 'var(--bg-surface)',
            borderColor: 'var(--border-default)',
            boxShadow: 'var(--shadow-card)',
          }}
        >
          <div className="flex items-end gap-2">
            <textarea
              ref={textareaRef}
              rows={1}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder={
                hasDocuments
                  ? selectedDocument
                    ? `Ask about ${selectedDocument.title}…`
                    : 'Ask a question across your PDFs…'
                  : 'Upload a PDF to start chatting…'
              }
              disabled={sending}
              className="max-h-40 flex-1 resize-none bg-transparent px-2.5 py-2 text-[14px] leading-relaxed focus:outline-none disabled:opacity-60"
              style={{ color: 'var(--text-primary)' }}
            />

            {sending ? (
              <button
                type="button"
                onClick={onStop}
                aria-label="Stop generating"
                className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl transition cursor-pointer hover:opacity-90"
                style={{
                  backgroundColor: 'var(--bg-elevated)',
                  color: 'var(--text-primary)',
                  border: '1px solid var(--border-strong)',
                }}
              >
                <Square className="h-3.5 w-3.5 fill-current" />
              </button>
            ) : (
              <button
                type="submit"
                disabled={!input.trim()}
                aria-label="Send message"
                className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl transition cursor-pointer disabled:cursor-not-allowed disabled:opacity-35 hover:brightness-110"
                style={{
                  backgroundColor: 'var(--accent)',
                  color: 'var(--accent-contrast)',
                }}
              >
                <ArrowUp className="h-4 w-4 stroke-[2.5]" />
              </button>
            )}
          </div>
        </form>

        <div
          className="mx-auto mt-2 hidden sm:flex max-w-3xl items-center justify-between px-2 text-[10.5px]"
          style={{ color: 'var(--text-muted)' }}
        >
          <span>
            <kbd className="rounded px-1 py-0.5 text-[10px]">Enter</kbd> to send ·{' '}
            <kbd className="rounded px-1 py-0.5 text-[10px]">Shift+Enter</kbd>{' '}
            for newline
          </span>
          <span className="hidden sm:inline">
            Answers are grounded in your uploaded PDFs
          </span>
        </div>
      </div>
    </div>
  );
}

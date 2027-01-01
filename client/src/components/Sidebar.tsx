import {
  useMemo,
  useRef,
  useState,
  type ChangeEvent,
  type DragEvent,
} from 'react';
import {
  AlertCircle,
  Check,
  FileText,
  Layers,
  Loader2,
  LogOut,
  MessageSquare,
  Moon,
  Plus,
  Search,
  Sun,
  Trash2,
  UploadCloud,
  X,
} from 'lucide-react';
import {
  formatFileSize,
  getInitials,
  groupConversationsByDate,
} from '../lib/utils';
import type { ConversationItem, DocumentItem, ThemeMode } from '../types';

interface SidebarProps {
  userName?: string | null;
  userEmail: string;
  documents: DocumentItem[];
  conversations: ConversationItem[];
  selectedDocumentId: string | null;
  activeConversationId: string | null;
  uploading: boolean;
  theme: ThemeMode;
  mobileOpen: boolean;
  onCloseMobile: () => void;
  onToggleTheme: () => void;
  onSelectDocument: (id: string | null) => void;
  onUploadPdf: (file: File) => void;
  onDeleteDocument: (id: string) => void;
  onNewChat: () => void;
  onSelectConversation: (id: string) => void;
  onDeleteConversation: (id: string) => void;
  onSignOut: () => void;
}

export function Sidebar({
  userName,
  userEmail,
  documents,
  conversations,
  selectedDocumentId,
  activeConversationId,
  uploading,
  theme,
  mobileOpen,
  onCloseMobile,
  onToggleTheme,
  onSelectDocument,
  onUploadPdf,
  onDeleteDocument,
  onNewChat,
  onSelectConversation,
  onDeleteConversation,
  onSignOut,
}: SidebarProps) {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [searchQuery, setSearchQuery] = useState('');
  const [dragActive, setDragActive] = useState(false);
  const [confirmDocId, setConfirmDocId] = useState<string | null>(null);
  const [confirmConvoId, setConfirmConvoId] = useState<string | null>(null);

  const normalizedQuery = searchQuery.trim().toLowerCase();

  const filteredDocuments = useMemo(() => {
    if (!normalizedQuery) return documents;
    return documents.filter((d) =>
      d.title.toLowerCase().includes(normalizedQuery),
    );
  }, [documents, normalizedQuery]);

  const filteredConversations = useMemo(() => {
    if (!normalizedQuery) return conversations;
    return conversations.filter((c) =>
      c.title.toLowerCase().includes(normalizedQuery),
    );
  }, [conversations, normalizedQuery]);

  const groupedConversations = useMemo(
    () => groupConversationsByDate(filteredConversations),
    [filteredConversations],
  );

  function handleFileChange(e: ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (file) onUploadPdf(file);
    e.target.value = '';
  }

  function handleDrop(e: DragEvent<HTMLDivElement>) {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    const file = e.dataTransfer.files?.[0];
    if (file) onUploadPdf(file);
  }

  const sidebarContent = (
    <aside
      className="flex h-full w-[280px] max-w-[85vw] shrink-0 flex-col border-r safe-pt"
      style={{
        backgroundColor: 'var(--bg-sidebar)',
        borderColor: 'var(--border-subtle)',
      }}
    >
      {/* Brand header */}
      <div
        className="flex h-14 shrink-0 items-center justify-between border-b px-4"
        style={{ borderColor: 'var(--border-subtle)' }}
      >
        <div className="flex items-center gap-2.5 min-w-0">
          <div
            className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border"
            style={{
              backgroundColor: 'var(--accent-soft)',
              borderColor: 'var(--accent-border)',
              color: 'var(--accent)',
            }}
          >
            <FileText className="h-4 w-4" />
          </div>
          <div className="min-w-0">
            <h1
              className="text-sm font-semibold leading-tight tracking-tight"
              style={{ color: 'var(--text-primary)' }}
            >
              DocuChat
            </h1>
            <p
              className="truncate text-[10.5px]"
              style={{ color: 'var(--text-muted)' }}
            >
              pgvector · Groq RAG
            </p>
          </div>
        </div>

        <button
          type="button"
          onClick={onCloseMobile}
          className="rounded-lg p-1.5 lg:hidden cursor-pointer"
          style={{ color: 'var(--text-muted)' }}
          aria-label="Close sidebar"
        >
          <X className="h-4 w-4" />
        </button>
      </div>

      {/* New Chat + Upload Dropzone */}
      <div className="p-3 space-y-2.5">
        <button
          type="button"
          onClick={() => {
            onNewChat();
            onCloseMobile();
          }}
          className="flex w-full items-center justify-center gap-2 rounded-xl px-3 py-2.5 text-xs font-semibold transition cursor-pointer hover:brightness-110"
          style={{
            backgroundColor: 'var(--accent)',
            color: 'var(--accent-contrast)',
          }}
        >
          <Plus className="h-4 w-4" />
          New chat
        </button>

        <input
          ref={fileInputRef}
          type="file"
          accept="application/pdf,.pdf"
          className="hidden"
          onChange={handleFileChange}
        />

        <div
          role="button"
          tabIndex={0}
          onClick={() => !uploading && fileInputRef.current?.click()}
          onKeyDown={(e) => {
            if ((e.key === 'Enter' || e.key === ' ') && !uploading) {
              e.preventDefault();
              fileInputRef.current?.click();
            }
          }}
          onDragOver={(e) => {
            e.preventDefault();
            setDragActive(true);
          }}
          onDragLeave={() => setDragActive(false)}
          onDrop={handleDrop}
          className="flex flex-col items-center justify-center gap-1 rounded-xl border border-dashed px-3 py-3 text-center transition cursor-pointer"
          style={{
            backgroundColor: dragActive
              ? 'var(--accent-soft)'
              : 'var(--bg-elevated)',
            borderColor: dragActive ? 'var(--accent)' : 'var(--border-default)',
          }}
        >
          {uploading ? (
            <>
              <Loader2
                className="h-4 w-4 animate-spin"
                style={{ color: 'var(--accent)' }}
              />
              <span
                className="text-xs font-medium"
                style={{ color: 'var(--text-primary)' }}
              >
                Indexing PDF…
              </span>
              <span
                className="text-[10.5px]"
                style={{ color: 'var(--text-muted)' }}
              >
                Chunking & generating embeddings
              </span>
            </>
          ) : (
            <>
              <UploadCloud
                className="h-4 w-4"
                style={{
                  color: dragActive ? 'var(--accent)' : 'var(--text-secondary)',
                }}
              />
              <span
                className="text-xs font-medium"
                style={{ color: 'var(--text-primary)' }}
              >
                Upload or drop PDF
              </span>
              <span
                className="text-[10.5px]"
                style={{ color: 'var(--text-muted)' }}
              >
                Max 10 MB · Selectable text
              </span>
            </>
          )}
        </div>

        {/* Search filter (shows when workspace has items) */}
        {(documents.length > 0 || conversations.length > 0) && (
          <div className="relative">
            <Search
              className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2"
              style={{ color: 'var(--text-muted)' }}
            />
            <input
              type="text"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Filter PDFs & chats…"
              className="w-full rounded-lg border py-1.5 pl-8 pr-7 text-xs focus:outline-none focus:ring-1"
              style={{
                backgroundColor: 'var(--bg-input)',
                borderColor: 'var(--border-subtle)',
                color: 'var(--text-primary)',
              }}
            />
            {searchQuery && (
              <button
                type="button"
                onClick={() => setSearchQuery('')}
                className="absolute right-2 top-1/2 -translate-y-1/2 cursor-pointer"
                style={{ color: 'var(--text-muted)' }}
                aria-label="Clear filter"
              >
                <X className="h-3 w-3" />
              </button>
            )}
          </div>
        )}
      </div>

      {/* Scrollable Lists */}
      <div className="flex-1 overflow-y-auto px-3 pb-3 space-y-5">
        {/* Documents */}
        <section>
          <div className="flex items-center justify-between px-1.5 mb-2">
            <h2
              className="text-[10.5px] font-semibold uppercase tracking-wider"
              style={{ color: 'var(--text-muted)' }}
            >
              Knowledge base ({documents.length})
            </h2>
            {selectedDocumentId && (
              <button
                type="button"
                onClick={() => onSelectDocument(null)}
                className="flex items-center gap-1 text-[10.5px] font-medium hover:underline cursor-pointer"
                style={{ color: 'var(--accent)' }}
              >
                <Layers className="h-3 w-3" />
                All
              </button>
            )}
          </div>

          {filteredDocuments.length === 0 ? (
            <p
              className="px-2 py-2 text-xs"
              style={{ color: 'var(--text-muted)' }}
            >
              {normalizedQuery
                ? 'No matching documents.'
                : 'No PDFs indexed yet.'}
            </p>
          ) : (
            <ul className="space-y-1">
              {filteredDocuments.map((doc) => {
                const isSelected = selectedDocumentId === doc.id;
                const isConfirming = confirmDocId === doc.id;
                return (
                  <li
                    key={doc.id}
                    className="group flex items-center justify-between rounded-xl border px-2.5 py-2 transition"
                    style={{
                      backgroundColor: isSelected
                        ? 'var(--accent-soft)'
                        : 'transparent',
                      borderColor: isSelected
                        ? 'var(--accent-border)'
                        : 'transparent',
                    }}
                  >
                    <button
                      type="button"
                      onClick={() => {
                        onSelectDocument(isSelected ? null : doc.id);
                        setConfirmDocId(null);
                      }}
                      className="flex flex-1 items-start gap-2.5 text-left min-w-0 cursor-pointer"
                    >
                      <div className="mt-0.5 shrink-0">
                        {doc.status === 'processing' ? (
                          <Loader2
                            className="h-3.5 w-3.5 animate-spin"
                            style={{ color: 'var(--warning)' }}
                          />
                        ) : doc.status === 'failed' ? (
                          <AlertCircle
                            className="h-3.5 w-3.5"
                            style={{ color: 'var(--danger)' }}
                          />
                        ) : (
                          <FileText
                            className="h-3.5 w-3.5"
                            style={{
                              color: isSelected
                                ? 'var(--accent)'
                                : 'var(--text-muted)',
                            }}
                          />
                        )}
                      </div>
                      <div className="min-w-0 flex-1">
                        <div
                          className="truncate text-xs font-medium"
                          style={{
                            color: isSelected
                              ? 'var(--text-primary)'
                              : 'var(--text-secondary)',
                          }}
                        >
                          {doc.title}
                        </div>
                        <div
                          className="mt-0.5 flex items-center gap-1.5 text-[10px]"
                          style={{ color: 'var(--text-muted)' }}
                        >
                          {doc.status === 'ready' ? (
                            <>
                              <span
                                className="inline-block h-1.5 w-1.5 rounded-full"
                                style={{ backgroundColor: 'var(--success)' }}
                              />
                              <span>
                                {doc.page_count}p · {doc.chunk_count} chunks ·{' '}
                                {formatFileSize(doc.file_size_bytes)}
                              </span>
                            </>
                          ) : (
                            <span className="capitalize">{doc.status}</span>
                          )}
                        </div>
                      </div>
                    </button>

                    {isConfirming ? (
                      <div className="flex items-center gap-0.5 ml-1">
                        <button
                          type="button"
                          onClick={() => {
                            onDeleteDocument(doc.id);
                            setConfirmDocId(null);
                          }}
                          className="rounded-md p-1 transition cursor-pointer"
                          style={{
                            backgroundColor: 'var(--danger-soft)',
                            color: 'var(--danger)',
                          }}
                          title="Confirm delete"
                          aria-label="Confirm delete document"
                        >
                          <Check className="h-3 w-3" />
                        </button>
                        <button
                          type="button"
                          onClick={() => setConfirmDocId(null)}
                          className="rounded-md p-1 transition cursor-pointer"
                          style={{ color: 'var(--text-muted)' }}
                          title="Cancel"
                          aria-label="Cancel delete"
                        >
                          <X className="h-3 w-3" />
                        </button>
                      </div>
                    ) : (
                      <button
                        type="button"
                        onClick={() => setConfirmDocId(doc.id)}
                        title="Delete document"
                        aria-label={`Delete ${doc.title}`}
                        className="ml-1 rounded-md p-1.5 opacity-70 transition lg:opacity-0 lg:group-hover:opacity-100 focus:opacity-100 cursor-pointer"
                        style={{ color: 'var(--text-muted)' }}
                      >
                        <Trash2 className="h-3.5 w-3.5 hover:text-rose-400" />
                      </button>
                    )}
                  </li>
                );
              })}
            </ul>
          )}
        </section>

        {/* Conversations grouped by date */}
        <section>
          <h2
            className="px-1.5 mb-2 text-[10.5px] font-semibold uppercase tracking-wider"
            style={{ color: 'var(--text-muted)' }}
          >
            History
          </h2>

          {groupedConversations.length === 0 ? (
            <p
              className="px-2 py-2 text-xs"
              style={{ color: 'var(--text-muted)' }}
            >
              {normalizedQuery
                ? 'No matching conversations.'
                : 'Your conversations will appear here.'}
            </p>
          ) : (
            <div className="space-y-3">
              {groupedConversations.map((group) => (
                <div key={group.label}>
                  <div
                    className="px-2 mb-1 text-[10px] font-medium"
                    style={{ color: 'var(--text-muted)' }}
                  >
                    {group.label}
                  </div>
                  <ul className="space-y-0.5">
                    {group.items.map((convo) => {
                      const isActive = activeConversationId === convo.id;
                      const isConfirming = confirmConvoId === convo.id;
                      return (
                        <li
                          key={convo.id}
                          className="group flex items-center justify-between rounded-lg px-2 py-1.5 transition"
                          style={{
                            backgroundColor: isActive
                              ? 'var(--bg-hover)'
                              : 'transparent',
                          }}
                        >
                          <button
                            type="button"
                            onClick={() => {
                              onSelectConversation(convo.id);
                              onCloseMobile();
                            }}
                            className="flex flex-1 items-center gap-2 text-left min-w-0 cursor-pointer"
                          >
                            <MessageSquare
                              className="h-3.5 w-3.5 shrink-0"
                              style={{
                                color: isActive
                                  ? 'var(--text-primary)'
                                  : 'var(--text-muted)',
                              }}
                            />
                            <span
                              className="truncate text-xs"
                              style={{
                                color: isActive
                                  ? 'var(--text-primary)'
                                  : 'var(--text-secondary)',
                                fontWeight: isActive ? 500 : 400,
                              }}
                            >
                              {convo.title}
                            </span>
                          </button>

                          {isConfirming ? (
                            <div className="flex items-center gap-0.5 ml-1">
                              <button
                                type="button"
                                onClick={() => {
                                  onDeleteConversation(convo.id);
                                  setConfirmConvoId(null);
                                }}
                                className="rounded-md p-1 cursor-pointer"
                                style={{
                                  backgroundColor: 'var(--danger-soft)',
                                  color: 'var(--danger)',
                                }}
                                aria-label="Confirm delete conversation"
                              >
                                <Check className="h-3 w-3" />
                              </button>
                              <button
                                type="button"
                                onClick={() => setConfirmConvoId(null)}
                                className="rounded-md p-1 cursor-pointer"
                                style={{ color: 'var(--text-muted)' }}
                                aria-label="Cancel delete"
                              >
                                <X className="h-3 w-3" />
                              </button>
                            </div>
                          ) : (
                            <button
                              type="button"
                              onClick={() => setConfirmConvoId(convo.id)}
                              title="Delete conversation"
                              aria-label={`Delete ${convo.title}`}
                              className="ml-1 rounded-md p-1.5 opacity-70 transition lg:opacity-0 lg:group-hover:opacity-100 focus:opacity-100 cursor-pointer"
                              style={{ color: 'var(--text-muted)' }}
                            >
                              <Trash2 className="h-3.5 w-3.5 hover:text-rose-400" />
                            </button>
                          )}
                        </li>
                      );
                    })}
                  </ul>
                </div>
              ))}
            </div>
          )}
        </section>
      </div>

      {/* Footer user bar */}
      <div
        className="flex shrink-0 items-center justify-between gap-2 border-t px-3 pt-3 safe-pb"
        style={{ borderColor: 'var(--border-subtle)' }}
      >
        <div className="flex items-center gap-2.5 min-w-0">
          <div
            className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full text-[11px] font-semibold"
            style={{
              backgroundColor: 'var(--accent-soft)',
              color: 'var(--accent)',
            }}
          >
            {getInitials(userName || userEmail)}
          </div>
          <div className="min-w-0">
            <p
              className="truncate text-xs font-medium leading-tight"
              style={{ color: 'var(--text-primary)' }}
              title={userName || userEmail}
            >
              {userName || userEmail}
            </p>
            {userName && (
              <p
                className="truncate text-[10.5px] leading-tight mt-0.5"
                style={{ color: 'var(--text-muted)' }}
                title={userEmail}
              >
                {userEmail}
              </p>
            )}
          </div>
        </div>

        <div className="flex items-center gap-1 shrink-0">
          <button
            type="button"
            onClick={onToggleTheme}
            title={`Switch to ${theme === 'dark' ? 'light' : 'dark'} mode`}
            aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} mode`}
            className="rounded-lg p-1.5 transition hover:opacity-80 cursor-pointer"
            style={{ color: 'var(--text-muted)' }}
          >
            {theme === 'dark' ? (
              <Sun className="h-4 w-4" />
            ) : (
              <Moon className="h-4 w-4" />
            )}
          </button>
          <button
            type="button"
            onClick={onSignOut}
            title="Sign out"
            aria-label="Sign out"
            className="rounded-lg p-1.5 transition hover:opacity-80 cursor-pointer"
            style={{ color: 'var(--text-muted)' }}
          >
            <LogOut className="h-4 w-4" />
          </button>
        </div>
      </div>
    </aside>
  );

  return (
    <>
      {/* Desktop sidebar */}
      <div className="hidden lg:flex h-full">{sidebarContent}</div>

      {/* Mobile slide-over drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-40 flex lg:hidden">
          <div
            className="fixed inset-0"
            style={{ backgroundColor: 'var(--bg-overlay)' }}
            onClick={onCloseMobile}
            aria-hidden="true"
          />
          <div className="animate-slide-left relative z-50 flex h-full">
            {sidebarContent}
          </div>
        </div>
      )}
    </>
  );
}

import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ChangeEvent,
  type DragEvent,
} from 'react';
import type { Session } from '@supabase/supabase-js';
import { Loader2, UploadCloud } from 'lucide-react';
import { AuthScreen } from './components/AuthScreen';
import { ChatView } from './components/ChatView';
import { Sidebar } from './components/Sidebar';
import { SourceInspector } from './components/SourceInspector';
import { ToastStack } from './components/Toast';
import {
  deleteConversation,
  deleteDocument,
  fetchConversations,
  fetchDocuments,
  fetchMessages,
  streamChat,
  uploadDocument,
} from './lib/api';
import { supabase } from './lib/supabase';
import type {
  ChatMessage,
  Citation,
  ConversationItem,
  DocumentItem,
  SearchMode,
  ThemeMode,
  ToastItem,
} from './types';

function getInitialTheme(): ThemeMode {
  try {
    const stored = localStorage.getItem('docuchat-theme');
    if (stored === 'light' || stored === 'dark') return stored;
  } catch {
    // ignore storage errors
  }
  return 'light';
}

export function App() {
  const [theme, setTheme] = useState<ThemeMode>(getInitialTheme);
  const [session, setSession] = useState<Session | null>(null);
  const [authLoading, setAuthLoading] = useState(true);

  const [documents, setDocuments] = useState<DocumentItem[]>([]);
  const [conversations, setConversations] = useState<ConversationItem[]>([]);
  const [selectedDocumentId, setSelectedDocumentId] = useState<string | null>(
    null,
  );
  const [activeConversationId, setActiveConversationId] = useState<
    string | null
  >(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);

  const [uploading, setUploading] = useState(false);
  const [sending, setSending] = useState(false);
  const [searchMode, setSearchMode] = useState<SearchMode>('hybrid');
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [windowDragActive, setWindowDragActive] = useState(false);

  // Source inspector state
  const [inspectorOpen, setInspectorOpen] = useState(false);
  const [inspectedCitations, setInspectedCitations] = useState<Citation[]>([]);
  const [highlightedPage, setHighlightedPage] = useState<number | null>(null);

  // Toasts
  const [toasts, setToasts] = useState<ToastItem[]>([]);

  const abortControllerRef = useRef<AbortController | null>(null);
  const uploadInputRef = useRef<HTMLInputElement>(null);
  const dragDepthRef = useRef(0);

  // Sync theme attribute to <html>
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try {
      localStorage.setItem('docuchat-theme', theme);
    } catch {
      // ignore storage errors
    }
  }, [theme]);

  const toggleTheme = useCallback(() => {
    setTheme((prev) => (prev === 'dark' ? 'light' : 'dark'));
  }, []);

  const addToast = useCallback(
    (type: ToastItem['type'], message: string) => {
      const id = `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
      setToasts((prev) => [...prev.slice(-3), { id, type, message }]);
      setTimeout(() => {
        setToasts((prev) => prev.filter((t) => t.id !== id));
      }, 4500);
    },
    [],
  );

  const dismissToast = useCallback((id: string) => {
    setToasts((prev) => prev.filter((t) => t.id !== id));
  }, []);

  // Escape closes drawers
  useEffect(() => {
    function onKeyDown(e: globalThis.KeyboardEvent) {
      if (e.key === 'Escape') {
        setInspectorOpen(false);
        setMobileMenuOpen(false);
      }
    }
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  // Auth lifecycle
  useEffect(() => {
    supabase.auth.getSession().then(({ data }) => {
      setSession(data.session);
      setAuthLoading(false);
    });

    const {
      data: { subscription },
    } = supabase.auth.onAuthStateChange((_event, nextSession) => {
      setSession(nextSession);
    });

    return () => subscription.unsubscribe();
  }, []);

  const loadWorkspace = useCallback(
    async (token: string) => {
      try {
        const [docs, convos] = await Promise.all([
          fetchDocuments(token),
          fetchConversations(token),
        ]);
        setDocuments(docs);
        setConversations(convos);
      } catch (err) {
        addToast(
          'error',
          err instanceof Error ? err.message : 'Failed to load workspace.',
        );
      }
    },
    [addToast],
  );

  useEffect(() => {
    if (session?.access_token) {
      loadWorkspace(session.access_token);
    } else {
      setDocuments([]);
      setConversations([]);
      setMessages([]);
      setActiveConversationId(null);
      setSelectedDocumentId(null);
      setInspectedCitations([]);
      setInspectorOpen(false);
    }
  }, [session?.access_token, loadWorkspace]);

  const latestCitations = useMemo(() => {
    for (let i = messages.length - 1; i >= 0; i -= 1) {
      if (messages[i].role === 'assistant' && messages[i].citations.length > 0) {
        return messages[i].citations;
      }
    }
    return [];
  }, [messages]);

  async function handleUploadPdf(file: File) {
    if (!session) return;
    if (
      file.type !== 'application/pdf' &&
      !file.name.toLowerCase().endsWith('.pdf')
    ) {
      addToast('error', 'Only PDF files are supported.');
      return;
    }

    setUploading(true);
    try {
      const newDoc = await uploadDocument(session.access_token, file);
      setDocuments((prev) => [newDoc, ...prev]);
      setSelectedDocumentId(newDoc.id);
      addToast(
        'success',
        `Indexed “${newDoc.title}” (${newDoc.page_count} pages, ${newDoc.chunk_count} chunks).`,
      );
    } catch (err) {
      addToast(
        'error',
        err instanceof Error ? err.message : 'Failed to upload PDF.',
      );
    } finally {
      setUploading(false);
    }
  }

  async function handleDeleteDocument(id: string) {
    if (!session) return;
    const target = documents.find((d) => d.id === id);

    try {
      await deleteDocument(session.access_token, id);
      setDocuments((prev) => prev.filter((d) => d.id !== id));
      if (selectedDocumentId === id) setSelectedDocumentId(null);
      addToast(
        'success',
        target ? `Deleted “${target.title}”.` : 'Document deleted.',
      );
    } catch (err) {
      addToast(
        'error',
        err instanceof Error ? err.message : 'Failed to delete document.',
      );
    }
  }

  async function handleSelectConversation(id: string) {
    if (!session) return;
    setActiveConversationId(id);
    setHighlightedPage(null);

    try {
      const history = await fetchMessages(session.access_token, id);
      setMessages(history);
      const lastWithCitations = [...history]
        .reverse()
        .find((m) => m.role === 'assistant' && m.citations.length > 0);
      setInspectedCitations(lastWithCitations?.citations ?? []);
    } catch (err) {
      addToast(
        'error',
        err instanceof Error ? err.message : 'Failed to load messages.',
      );
    }
  }

  async function handleDeleteConversation(id: string) {
    if (!session) return;

    try {
      await deleteConversation(session.access_token, id);
      setConversations((prev) => prev.filter((c) => c.id !== id));
      if (activeConversationId === id) {
        setActiveConversationId(null);
        setMessages([]);
        setInspectedCitations([]);
        setInspectorOpen(false);
      }
      addToast('info', 'Conversation deleted.');
    } catch (err) {
      addToast(
        'error',
        err instanceof Error ? err.message : 'Failed to delete conversation.',
      );
    }
  }

  function handleNewChat() {
    abortControllerRef.current?.abort();
    abortControllerRef.current = null;
    setSending(false);
    setActiveConversationId(null);
    setMessages([]);
    setInspectedCitations([]);
    setHighlightedPage(null);
    setInspectorOpen(false);
  }

  function handleInspectCitations(citations: Citation[], highlightPage?: number) {
    setInspectedCitations(citations);
    setHighlightedPage(highlightPage ?? null);
    setInspectorOpen(true);
  }

  function handleToggleInspector() {
    if (!inspectorOpen && inspectedCitations.length === 0 && latestCitations.length > 0) {
      setInspectedCitations(latestCitations);
    }
    setInspectorOpen((prev) => !prev);
  }

  function handleStopGeneration() {
    if (!abortControllerRef.current) return;
    abortControllerRef.current.abort();
    abortControllerRef.current = null;
    setSending(false);
    setMessages((prev) =>
      prev.map((m) =>
        m.streaming ? { ...m, streaming: false, stopped: true } : m,
      ),
    );
    addToast('info', 'Stopped generating response.');
  }

  async function handleSendMessage(question: string) {
    if (!session || sending) return;
    setSending(true);

    const controller = new AbortController();
    abortControllerRef.current = controller;

    const nowIso = new Date().toISOString();
    const userMsgId = `user-${Date.now()}`;
    const assistantMsgId = `assistant-${Date.now()}`;

    setMessages((prev) => [
      ...prev,
      {
        id: userMsgId,
        role: 'user',
        content: question,
        citations: [],
        created_at: nowIso,
      },
      {
        id: assistantMsgId,
        role: 'assistant',
        content: '',
        citations: [],
        created_at: nowIso,
        streaming: true,
      },
    ]);

    try {
      await streamChat(
        session.access_token,
        {
          question,
          conversationId: activeConversationId ?? undefined,
          documentId: selectedDocumentId,
          searchMode,
        },
        {
          onMeta: ({ conversationId, citations }) => {
            if (!activeConversationId) {
              setActiveConversationId(conversationId);
            }
            setInspectedCitations(citations);
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantMsgId ? { ...m, citations } : m,
              ),
            );
          },
          onToken: (token) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantMsgId
                  ? { ...m, content: m.content + token }
                  : m,
              ),
            );
          },
          onDone: ({ citations }) => {
            setInspectedCitations(citations);
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantMsgId
                  ? {
                      ...m,
                      citations,
                      streaming: false,
                      created_at: new Date().toISOString(),
                    }
                  : m,
              ),
            );
            fetchConversations(session.access_token)
              .then(setConversations)
              .catch(() => {});
          },
          onError: (message) => {
            addToast('error', message);
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantMsgId ? { ...m, streaming: false } : m,
              ),
            );
          },
        },
        controller.signal,
      );
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') {
        return;
      }
      const message = err instanceof Error ? err.message : 'Chat request failed.';
      addToast('error', message);
      setMessages((prev) => prev.filter((m) => m.id !== assistantMsgId));
    } finally {
      if (abortControllerRef.current === controller) {
        abortControllerRef.current = null;
      }
      setSending(false);
    }
  }

  async function handleSignOut() {
    abortControllerRef.current?.abort();
    await supabase.auth.signOut();
  }

  // Global window drag-and-drop handlers
  function handleWindowDragEnter(e: DragEvent<HTMLDivElement>) {
    e.preventDefault();
    if (!e.dataTransfer.types.includes('Files')) return;
    dragDepthRef.current += 1;
    setWindowDragActive(true);
  }

  function handleWindowDragOver(e: DragEvent<HTMLDivElement>) {
    e.preventDefault();
  }

  function handleWindowDragLeave(e: DragEvent<HTMLDivElement>) {
    e.preventDefault();
    dragDepthRef.current = Math.max(0, dragDepthRef.current - 1);
    if (dragDepthRef.current === 0) {
      setWindowDragActive(false);
    }
  }

  function handleWindowDrop(e: DragEvent<HTMLDivElement>) {
    e.preventDefault();
    dragDepthRef.current = 0;
    setWindowDragActive(false);
    const file = e.dataTransfer.files?.[0];
    if (file && !uploading) {
      handleUploadPdf(file);
    }
  }

  function handleHiddenUploadChange(e: ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (file) handleUploadPdf(file);
    e.target.value = '';
  }

  if (authLoading) {
    return (
      <div
        className="flex min-h-dvh items-center justify-center"
        style={{ backgroundColor: 'var(--bg-app)' }}
      >
        <Loader2
          className="h-6 w-6 animate-spin"
          style={{ color: 'var(--accent)' }}
        />
      </div>
    );
  }

  if (!session) {
    return (
      <AuthScreen
        theme={theme}
        onToggleTheme={toggleTheme}
        onAuthSuccess={(message) => addToast('success', message)}
      />
    );
  }

  const userName =
    (session.user.user_metadata?.full_name as string | undefined)?.trim() ||
    null;
  const selectedDocument =
    documents.find((d) => d.id === selectedDocumentId) ?? null;
  const readyDocCount = documents.filter((d) => d.status === 'ready').length;

  return (
    <div
      className="relative flex h-dvh w-full overflow-hidden"
      style={{ backgroundColor: 'var(--bg-app)' }}
      onDragEnter={handleWindowDragEnter}
      onDragOver={handleWindowDragOver}
      onDragLeave={handleWindowDragLeave}
      onDrop={handleWindowDrop}
    >
      {/* Hidden input triggered from empty-state Upload CTA */}
      <input
        ref={uploadInputRef}
        type="file"
        accept="application/pdf,.pdf"
        className="hidden"
        onChange={handleHiddenUploadChange}
      />

      <Sidebar
        userName={userName}
        userEmail={session.user.email ?? 'Signed in'}
        documents={documents}
        conversations={conversations}
        selectedDocumentId={selectedDocumentId}
        activeConversationId={activeConversationId}
        uploading={uploading}
        theme={theme}
        mobileOpen={mobileMenuOpen}
        onCloseMobile={() => setMobileMenuOpen(false)}
        onToggleTheme={toggleTheme}
        onSelectDocument={setSelectedDocumentId}
        onUploadPdf={handleUploadPdf}
        onDeleteDocument={handleDeleteDocument}
        onNewChat={handleNewChat}
        onSelectConversation={handleSelectConversation}
        onDeleteConversation={handleDeleteConversation}
        onSignOut={handleSignOut}
      />

      <main className="flex flex-1 min-w-0">
        <ChatView
          userName={userName}
          messages={messages}
          selectedDocument={selectedDocument}
          readyDocCount={readyDocCount}
          sending={sending}
          inspectorOpen={inspectorOpen}
          latestCitationCount={
            inspectedCitations.length || latestCitations.length
          }
          searchMode={searchMode}
          onChangeSearchMode={setSearchMode}
          onSend={handleSendMessage}
          onStop={handleStopGeneration}
          onOpenMobileMenu={() => setMobileMenuOpen(true)}
          onToggleInspector={handleToggleInspector}
          onInspectCitations={handleInspectCitations}
          onTriggerUpload={() => uploadInputRef.current?.click()}
        />

        <SourceInspector
          open={inspectorOpen}
          accessToken={session.access_token}
          citations={
            inspectedCitations.length > 0 ? inspectedCitations : latestCitations
          }
          highlightedPage={highlightedPage}
          fallbackDocumentId={selectedDocument?.id ?? null}
          fallbackDocumentTitle={selectedDocument?.title ?? null}
          onClose={() => setInspectorOpen(false)}
        />
      </main>

      {/* Global PDF Drop Overlay */}
      {windowDragActive && (
        <div
          className="pointer-events-none fixed inset-0 z-50 flex items-center justify-center backdrop-blur-sm"
          style={{ backgroundColor: 'var(--bg-overlay)' }}
        >
          <div
            className="flex flex-col items-center gap-3 rounded-3xl border-2 border-dashed px-12 py-10 text-center"
            style={{
              backgroundColor: 'var(--bg-surface)',
              borderColor: 'var(--accent)',
              boxShadow: 'var(--shadow-card)',
            }}
          >
            <div
              className="flex h-14 w-14 items-center justify-center rounded-2xl"
              style={{
                backgroundColor: 'var(--accent-soft)',
                color: 'var(--accent)',
              }}
            >
              <UploadCloud className="h-7 w-7" />
            </div>
            <div
              className="text-base font-semibold"
              style={{ color: 'var(--text-primary)' }}
            >
              Drop PDF to index into your workspace
            </div>
            <div
              className="text-xs"
              style={{ color: 'var(--text-muted)' }}
            >
              Pages will be chunked, embedded, and stored in PostgreSQL
            </div>
          </div>
        </div>
      )}

      <ToastStack toasts={toasts} onDismiss={dismissToast} />
    </div>
  );
}

export default App;

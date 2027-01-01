import { useCallback, useEffect, useState } from 'react';
import type { Session } from '@supabase/supabase-js';
import { Loader2 } from 'lucide-react';
import { AuthScreen } from './components/AuthScreen';
import { ChatView } from './components/ChatView';
import { Sidebar } from './components/Sidebar';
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
  ConversationItem,
  DocumentItem,
} from './types';

export function App() {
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
  const [bannerError, setBannerError] = useState<string | null>(null);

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

  const loadWorkspace = useCallback(async (token: string) => {
    try {
      const [docs, convos] = await Promise.all([
        fetchDocuments(token),
        fetchConversations(token),
      ]);
      setDocuments(docs);
      setConversations(convos);
    } catch (err) {
      setBannerError(
        err instanceof Error ? err.message : 'Failed to load workspace.',
      );
    }
  }, []);

  useEffect(() => {
    if (session?.access_token) {
      loadWorkspace(session.access_token);
    } else {
      setDocuments([]);
      setConversations([]);
      setMessages([]);
      setActiveConversationId(null);
      setSelectedDocumentId(null);
    }
  }, [session?.access_token, loadWorkspace]);

  async function handleUploadPdf(file: File) {
    if (!session) return;
    setBannerError(null);
    setUploading(true);

    try {
      const newDoc = await uploadDocument(session.access_token, file);
      setDocuments((prev) => [newDoc, ...prev]);
      setSelectedDocumentId(newDoc.id);
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : 'Upload failed.');
    } finally {
      setUploading(false);
    }
  }

  async function handleDeleteDocument(id: string) {
    if (!session) return;
    setBannerError(null);

    try {
      await deleteDocument(session.access_token, id);
      setDocuments((prev) => prev.filter((d) => d.id !== id));
      if (selectedDocumentId === id) {
        setSelectedDocumentId(null);
      }
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : 'Delete failed.');
    }
  }

  async function handleSelectConversation(id: string) {
    if (!session) return;
    setBannerError(null);
    setActiveConversationId(id);

    try {
      const history = await fetchMessages(session.access_token, id);
      setMessages(history);
    } catch (err) {
      setBannerError(
        err instanceof Error ? err.message : 'Failed to load messages.',
      );
    }
  }

  async function handleDeleteConversation(id: string) {
    if (!session) return;
    setBannerError(null);

    try {
      await deleteConversation(session.access_token, id);
      setConversations((prev) => prev.filter((c) => c.id !== id));
      if (activeConversationId === id) {
        setActiveConversationId(null);
        setMessages([]);
      }
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : 'Delete failed.');
    }
  }

  function handleNewChat() {
    setActiveConversationId(null);
    setMessages([]);
    setBannerError(null);
  }

  async function handleSendMessage(question: string) {
    if (!session || sending) return;
    setBannerError(null);
    setSending(true);

    const userMsgId = `user-${Date.now()}`;
    const assistantMsgId = `assistant-${Date.now()}`;

    setMessages((prev) => [
      ...prev,
      { id: userMsgId, role: 'user', content: question, citations: [] },
      {
        id: assistantMsgId,
        role: 'assistant',
        content: '',
        citations: [],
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
        },
        {
          onMeta: ({ conversationId, citations }) => {
            if (!activeConversationId) {
              setActiveConversationId(conversationId);
            }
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
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantMsgId
                  ? { ...m, citations, streaming: false }
                  : m,
              ),
            );
            // Refresh sidebar conversation order/title
            fetchConversations(session.access_token)
              .then(setConversations)
              .catch(() => {});
          },
          onError: (message) => {
            setBannerError(message);
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantMsgId ? { ...m, streaming: false } : m,
              ),
            );
          },
        },
      );
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Chat failed.';
      setBannerError(message);
      setMessages((prev) => prev.filter((m) => m.id !== assistantMsgId));
    } finally {
      setSending(false);
    }
  }

  async function handleSignOut() {
    await supabase.auth.signOut();
  }

  if (authLoading) {
    return (
      <div className="min-h-screen bg-slate-950 flex items-center justify-center">
        <Loader2 className="h-6 w-6 animate-spin text-indigo-400" />
      </div>
    );
  }

  if (!session) {
    return <AuthScreen />;
  }

  const selectedDocument =
    documents.find((d) => d.id === selectedDocumentId) ?? null;

  return (
    <div className="flex h-screen overflow-hidden bg-slate-950">
      <Sidebar
        userEmail={session.user.email ?? 'Signed in'}
        documents={documents}
        conversations={conversations}
        selectedDocumentId={selectedDocumentId}
        activeConversationId={activeConversationId}
        uploading={uploading}
        onSelectDocument={setSelectedDocumentId}
        onUploadPdf={handleUploadPdf}
        onDeleteDocument={handleDeleteDocument}
        onNewChat={handleNewChat}
        onSelectConversation={handleSelectConversation}
        onDeleteConversation={handleDeleteConversation}
        onSignOut={handleSignOut}
      />

      <main className="flex flex-1 flex-col min-w-0">
        {bannerError && (
          <div className="flex items-center justify-between border-b border-rose-500/40 bg-rose-500/10 px-6 py-2 text-xs text-rose-200">
            <span>{bannerError}</span>
            <button
              type="button"
              onClick={() => setBannerError(null)}
              className="ml-4 font-semibold hover:text-white"
            >
              Dismiss
            </button>
          </div>
        )}
        <ChatView
          messages={messages}
          selectedDocument={selectedDocument}
          sending={sending}
          hasDocuments={documents.some((d) => d.status === 'ready')}
          onSend={handleSendMessage}
        />
      </main>
    </div>
  );
}

export default App;

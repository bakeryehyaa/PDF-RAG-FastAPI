import { useRef, type ChangeEvent } from 'react';
import {
  FileText,
  Loader2,
  LogOut,
  MessageSquare,
  Plus,
  Trash2,
  Upload,
} from 'lucide-react';
import type { ConversationItem, DocumentItem } from '../types';

interface SidebarProps {
  userEmail: string;
  documents: DocumentItem[];
  conversations: ConversationItem[];
  selectedDocumentId: string | null;
  activeConversationId: string | null;
  uploading: boolean;
  onSelectDocument: (id: string | null) => void;
  onUploadPdf: (file: File) => void;
  onDeleteDocument: (id: string) => void;
  onNewChat: () => void;
  onSelectConversation: (id: string) => void;
  onDeleteConversation: (id: string) => void;
  onSignOut: () => void;
}

export function Sidebar({
  userEmail,
  documents,
  conversations,
  selectedDocumentId,
  activeConversationId,
  uploading,
  onSelectDocument,
  onUploadPdf,
  onDeleteDocument,
  onNewChat,
  onSelectConversation,
  onDeleteConversation,
  onSignOut,
}: SidebarProps) {
  const fileInputRef = useRef<HTMLInputElement>(null);

  function handleFileChange(e: ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (file) {
      onUploadPdf(file);
    }
    e.target.value = '';
  }

  return (
    <aside className="flex h-full w-72 shrink-0 flex-col border-r border-slate-800 bg-slate-900/70">
      {/* Brand */}
      <div className="flex items-center gap-2.5 border-b border-slate-800 px-4 py-4">
        <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-indigo-500/15 text-indigo-400 ring-1 ring-indigo-500/30">
          <FileText className="h-4 w-4" />
        </div>
        <div className="min-w-0">
          <h1 className="text-sm font-semibold text-white">DocuChat RAG</h1>
          <p className="text-[11px] text-slate-400 truncate">v2 · Express + pgvector</p>
        </div>
      </div>

      {/* Actions */}
      <div className="p-3 space-y-2 border-b border-slate-800">
        <button
          type="button"
          onClick={onNewChat}
          className="w-full flex items-center justify-center gap-2 rounded-lg bg-indigo-600 px-3 py-2 text-sm font-medium text-white hover:bg-indigo-500 transition"
        >
          <Plus className="h-4 w-4" />
          New Chat
        </button>

        <input
          ref={fileInputRef}
          type="file"
          accept="application/pdf,.pdf"
          className="hidden"
          onChange={handleFileChange}
        />
        <button
          type="button"
          disabled={uploading}
          onClick={() => fileInputRef.current?.click()}
          className="w-full flex items-center justify-center gap-2 rounded-lg border border-slate-700 bg-slate-800/70 px-3 py-2 text-sm font-medium text-slate-200 hover:bg-slate-800 disabled:opacity-60 transition"
        >
          {uploading ? (
            <Loader2 className="h-4 w-4 animate-spin text-indigo-400" />
          ) : (
            <Upload className="h-4 w-4 text-slate-400" />
          )}
          {uploading ? 'Indexing PDF...' : 'Upload PDF'}
        </button>
      </div>

      <div className="flex-1 overflow-y-auto px-3 py-3 space-y-5">
        {/* Documents section */}
        <section>
          <div className="flex items-center justify-between px-1 mb-2">
            <h2 className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              Documents ({documents.length})
            </h2>
            {selectedDocumentId && (
              <button
                type="button"
                onClick={() => onSelectDocument(null)}
                className="text-[11px] text-indigo-400 hover:text-indigo-300"
              >
                Search all
              </button>
            )}
          </div>

          {documents.length === 0 ? (
            <p className="px-2 py-2 text-xs text-slate-500">
              No PDFs uploaded yet.
            </p>
          ) : (
            <ul className="space-y-1">
              {documents.map((doc) => {
                const isSelected = selectedDocumentId === doc.id;
                return (
                  <li
                    key={doc.id}
                    className={`group flex items-center justify-between rounded-lg px-2.5 py-2 text-xs transition ${
                      isSelected
                        ? 'bg-indigo-500/15 text-indigo-200 ring-1 ring-indigo-500/40'
                        : 'text-slate-300 hover:bg-slate-800/70'
                    }`}
                  >
                    <button
                      type="button"
                      onClick={() =>
                        onSelectDocument(isSelected ? null : doc.id)
                      }
                      className="flex flex-1 items-center gap-2 text-left min-w-0"
                    >
                      <FileText className="h-3.5 w-3.5 shrink-0 text-slate-400" />
                      <div className="min-w-0">
                        <div className="truncate font-medium">{doc.title}</div>
                        <div className="text-[10px] text-slate-500">
                          {doc.status === 'ready'
                            ? `${doc.page_count}p · ${doc.chunk_count} chunks`
                            : doc.status}
                        </div>
                      </div>
                    </button>
                    <button
                      type="button"
                      onClick={() => onDeleteDocument(doc.id)}
                      title="Delete PDF"
                      className="ml-1 rounded p-1 text-slate-500 opacity-0 group-hover:opacity-100 hover:bg-rose-500/15 hover:text-rose-400 transition"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </li>
                );
              })}
            </ul>
          )}
        </section>

        {/* Conversations section */}
        <section>
          <h2 className="px-1 mb-2 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
            Conversations
          </h2>

          {conversations.length === 0 ? (
            <p className="px-2 py-2 text-xs text-slate-500">
              Start a chat to see your history here.
            </p>
          ) : (
            <ul className="space-y-1">
              {conversations.map((convo) => {
                const isActive = activeConversationId === convo.id;
                return (
                  <li
                    key={convo.id}
                    className={`group flex items-center justify-between rounded-lg px-2.5 py-2 text-xs transition ${
                      isActive
                        ? 'bg-slate-800 text-white'
                        : 'text-slate-300 hover:bg-slate-800/60'
                    }`}
                  >
                    <button
                      type="button"
                      onClick={() => onSelectConversation(convo.id)}
                      className="flex flex-1 items-center gap-2 text-left min-w-0"
                    >
                      <MessageSquare className="h-3.5 w-3.5 shrink-0 text-slate-500" />
                      <span className="truncate">{convo.title}</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => onDeleteConversation(convo.id)}
                      title="Delete conversation"
                      className="ml-1 rounded p-1 text-slate-500 opacity-0 group-hover:opacity-100 hover:bg-rose-500/15 hover:text-rose-400 transition"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </li>
                );
              })}
            </ul>
          )}
        </section>
      </div>

      {/* Footer user bar */}
      <div className="flex items-center justify-between border-t border-slate-800 px-3 py-3">
        <div className="min-w-0 pr-2">
          <p className="truncate text-xs font-medium text-slate-200">
            {userEmail}
          </p>
        </div>
        <button
          type="button"
          onClick={onSignOut}
          title="Sign out"
          className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-800 hover:text-white transition"
        >
          <LogOut className="h-4 w-4" />
        </button>
      </div>
    </aside>
  );
}

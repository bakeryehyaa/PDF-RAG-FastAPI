import { useEffect, useRef, useState, type FormEvent } from 'react';
import {
  BookOpen,
  Bot,
  ChevronDown,
  ChevronUp,
  Loader2,
  Send,
  Sparkles,
  User,
} from 'lucide-react';
import type { ChatMessage, Citation, DocumentItem } from '../types';

interface ChatViewProps {
  messages: ChatMessage[];
  selectedDocument: DocumentItem | null;
  sending: boolean;
  hasDocuments: boolean;
  onSend: (question: string) => void;
}

const STARTER_PROMPTS = [
  'Summarize the main points of this document.',
  'What are the key requirements or deadlines mentioned?',
  'List any important numbers, dates, or action items.',
];

function CitationList({ citations }: { citations: Citation[] }) {
  const [expanded, setExpanded] = useState(false);

  if (citations.length === 0) return null;

  return (
    <div className="mt-3 pt-2.5 border-t border-slate-700/60">
      <button
        type="button"
        onClick={() => setExpanded((prev) => !prev)}
        className="flex items-center gap-1.5 text-[11px] font-medium text-indigo-300 hover:text-indigo-200 transition"
      >
        <BookOpen className="h-3.5 w-3.5" />
        {citations.length} source{citations.length > 1 ? 's' : ''} cited
        {expanded ? (
          <ChevronUp className="h-3.5 w-3.5" />
        ) : (
          <ChevronDown className="h-3.5 w-3.5" />
        )}
      </button>

      {expanded && (
        <div className="mt-2 space-y-2">
          {citations.map((c, idx) => (
            <div
              key={`${c.documentId}-${c.pageNumber}-${idx}`}
              className="rounded-lg border border-slate-700/70 bg-slate-950/70 p-2.5 text-[11px]"
            >
              <div className="flex items-center justify-between text-slate-300 font-medium mb-1">
                <span>
                  {c.documentTitle} · Page {c.pageNumber}
                </span>
                <span className="text-indigo-400">
                  {Math.round(c.similarity * 100)}% match
                </span>
              </div>
              <p className="text-slate-400 leading-relaxed">{c.excerpt}</p>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

export function ChatView({
  messages,
  selectedDocument,
  sending,
  hasDocuments,
  onSend,
}: ChatViewProps) {
  const [input, setInput] = useState('');
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  function handleSubmit(e: FormEvent) {
    e.preventDefault();
    const trimmed = input.trim();
    if (!trimmed || sending) return;
    setInput('');
    onSend(trimmed);
  }

  return (
    <div className="flex h-full flex-1 flex-col bg-slate-950">
      {/* Header */}
      <header className="flex items-center justify-between border-b border-slate-800 px-6 py-3.5">
        <div>
          <h2 className="text-sm font-semibold text-white">
            {selectedDocument
              ? `Chatting with: ${selectedDocument.title}`
              : 'Chatting across all uploaded PDFs'}
          </h2>
          <p className="text-xs text-slate-400">
            Grounded answers with page-level citations powered by pgvector & Groq
          </p>
        </div>
      </header>

      {/* Message feed */}
      <div className="flex-1 overflow-y-auto px-6 py-6">
        {messages.length === 0 ? (
          <div className="mx-auto max-w-xl py-16 text-center">
            <div className="mx-auto mb-4 flex h-12 w-12 items-center justify-center rounded-2xl bg-indigo-500/15 text-indigo-400 ring-1 ring-indigo-500/30">
              <Sparkles className="h-6 w-6" />
            </div>
            <h3 className="text-lg font-semibold text-white mb-2">
              {hasDocuments
                ? 'Ask anything about your PDFs'
                : 'Upload a PDF to get started'}
            </h3>
            <p className="text-sm text-slate-400 mb-8">
              {hasDocuments
                ? 'Select a specific document on the left or query all of them at once.'
                : 'Use the "Upload PDF" button in the sidebar to index your first document into PostgreSQL.'}
            </p>

            {hasDocuments && (
              <div className="grid gap-2 sm:grid-cols-1">
                {STARTER_PROMPTS.map((prompt) => (
                  <button
                    key={prompt}
                    type="button"
                    onClick={() => onSend(prompt)}
                    className="rounded-xl border border-slate-800 bg-slate-900/60 px-4 py-3 text-left text-sm text-slate-200 hover:border-indigo-500/40 hover:bg-slate-900 transition"
                  >
                    {prompt}
                  </button>
                ))}
              </div>
            )}
          </div>
        ) : (
          <div className="mx-auto max-w-3xl space-y-5">
            {messages.map((msg) => {
              const isUser = msg.role === 'user';
              return (
                <div
                  key={msg.id}
                  className={`flex gap-3 ${isUser ? 'justify-end' : 'justify-start'}`}
                >
                  {!isUser && (
                    <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-indigo-500/15 text-indigo-400 ring-1 ring-indigo-500/30">
                      <Bot className="h-4 w-4" />
                    </div>
                  )}

                  <div
                    className={`max-w-[80%] rounded-2xl px-4 py-3 text-sm leading-relaxed ${
                      isUser
                        ? 'bg-indigo-600 text-white'
                        : 'border border-slate-800 bg-slate-900 text-slate-100'
                    }`}
                  >
                    <p className="whitespace-pre-wrap">
                      {msg.content || (msg.streaming ? 'Thinking...' : '')}
                    </p>
                    {!isUser && msg.streaming && (
                      <span className="inline-block h-3.5 w-1.5 ml-1 bg-indigo-400 animate-pulse align-middle" />
                    )}
                    {!isUser && !msg.streaming && (
                      <CitationList citations={msg.citations} />
                    )}
                  </div>

                  {isUser && (
                    <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-slate-800 text-slate-300">
                      <User className="h-4 w-4" />
                    </div>
                  )}
                </div>
              );
            })}
            <div ref={bottomRef} />
          </div>
        )}
      </div>

      {/* Composer */}
      <form
        onSubmit={handleSubmit}
        className="border-t border-slate-800 bg-slate-950 px-6 py-4"
      >
        <div className="mx-auto flex max-w-3xl items-center gap-2 rounded-xl border border-slate-700 bg-slate-900 px-3 py-2 focus-within:border-indigo-500 focus-within:ring-2 focus-within:ring-indigo-500/20 transition">
          <input
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder={
              hasDocuments
                ? 'Ask a question about your documents...'
                : 'Upload a PDF first to ask questions...'
            }
            disabled={sending}
            className="flex-1 bg-transparent text-sm text-white placeholder:text-slate-500 focus:outline-none disabled:opacity-60"
          />
          <button
            type="submit"
            disabled={!input.trim() || sending}
            className="flex h-9 w-9 items-center justify-center rounded-lg bg-indigo-600 text-white hover:bg-indigo-500 disabled:opacity-40 disabled:cursor-not-allowed transition"
            aria-label="Send message"
          >
            {sending ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Send className="h-4 w-4" />
            )}
          </button>
        </div>
      </form>
    </div>
  );
}

export type SearchMode = 'hybrid' | 'semantic';
export type MatchSource = 'both' | 'semantic' | 'keyword';

export interface Citation {
  documentId: string;
  documentTitle: string;
  pageNumber: number;
  similarity: number;
  excerpt: string;
  matchSource?: MatchSource;
}

export interface DocumentItem {
  id: string;
  title: string;
  file_name: string;
  file_size_bytes: number;
  page_count: number;
  chunk_count: number;
  status: 'processing' | 'ready' | 'failed';
  error_message: string | null;
  created_at: string;
}

export interface ConversationItem {
  id: string;
  document_id: string | null;
  title: string;
  created_at: string;
  updated_at: string;
}

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  citations: Citation[];
  created_at?: string;
  streaming?: boolean;
  stopped?: boolean;
}

export type ThemeMode = 'light' | 'dark';

export interface ToastItem {
  id: string;
  type: 'success' | 'error' | 'info';
  message: string;
}

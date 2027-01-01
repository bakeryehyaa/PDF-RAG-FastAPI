import type { Request } from 'express';

export interface AuthUser {
  id: string;
  email?: string;
}

export interface AuthenticatedRequest extends Request {
  user?: AuthUser;
}

export interface PageText {
  pageNumber: number;
  text: string;
}

export interface TextChunk {
  pageNumber: number;
  chunkIndex: number;
  content: string;
}

export type SearchMode = 'hybrid' | 'semantic';
export type MatchSource = 'both' | 'semantic' | 'keyword';

export interface MatchedChunk {
  id: string;
  document_id: string;
  document_title: string;
  page_number: number;
  chunk_index: number;
  content: string;
  similarity: number;
  keyword_score?: number;
  rrf_score?: number;
  match_source?: MatchSource;
}

export interface Citation {
  documentId: string;
  documentTitle: string;
  pageNumber: number;
  similarity: number;
  excerpt: string;
  matchSource?: MatchSource;
}

export interface DocumentRecord {
  id: string;
  user_id: string;
  title: string;
  file_name: string;
  storage_path: string;
  file_size_bytes: number;
  page_count: number;
  chunk_count: number;
  status: 'processing' | 'ready' | 'failed';
  error_message: string | null;
  created_at: string;
}

export interface ConversationRecord {
  id: string;
  user_id: string;
  document_id: string | null;
  title: string;
  created_at: string;
  updated_at: string;
}

export interface MessageRecord {
  id: string;
  conversation_id: string;
  user_id: string;
  role: 'user' | 'assistant';
  content: string;
  citations: Citation[];
  created_at: string;
}

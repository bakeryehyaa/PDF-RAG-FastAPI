import { Router, type Response } from 'express';
import { z } from 'zod';
import { env } from '../config/env.js';
import { requireAuth } from '../middleware/auth.js';
import { AppError } from '../middleware/errorHandler.js';
import { generateQueryEmbedding } from '../services/embeddings.js';
import { streamAnswer, type ChatHistoryTurn } from '../services/llm.js';
import { getSupabaseAdmin } from '../services/supabase.js';
import type {
  AuthenticatedRequest,
  Citation,
  MatchedChunk,
  SearchMode,
} from '../types/index.js';

export const chatRouter = Router();

const chatRequestSchema = z.object({
  question: z.string().trim().min(1, 'Question cannot be empty.').max(2000),
  conversationId: z.string().uuid().optional(),
  documentId: z.string().uuid().nullable().optional(),
  searchMode: z.enum(['hybrid', 'semantic']).default('hybrid'),
});

function writeSseEvent(res: Response, event: string, data: unknown): void {
  res.write(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`);
}

function toCitations(chunks: MatchedChunk[]): Citation[] {
  return chunks.map((chunk) => ({
    documentId: chunk.document_id,
    documentTitle: chunk.document_title,
    pageNumber: chunk.page_number,
    similarity: Number(chunk.similarity.toFixed(3)),
    excerpt:
      chunk.content.length > 220
        ? `${chunk.content.slice(0, 220).trim()}...`
        : chunk.content,
    matchSource: chunk.match_source ?? 'semantic',
  }));
}

chatRouter.use(requireAuth);

// POST /api/chat — RAG retrieval + Groq SSE streaming response
chatRouter.post('/', async (req: AuthenticatedRequest, res: Response, next) => {
  const parsed = chatRequestSchema.safeParse(req.body);
  if (!parsed.success) {
    next(
      new AppError(
        parsed.error.issues[0]?.message ?? 'Invalid chat request body.',
        400,
      ),
    );
    return;
  }

  const { question, documentId, searchMode } = parsed.data;
  const userId = req.user!.id;
  const supabase = getSupabaseAdmin();

  try {
    // 1. Reuse existing conversation or create a new one titled after the question
    let conversationId = parsed.data.conversationId;

    if (!conversationId) {
      const title =
        question.length > 52 ? `${question.slice(0, 52).trim()}...` : question;

      const { data: created, error: createError } = await supabase
        .from('conversations')
        .insert({
          user_id: userId,
          document_id: documentId ?? null,
          title,
        })
        .select('id')
        .single();

      if (createError || !created) {
        console.error('[chat] Failed to create conversation:', createError);
        throw new AppError(
          `Failed to create conversation: ${createError?.message ?? 'unknown error'}`,
          500,
        );
      }
      conversationId = created.id;
    } else {
      const { data: existing, error: existingError } = await supabase
        .from('conversations')
        .select('id')
        .eq('id', conversationId)
        .eq('user_id', userId)
        .single();

      if (existingError || !existing) {
        throw new AppError('Conversation not found.', 404);
      }
    }

    // 2. Load recent conversation history for follow-up questions
    const { data: historyRows } = await supabase
      .from('messages')
      .select('role, content')
      .eq('conversation_id', conversationId)
      .eq('user_id', userId)
      .order('created_at', { ascending: false })
      .limit(6);

    const history: ChatHistoryTurn[] = (historyRows ?? [])
      .reverse()
      .map((row) => ({
        role: row.role as 'user' | 'assistant',
        content: row.content as string,
      }));

    // 3. Save user message
    const { error: userMsgError } = await supabase.from('messages').insert({
      conversation_id: conversationId,
      user_id: userId,
      role: 'user',
      content: question,
      citations: [],
    });

    if (userMsgError) {
      console.error('[chat] Failed to save user message:', userMsgError);
      throw new AppError(`Failed to save message: ${userMsgError.message}`, 500);
    }

    // 4. Embed query & retrieve chunks (Hybrid RRF or pure Semantic pgvector)
    const queryEmbedding = await generateQueryEmbedding(question);
    let effectiveSearchMode: SearchMode = searchMode;
    let matched: MatchedChunk[] | null = null;
    let rpcError: { message: string } | null = null;

    if (searchMode === 'hybrid') {
      const hybridRes = await supabase.rpc('match_document_chunks_hybrid', {
        query_text: question,
        query_embedding: queryEmbedding,
        match_user_id: userId,
        match_document_id: documentId ?? null,
        match_count: env.TOP_K_CHUNKS,
      });

      if (
        hybridRes.error &&
        hybridRes.error.message.includes('match_document_chunks_hybrid')
      ) {
        console.warn(
          '[chat] Hybrid RPC not installed yet — falling back to semantic search. Run supabase/migrations/002_hybrid_search.sql to enable hybrid RRF search.',
        );
        effectiveSearchMode = 'semantic';
      } else {
        matched = (hybridRes.data ?? null) as MatchedChunk[] | null;
        rpcError = hybridRes.error;
      }
    }

    if (effectiveSearchMode === 'semantic') {
      const semanticRes = await supabase.rpc('match_document_chunks', {
        query_embedding: queryEmbedding,
        match_user_id: userId,
        match_document_id: documentId ?? null,
        match_count: env.TOP_K_CHUNKS,
        similarity_threshold: env.SIMILARITY_THRESHOLD,
      });
      matched = (semanticRes.data ?? null) as MatchedChunk[] | null;
      rpcError = semanticRes.error;
    }

    if (rpcError) {
      throw new AppError(`Vector search failed: ${rpcError.message}`, 500);
    }

    const chunks = (matched ?? []) as MatchedChunk[];
    const citations = toCitations(chunks);

    // 5. Switch response to Server-Sent Events (SSE)
    res.setHeader('Content-Type', 'text/event-stream');
    res.setHeader('Cache-Control', 'no-cache, no-transform');
    res.setHeader('Connection', 'keep-alive');
    res.flushHeaders?.();

    writeSseEvent(res, 'meta', {
      conversationId,
      citations,
      searchMode: effectiveSearchMode,
    });

    let fullAnswer = '';
    try {
      for await (const token of streamAnswer(question, chunks, history)) {
        fullAnswer += token;
        writeSseEvent(res, 'token', { token });
      }
    } catch (streamErr) {
      const message =
        streamErr instanceof Error ? streamErr.message : 'LLM streaming failed.';
      writeSseEvent(res, 'error', { error: message });
      res.end();
      return;
    }

    // 6. Save assistant message + citations & bump conversation updated_at
    const { data: savedMessage } = await supabase
      .from('messages')
      .insert({
        conversation_id: conversationId,
        user_id: userId,
        role: 'assistant',
        content: fullAnswer,
        citations,
      })
      .select('id, created_at')
      .single();

    await supabase
      .from('conversations')
      .update({ updated_at: new Date().toISOString() })
      .eq('id', conversationId)
      .eq('user_id', userId);

    writeSseEvent(res, 'done', {
      conversationId,
      messageId: savedMessage?.id ?? null,
      citations,
      searchMode: effectiveSearchMode,
    });
    res.end();
  } catch (err) {
    if (res.headersSent) {
      const message =
        err instanceof Error ? err.message : 'Unexpected streaming error.';
      writeSseEvent(res, 'error', { error: message });
      res.end();
      return;
    }
    next(err);
  }
});

import { Router, type Response } from 'express';
import { z } from 'zod';
import { requireAuth } from '../middleware/auth.js';
import { AppError } from '../middleware/errorHandler.js';
import { getSupabaseAdmin } from '../services/supabase.js';
import type { AuthenticatedRequest } from '../types/index.js';

export const conversationsRouter = Router();

const createConversationSchema = z.object({
  title: z.string().trim().min(1).max(120).optional(),
  documentId: z.string().uuid().nullable().optional(),
});

conversationsRouter.use(requireAuth);

// GET /api/conversations — list user's chat threads
conversationsRouter.get('/', async (req: AuthenticatedRequest, res: Response, next) => {
  try {
    const supabase = getSupabaseAdmin();
    const { data, error } = await supabase
      .from('conversations')
      .select('*')
      .eq('user_id', req.user!.id)
      .order('updated_at', { ascending: false });

    if (error) {
      throw new AppError(`Failed to fetch conversations: ${error.message}`, 500);
    }

    res.json({ conversations: data ?? [] });
  } catch (err) {
    next(err);
  }
});

// POST /api/conversations — create a new chat thread
conversationsRouter.post('/', async (req: AuthenticatedRequest, res: Response, next) => {
  try {
    const parsed = createConversationSchema.safeParse(req.body ?? {});
    if (!parsed.success) {
      throw new AppError('Invalid conversation payload.', 400);
    }

    const supabase = getSupabaseAdmin();
    const { data, error } = await supabase
      .from('conversations')
      .insert({
        user_id: req.user!.id,
        title: parsed.data.title ?? 'New conversation',
        document_id: parsed.data.documentId ?? null,
      })
      .select('*')
      .single();

    if (error) {
      throw new AppError(`Failed to create conversation: ${error.message}`, 500);
    }

    res.status(201).json({ conversation: data });
  } catch (err) {
    next(err);
  }
});

// GET /api/conversations/:id/messages — load messages in a conversation
conversationsRouter.get(
  '/:id/messages',
  async (req: AuthenticatedRequest, res: Response, next) => {
    try {
      const supabase = getSupabaseAdmin();
      const conversationId = req.params.id;
      const userId = req.user!.id;

      const { data: convo, error: convoError } = await supabase
        .from('conversations')
        .select('id')
        .eq('id', conversationId)
        .eq('user_id', userId)
        .single();

      if (convoError || !convo) {
        throw new AppError('Conversation not found.', 404);
      }

      const { data, error } = await supabase
        .from('messages')
        .select('*')
        .eq('conversation_id', conversationId)
        .eq('user_id', userId)
        .order('created_at', { ascending: true });

      if (error) {
        throw new AppError(`Failed to fetch messages: ${error.message}`, 500);
      }

      res.json({ messages: data ?? [] });
    } catch (err) {
      next(err);
    }
  },
);

// DELETE /api/conversations/:id — remove conversation & cascaded messages
conversationsRouter.delete(
  '/:id',
  async (req: AuthenticatedRequest, res: Response, next) => {
    try {
      const supabase = getSupabaseAdmin();
      const { error } = await supabase
        .from('conversations')
        .delete()
        .eq('id', req.params.id)
        .eq('user_id', req.user!.id);

      if (error) {
        throw new AppError(`Failed to delete conversation: ${error.message}`, 500);
      }

      res.json({ deleted: true, id: req.params.id });
    } catch (err) {
      next(err);
    }
  },
);

import crypto from 'node:crypto';
import { Router, type Response } from 'express';
import multer from 'multer';
import { env } from '../config/env.js';
import { requireAuth } from '../middleware/auth.js';
import { AppError } from '../middleware/errorHandler.js';
import { chunkPages } from '../services/chunker.js';
import { generateEmbeddings } from '../services/embeddings.js';
import { extractPagesFromPdf } from '../services/pdf.js';
import { getSupabaseAdmin } from '../services/supabase.js';
import type { AuthenticatedRequest } from '../types/index.js';

export const documentsRouter = Router();

const upload = multer({
  storage: multer.memoryStorage(),
  limits: {
    fileSize: env.MAX_PDF_SIZE_MB * 1024 * 1024,
  },
  fileFilter: (_req, file, cb) => {
    if (
      file.mimetype === 'application/pdf' ||
      file.originalname.toLowerCase().endsWith('.pdf')
    ) {
      cb(null, true);
    } else {
      cb(new Error('Only PDF files are supported.'));
    }
  },
});

documentsRouter.use(requireAuth);

// GET /api/documents — list authenticated user's uploaded PDFs
documentsRouter.get('/', async (req: AuthenticatedRequest, res: Response, next) => {
  try {
    const supabase = getSupabaseAdmin();
    const { data, error } = await supabase
      .from('documents')
      .select('*')
      .eq('user_id', req.user!.id)
      .order('created_at', { ascending: false });

    if (error) {
      throw new AppError(`Failed to fetch documents: ${error.message}`, 500);
    }

    res.json({ documents: data ?? [] });
  } catch (err) {
    next(err);
  }
});

/**
 * POST /api/documents — upload PDF, extract text per page, chunk, embed, and store in pgvector.
 * Note: Indexing runs synchronously inside this request for simplicity on showcase-sized PDFs.
 * For large enterprise PDFs in production, offload steps 3–6 to a background queue (e.g., BullMQ/Redis).
 */
documentsRouter.post(
  '/',
  upload.single('file'),
  async (req: AuthenticatedRequest, res: Response, next) => {
    const userId = req.user!.id;
    const file = req.file;

    if (!file) {
      next(new AppError('Please attach a PDF file using the "file" field.', 400));
      return;
    }

    const supabase = getSupabaseAdmin();
    const docId = crypto.randomUUID();
    const safeName = file.originalname.replace(/[^a-zA-Z0-9._-]/g, '_');
    const storagePath = `${userId}/${docId}-${safeName}`;
    const title = file.originalname.replace(/\.pdf$/i, '');

    try {
      // 1. Upload raw PDF to private Supabase Storage bucket
      const { error: uploadError } = await supabase.storage
        .from(env.SUPABASE_STORAGE_BUCKET)
        .upload(storagePath, file.buffer, {
          contentType: 'application/pdf',
          upsert: false,
        });

      if (uploadError) {
        throw new AppError(`Storage upload failed: ${uploadError.message}`, 500);
      }

      // 2. Insert initial document row with status = 'processing'
      const { error: insertError } = await supabase.from('documents').insert({
        id: docId,
        user_id: userId,
        title,
        file_name: file.originalname,
        storage_path: storagePath,
        file_size_bytes: file.size,
        status: 'processing',
      });

      if (insertError) {
        throw new AppError(`Database insert failed: ${insertError.message}`, 500);
      }

      // 3. Extract text page-by-page and create overlapping chunks
      const pages = await extractPagesFromPdf(file.buffer);
      if (pages.length === 0) {
        await supabase
          .from('documents')
          .update({
            status: 'failed',
            error_message: 'No selectable text found in this PDF.',
          })
          .eq('id', docId);

        throw new AppError(
          'No selectable text could be extracted from this PDF (scanned image PDFs are not supported yet).',
          422,
        );
      }

      const chunks = chunkPages(pages, {
        chunkSize: env.CHUNK_SIZE,
        chunkOverlap: env.CHUNK_OVERLAP,
      });

      // 4. Generate 384-dim embeddings via Hugging Face Inference API
      const embeddings = await generateEmbeddings(chunks.map((c) => c.content));

      // 5. Persist chunks + embeddings into Postgres (pgvector)
      const chunkRows = chunks.map((chunk, idx) => ({
        document_id: docId,
        user_id: userId,
        page_number: chunk.pageNumber,
        chunk_index: chunk.chunkIndex,
        content: chunk.content,
        embedding: embeddings[idx],
      }));

      const { error: chunkInsertError } = await supabase
        .from('document_chunks')
        .insert(chunkRows);

      if (chunkInsertError) {
        throw new AppError(
          `Failed to store document chunks: ${chunkInsertError.message}`,
          500,
        );
      }

      // 6. Mark document ready
      const { data: updatedDoc, error: updateError } = await supabase
        .from('documents')
        .update({
          status: 'ready',
          page_count: pages.length,
          chunk_count: chunks.length,
          error_message: null,
        })
        .eq('id', docId)
        .select('*')
        .single();

      if (updateError) {
        throw new AppError(`Failed to finalize document: ${updateError.message}`, 500);
      }

      res.status(201).json({ document: updatedDoc });
    } catch (err) {
      // Mark document failed if it was already inserted
      await supabase
        .from('documents')
        .update({
          status: 'failed',
          error_message: err instanceof Error ? err.message : 'Processing failed',
        })
        .eq('id', docId)
        .eq('user_id', userId);

      next(err);
    }
  },
);

// GET /api/documents/:id/url — generate a short-lived signed URL for inline PDF preview
documentsRouter.get('/:id/url', async (req: AuthenticatedRequest, res: Response, next) => {
  try {
    const supabase = getSupabaseAdmin();
    const userId = req.user!.id;
    const documentId = req.params.id;

    const { data: doc, error: fetchError } = await supabase
      .from('documents')
      .select('id, title, file_name, storage_path')
      .eq('id', documentId)
      .eq('user_id', userId)
      .single();

    if (fetchError || !doc) {
      throw new AppError('Document not found.', 404);
    }

    const { data: signed, error: signError } = await supabase.storage
      .from(env.SUPABASE_STORAGE_BUCKET)
      .createSignedUrl(doc.storage_path, 3600);

    if (signError || !signed?.signedUrl) {
      throw new AppError(
        `Failed to create signed URL: ${signError?.message ?? 'unknown error'}`,
        500,
      );
    }

    res.json({
      id: doc.id,
      title: doc.title,
      fileName: doc.file_name,
      url: signed.signedUrl,
      expiresInSeconds: 3600,
    });
  } catch (err) {
    next(err);
  }
});

// DELETE /api/documents/:id — delete DB record (cascades chunks) + Storage object
documentsRouter.delete('/:id', async (req: AuthenticatedRequest, res: Response, next) => {
  try {
    const supabase = getSupabaseAdmin();
    const userId = req.user!.id;
    const documentId = req.params.id;

    const { data: doc, error: fetchError } = await supabase
      .from('documents')
      .select('id, storage_path')
      .eq('id', documentId)
      .eq('user_id', userId)
      .single();

    if (fetchError || !doc) {
      throw new AppError('Document not found.', 404);
    }

    await supabase.storage
      .from(env.SUPABASE_STORAGE_BUCKET)
      .remove([doc.storage_path]);

    const { error: deleteError } = await supabase
      .from('documents')
      .delete()
      .eq('id', documentId)
      .eq('user_id', userId);

    if (deleteError) {
      throw new AppError(`Failed to delete document: ${deleteError.message}`, 500);
    }

    res.json({ deleted: true, id: documentId });
  } catch (err) {
    next(err);
  }
});

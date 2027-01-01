import { Router } from 'express';
import { env } from '../config/env.js';

export const healthRouter = Router();

healthRouter.get('/', (_req, res) => {
  res.json({
    status: 'ok',
    service: 'docuchat-rag-server',
    version: '2.0.0',
    model: env.GROQ_MODEL,
    embeddingProvider: env.EMBEDDING_PROVIDER,
    embeddingModel:
      env.EMBEDDING_PROVIDER === 'gemini'
        ? env.GEMINI_EMBEDDING_MODEL
        : env.HF_EMBEDDING_MODEL,
    timestamp: new Date().toISOString(),
  });
});

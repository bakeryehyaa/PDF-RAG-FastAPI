import cors from 'cors';
import express from 'express';
import helmet from 'helmet';
import { env } from './config/env.js';
import { errorHandler } from './middleware/errorHandler.js';
import { createRateLimiter } from './middleware/rateLimit.js';
import { chatRouter } from './routes/chat.js';
import { conversationsRouter } from './routes/conversations.js';
import { documentsRouter } from './routes/documents.js';
import { healthRouter } from './routes/health.js';

export function createApp(): express.Express {
  const app = express();

  // Trust first proxy (e.g., Render/Railway) so req.ip reflects the real client IP
  app.set('trust proxy', 1);

  const apiLimiter = createRateLimiter({
    windowMs: 60_000,
    max: 120,
    message: 'Too many API requests. Please try again in a minute.',
  });

  const chatLimiter = createRateLimiter({
    windowMs: 60_000,
    max: 20,
    message: 'Chat rate limit reached (20 messages/minute). Please wait a moment.',
  });

  const uploadLimiter = createRateLimiter({
    windowMs: 60 * 60_000,
    max: 10,
    message: 'Upload rate limit reached (10 PDFs/hour). Please try again later.',
    skip: (req) => req.method !== 'POST',
  });

  const allowedOrigins = env.CLIENT_ORIGIN.split(',')
    .map((o) => o.trim())
    .filter(Boolean);

  const isLocalDevOrigin = (origin: string): boolean =>
    /^https?:\/\/(localhost|127\.0\.0\.1|10\.\d+\.\d+\.\d+|192\.168\.\d+\.\d+|172\.(1[6-9]|2\d|3[01])\.\d+\.\d+)(:\d+)?$/.test(
      origin,
    );

  app.use(helmet());
  app.use(
    cors({
      origin: (origin, callback) => {
        if (
          !origin ||
          allowedOrigins.includes(origin) ||
          (env.NODE_ENV === 'development' && isLocalDevOrigin(origin))
        ) {
          callback(null, true);
          return;
        }
        callback(new Error(`Origin ${origin} is not allowed by CORS.`));
      },
      credentials: true,
    }),
  );
  app.use(express.json({ limit: '1mb' }));

  app.use('/api/health', healthRouter);
  app.use('/api', apiLimiter);
  app.use('/api/documents', uploadLimiter, documentsRouter);
  app.use('/api/conversations', conversationsRouter);
  app.use('/api/chat', chatLimiter, chatRouter);

  app.use((_req, res) => {
    res.status(404).json({ error: 'Endpoint not found.' });
  });

  app.use(errorHandler);

  return app;
}

import type { NextFunction, Request, Response } from 'express';

export class AppError extends Error {
  public readonly statusCode: number;

  constructor(message: string, statusCode = 500) {
    super(message);
    this.statusCode = statusCode;
    this.name = 'AppError';
  }
}

export function errorHandler(
  err: unknown,
  _req: Request,
  res: Response,
  _next: NextFunction,
): void {
  if (err instanceof AppError) {
    res.status(err.statusCode).json({ error: err.message });
    return;
  }

  if (err instanceof Error && err.message.includes('Only PDF files')) {
    res.status(400).json({ error: err.message });
    return;
  }

  const message =
    err instanceof Error ? err.message : 'An unexpected error occurred.';

  console.error('[Server Error]', err);
  res.status(500).json({ error: message });
}

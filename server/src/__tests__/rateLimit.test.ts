import express from 'express';
import request from 'supertest';
import { describe, expect, it } from 'vitest';
import { createRateLimiter } from '../middleware/rateLimit.js';

function buildLimitedApp(max = 2, skip?: (req: express.Request) => boolean) {
  const app = express();
  app.use(
    '/test',
    createRateLimiter({
      windowMs: 60_000,
      max,
      message: 'Rate limit exceeded.',
      skip,
    }),
  );
  app.get('/test', (_req, res) => res.json({ ok: true }));
  app.post('/test', (_req, res) => res.json({ ok: true }));
  return app;
}

describe('createRateLimiter middleware', () => {
  it('allows requests under the limit and sets X-RateLimit headers', async () => {
    const app = buildLimitedApp(3);

    const first = await request(app).get('/test');
    expect(first.status).toBe(200);
    expect(first.headers['x-ratelimit-limit']).toBe('3');
    expect(first.headers['x-ratelimit-remaining']).toBe('2');

    const second = await request(app).get('/test');
    expect(second.status).toBe(200);
    expect(second.headers['x-ratelimit-remaining']).toBe('1');
  });

  it('returns 429 with Retry-After header once limit is exceeded', async () => {
    const app = buildLimitedApp(2);

    await request(app).get('/test');
    await request(app).get('/test');

    const blocked = await request(app).get('/test');
    expect(blocked.status).toBe(429);
    expect(blocked.headers['x-ratelimit-remaining']).toBe('0');
    expect(Number(blocked.headers['retry-after'])).toBeGreaterThanOrEqual(1);
    expect(blocked.body.error).toBe('Rate limit exceeded.');
  });

  it('respects skip predicate for non-limited HTTP methods', async () => {
    const app = buildLimitedApp(1, (req) => req.method !== 'POST');

    // GET requests should never be throttled
    for (let i = 0; i < 4; i += 1) {
      const res = await request(app).get('/test');
      expect(res.status).toBe(200);
    }

    // POST requests remain strictly limited
    const post1 = await request(app).post('/test');
    const post2 = await request(app).post('/test');
    expect(post1.status).toBe(200);
    expect(post2.status).toBe(429);
  });
});

import request from 'supertest';
import { describe, expect, it } from 'vitest';
import { createApp } from '../app.js';

const app = createApp();

describe('Express API', () => {
  it('GET /api/health returns 200 and service metadata', async () => {
    const res = await request(app).get('/api/health');

    expect(res.status).toBe(200);
    expect(res.body.status).toBe('ok');
    expect(res.body.service).toBe('docuchat-rag-server');
    expect(res.body.version).toBe('2.0.0');
  });

  it('returns 404 for unknown endpoints', async () => {
    const res = await request(app).get('/api/does-not-exist');

    expect(res.status).toBe(404);
    expect(res.body.error).toBe('Endpoint not found.');
  });

  it('rejects unauthenticated requests to protected routes with 401', async () => {
    const [docsRes, convosRes, chatRes] = await Promise.all([
      request(app).get('/api/documents'),
      request(app).get('/api/conversations'),
      request(app).post('/api/chat').send({ question: 'Hello?' }),
    ]);

    expect(docsRes.status).toBe(401);
    expect(convosRes.status).toBe(401);
    expect(chatRes.status).toBe(401);
  });

  it('rejects malformed Authorization headers with 401', async () => {
    const res = await request(app)
      .get('/api/documents')
      .set('Authorization', 'Basic abc123');

    expect(res.status).toBe(401);
    expect(res.body.error).toContain('Authorization');
  });
});

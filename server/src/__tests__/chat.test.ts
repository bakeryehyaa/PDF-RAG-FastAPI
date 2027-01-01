import request from 'supertest';
import { beforeEach, describe, expect, it, vi } from 'vitest';

const mockGetUser = vi.fn();
const mockRpc = vi.fn();
const mockFrom = vi.fn();

vi.mock('../services/supabase.js', () => ({
  getSupabaseAdmin: () => ({
    auth: { getUser: mockGetUser },
    rpc: mockRpc,
    from: mockFrom,
  }),
}));

vi.mock('../services/embeddings.js', () => ({
  generateQueryEmbedding: vi.fn(async () => [0.1, 0.2, 0.3]),
  generateEmbeddings: vi.fn(async () => [[0.1, 0.2, 0.3]]),
}));

vi.mock('../services/llm.js', () => ({
  streamAnswer: async function* () {
    yield 'Hello ';
    yield 'world (Page 2).';
  },
}));

const { createApp } = await import('../app.js');

const TEST_CONVO_ID = '11111111-1111-4111-8111-111111111111';
const TEST_DOC_ID = '22222222-2222-4222-8222-222222222222';
const TEST_MSG_ID = '33333333-3333-4333-8333-333333333333';

function mockSupabaseTables() {
  mockFrom.mockImplementation((table: string) => {
    if (table === 'conversations') {
      return {
        insert: () => ({
          select: () => ({
            single: async () => ({ data: { id: TEST_CONVO_ID }, error: null }),
          }),
        }),
        select: () => ({
          eq: () => ({
            eq: () => ({
              single: async () => ({ data: { id: TEST_CONVO_ID }, error: null }),
            }),
          }),
        }),
        update: () => ({
          eq: () => ({
            eq: async () => ({ error: null }),
          }),
        }),
      };
    }

    if (table === 'messages') {
      return {
        select: () => ({
          eq: () => ({
            eq: () => ({
              order: () => ({
                limit: async () => ({ data: [], error: null }),
              }),
            }),
          }),
        }),
        insert: () => ({
          select: () => ({
            single: async () => ({
              data: { id: TEST_MSG_ID, created_at: '2027-01-01T00:00:00Z' },
              error: null,
            }),
          }),
          then: (resolve: (val: unknown) => unknown) =>
            resolve({ error: null }),
        }),
      };
    }

    throw new Error(`Unexpected table mock request: ${table}`);
  });
}

describe('POST /api/chat (mocked RAG pipeline)', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mockGetUser.mockResolvedValue({
      data: { user: { id: 'user-1', email: 'test@example.com' } },
      error: null,
    });
    mockSupabaseTables();
  });

  it('returns 400 when question is empty', async () => {
    const app = createApp();
    const res = await request(app)
      .post('/api/chat')
      .set('Authorization', 'Bearer valid-token')
      .send({ question: '   ' });

    expect(res.status).toBe(400);
    expect(res.body.error).toContain('Question cannot be empty');
  });

  it('streams meta, token, and done SSE events in hybrid mode', async () => {
    mockRpc.mockResolvedValueOnce({
      data: [
        {
          id: 'chunk-1',
          document_id: TEST_DOC_ID,
          document_title: 'Sample Report',
          page_number: 2,
          chunk_index: 0,
          content: 'Deadline is October 15 for Phase 2.',
          similarity: 0.8732,
          match_source: 'both',
        },
      ],
      error: null,
    });

    const app = createApp();
    const res = await request(app)
      .post('/api/chat')
      .set('Authorization', 'Bearer valid-token')
      .send({ question: 'When is the deadline?', searchMode: 'hybrid' });

    expect(res.status).toBe(200);
    expect(res.headers['content-type']).toContain('text/event-stream');
    expect(mockRpc).toHaveBeenCalledWith(
      'match_document_chunks_hybrid',
      expect.objectContaining({
        query_text: 'When is the deadline?',
        match_user_id: 'user-1',
      }),
    );

    expect(res.text).toContain('event: meta');
    expect(res.text).toContain('"searchMode":"hybrid"');
    expect(res.text).toContain('"matchSource":"both"');
    expect(res.text).toContain('event: token');
    expect(res.text).toContain('Hello ');
    expect(res.text).toContain('event: done');
  });

  it('falls back to semantic search when hybrid RPC is missing', async () => {
    mockRpc
      .mockResolvedValueOnce({
        data: null,
        error: {
          message:
            'Could not find the function public.match_document_chunks_hybrid',
        },
      })
      .mockResolvedValueOnce({
        data: [
          {
            id: 'chunk-2',
            document_id: TEST_DOC_ID,
            document_title: 'Fallback Doc',
            page_number: 1,
            chunk_index: 0,
            content: 'Semantic fallback chunk.',
            similarity: 0.72,
          },
        ],
        error: null,
      });

    const app = createApp();
    const res = await request(app)
      .post('/api/chat')
      .set('Authorization', 'Bearer valid-token')
      .send({ question: 'Test fallback', searchMode: 'hybrid' });

    expect(res.status).toBe(200);
    expect(mockRpc).toHaveBeenCalledTimes(2);
    expect(mockRpc).toHaveBeenNthCalledWith(
      2,
      'match_document_chunks',
      expect.objectContaining({ match_user_id: 'user-1' }),
    );
    expect(res.text).toContain('"searchMode":"semantic"');
  });
});

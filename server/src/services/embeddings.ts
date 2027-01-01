import { env } from '../config/env.js';

const HF_BATCH_SIZE = 16;
const GEMINI_BATCH_SIZE = 50;

/**
 * L2-normalizes a vector so truncated Matryoshka embeddings (e.g., 384-dim
 * from gemini-embedding-001) have unit length for accurate cosine search.
 */
function l2Normalize(vector: number[]): number[] {
  const norm = Math.sqrt(vector.reduce((sum, v) => sum + v * v, 0));
  if (norm === 0) return vector;
  return vector.map((v) => v / norm);
}

// ---------------------------------------------------------------------------
// Google Gemini Embeddings (default — free tier, no credit card, 384-dim)
// ---------------------------------------------------------------------------
async function fetchGeminiBatch(
  texts: string[],
  taskType: 'RETRIEVAL_DOCUMENT' | 'RETRIEVAL_QUERY',
): Promise<number[][]> {
  if (!env.GEMINI_API_KEY) {
    throw new Error(
      'Missing GEMINI_API_KEY environment variable. Get a free key at https://aistudio.google.com/apikey',
    );
  }

  const modelName = env.GEMINI_EMBEDDING_MODEL.replace(/^models\//, '');
  const endpoint = `https://generativelanguage.googleapis.com/v1beta/models/${modelName}:batchEmbedContents`;

  const response = await fetch(endpoint, {
    method: 'POST',
    headers: {
      'x-goog-api-key': env.GEMINI_API_KEY,
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({
      requests: texts.map((text) => ({
        model: `models/${modelName}`,
        content: { parts: [{ text }] },
        taskType,
        outputDimensionality: env.EMBEDDING_DIM,
      })),
    }),
  });

  if (!response.ok) {
    const details = await response.text();
    throw new Error(`Gemini Embedding API error (${response.status}): ${details}`);
  }

  const data = (await response.json()) as {
    embeddings?: Array<{ values?: number[] }>;
  };

  if (!Array.isArray(data.embeddings) || data.embeddings.length !== texts.length) {
    throw new Error('Unexpected response format from Gemini Embedding API.');
  }

  return data.embeddings.map((item) => {
    if (!Array.isArray(item.values)) {
      throw new Error('Missing embedding vector in Gemini API response.');
    }
    return l2Normalize(item.values);
  });
}

// ---------------------------------------------------------------------------
// Hugging Face Inference API (optional fallback)
// ---------------------------------------------------------------------------
function meanPool(matrix: number[][]): number[] {
  const rows = matrix.length;
  const cols = matrix[0]?.length ?? 0;
  const pooled = new Array<number>(cols).fill(0);

  for (const row of matrix) {
    for (let i = 0; i < cols; i += 1) {
      pooled[i] += row[i];
    }
  }

  return pooled.map((v) => v / rows);
}

function normalizeHfEmbedding(raw: unknown): number[] {
  if (Array.isArray(raw) && typeof raw[0] === 'number') {
    return raw as number[];
  }
  if (Array.isArray(raw) && Array.isArray(raw[0]) && typeof raw[0][0] === 'number') {
    return meanPool(raw as number[][]);
  }
  throw new Error('Unexpected embedding shape returned from Hugging Face API.');
}

async function fetchHfBatch(texts: string[]): Promise<number[][]> {
  if (!env.HF_API_TOKEN) {
    throw new Error('Missing HF_API_TOKEN environment variable for embeddings.');
  }

  const endpoint = `https://router.huggingface.co/hf-inference/models/${env.HF_EMBEDDING_MODEL}/pipeline/feature-extraction`;

  const response = await fetch(endpoint, {
    method: 'POST',
    headers: {
      Authorization: `Bearer ${env.HF_API_TOKEN}`,
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({
      inputs: texts,
      options: { wait_for_model: true },
    }),
  });

  if (!response.ok) {
    const details = await response.text();
    throw new Error(`Embedding API error (${response.status}): ${details}`);
  }

  const data: unknown = await response.json();

  if (texts.length === 1) {
    return [normalizeHfEmbedding(data)];
  }

  if (!Array.isArray(data)) {
    throw new Error('Expected an array of embeddings from Hugging Face API.');
  }

  return data.map((item) => normalizeHfEmbedding(item));
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------
export async function generateEmbeddings(texts: string[]): Promise<number[][]> {
  if (texts.length === 0) return [];

  const allEmbeddings: number[][] = [];
  const batchSize =
    env.EMBEDDING_PROVIDER === 'gemini' ? GEMINI_BATCH_SIZE : HF_BATCH_SIZE;

  for (let i = 0; i < texts.length; i += batchSize) {
    const batch = texts.slice(i, i + batchSize);
    const embeddings =
      env.EMBEDDING_PROVIDER === 'gemini'
        ? await fetchGeminiBatch(batch, 'RETRIEVAL_DOCUMENT')
        : await fetchHfBatch(batch);
    allEmbeddings.push(...embeddings);
  }

  return allEmbeddings;
}

export async function generateQueryEmbedding(query: string): Promise<number[]> {
  if (env.EMBEDDING_PROVIDER === 'gemini') {
    const [embedding] = await fetchGeminiBatch([query], 'RETRIEVAL_QUERY');
    return embedding;
  }

  const [embedding] = await fetchHfBatch([query]);
  return embedding;
}

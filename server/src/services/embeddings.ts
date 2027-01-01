import { env } from '../config/env.js';

const BATCH_SIZE = 16;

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

function normalizeEmbedding(raw: unknown): number[] {
  if (Array.isArray(raw) && typeof raw[0] === 'number') {
    return raw as number[];
  }
  if (Array.isArray(raw) && Array.isArray(raw[0]) && typeof raw[0][0] === 'number') {
    return meanPool(raw as number[][]);
  }
  throw new Error('Unexpected embedding shape returned from Hugging Face API.');
}

async function fetchBatchEmbeddings(texts: string[]): Promise<number[][]> {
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
    return [normalizeEmbedding(data)];
  }

  if (!Array.isArray(data)) {
    throw new Error('Expected an array of embeddings from Hugging Face API.');
  }

  return data.map((item) => normalizeEmbedding(item));
}

export async function generateEmbeddings(texts: string[]): Promise<number[][]> {
  if (texts.length === 0) return [];

  const allEmbeddings: number[][] = [];
  for (let i = 0; i < texts.length; i += BATCH_SIZE) {
    const batch = texts.slice(i, i + BATCH_SIZE);
    const embeddings = await fetchBatchEmbeddings(batch);
    allEmbeddings.push(...embeddings);
  }

  return allEmbeddings;
}

export async function generateQueryEmbedding(query: string): Promise<number[]> {
  const [embedding] = await generateEmbeddings([query]);
  return embedding;
}

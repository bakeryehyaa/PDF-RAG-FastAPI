import dotenv from 'dotenv';
import { z } from 'zod';

dotenv.config();

const envSchema = z.object({
  PORT: z.coerce.number().int().positive().default(4000),
  NODE_ENV: z.enum(['development', 'production', 'test']).default('development'),
  CLIENT_ORIGIN: z.string().default('http://localhost:5173'),

  SUPABASE_URL: z.string().url().optional(),
  SUPABASE_SERVICE_ROLE_KEY: z.string().min(1).optional(),
  SUPABASE_STORAGE_BUCKET: z.string().default('pdfs'),

  GROQ_API_KEY: z.string().min(1).optional(),
  GROQ_MODEL: z.string().default('llama-3.1-8b-instant'),

  EMBEDDING_PROVIDER: z.enum(['gemini', 'hf']).default('gemini'),
  EMBEDDING_DIM: z.coerce.number().int().positive().default(384),

  GEMINI_API_KEY: z.string().min(1).optional(),
  GEMINI_EMBEDDING_MODEL: z.string().default('gemini-embedding-001'),

  HF_API_TOKEN: z.string().min(1).optional(),
  HF_EMBEDDING_MODEL: z
    .string()
    .default('sentence-transformers/all-MiniLM-L6-v2'),

  CHUNK_SIZE: z.coerce.number().int().min(100).max(4000).default(700),
  CHUNK_OVERLAP: z.coerce.number().int().min(0).max(1000).default(120),
  MAX_PDF_SIZE_MB: z.coerce.number().int().min(1).max(50).default(10),
  TOP_K_CHUNKS: z.coerce.number().int().min(1).max(15).default(5),
  SIMILARITY_THRESHOLD: z.coerce.number().min(0).max(1).default(0.2),
});

const parsed = envSchema.safeParse(process.env);

if (!parsed.success) {
  console.error('Invalid environment configuration:', parsed.error.flatten().fieldErrors);
  process.exit(1);
}

export const env = parsed.data;

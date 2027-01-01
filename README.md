# DocuChat — Full-Stack PDF RAG Chatbot (v2)

An AI-powered PDF question-answering platform built with **React**, **Node.js / Express**, **TypeScript**, **PostgreSQL (`pgvector`)** on **Supabase**, and **Groq** streaming inference.

Users sign in, upload their own PDFs, and chat with grounded, streaming AI answers backed by **page-level citations** and **per-user data isolation**.

---

## Evolution: v1 → v2

This repository started as a single-user Python prototype (**v1**, preserved under the [`v1-python-fastapi`](../../releases/tag/v1-python-fastapi) git tag and in [`legacy/`](./legacy/)).

| Layer | v1 (Prototype) | v2 (Production Architecture) |
|---|---|---|
| **Frontend** | Single static HTML page | **React + Vite + TypeScript + Tailwind CSS** |
| **Backend** | FastAPI (single `/ask` route) | **Node.js + Express + TypeScript** (modular REST + SSE streaming) |
| **Auth** | None | **Supabase Auth** (Email/Password + JWT verification middleware) |
| **Vector Store** | In-memory FAISS (lost on restart) | **PostgreSQL + `pgvector`** (HNSW index, persistent) |
| **Chunking** | `textwrap.wrap(text, 500)` (no overlap, no page tracking) | **Sentence-aware overlapping chunking** with exact page numbers |
| **File Storage** | Hardcoded `data/data.pdf` | **Per-user private Supabase Storage** bucket |
| **LLM** | Local Ollama (`llama3`) | **Groq API** (cloud-ready, ultra-fast SSE streaming) |
| **Embeddings** | Local `sentence-transformers` (high RAM) | **Hugging Face Inference API** (`all-MiniLM-L6-v2`, 384-dim) |
| **Testing** | None | **Vitest + Supertest** (unit & API tests) |

---

## Architecture

```text
React + Vite (TypeScript, Tailwind)
   │
   ├── Auth (JWT session) ──────────────────► Supabase Auth
   │
   └── REST + SSE Requests (Bearer JWT) ────► Node.js + Express API (TypeScript)
                                                 ├── Auth middleware verifies JWT
                                                 ├── PDF extraction (page-by-page)
                                                 ├── Overlapping chunker
                                                 ├── Hugging Face Embeddings (384-dim)
                                                 ├── Supabase PostgreSQL + pgvector
                                                 ├── Supabase Storage (private PDFs)
                                                 └── Groq LLM (streaming SSE tokens)
```

---

## Project Structure

```text
PDF-RAG-FastAPI/
├── client/                  # React + Vite + TypeScript + Tailwind frontend
│   └── src/
│       ├── components/      # AuthScreen, Sidebar, ChatView (citations + SSE)
│       ├── lib/             # Supabase client & typed API / SSE helpers
│       └── App.tsx
├── server/                  # Node.js + Express + TypeScript backend
│   └── src/
│       ├── config/          # Zod-validated environment configuration
│       ├── middleware/      # Supabase JWT auth & centralized error handler
│       ├── routes/          # health, documents, conversations, chat (SSE)
│       ├── services/        # pdf, chunker, embeddings, llm (Groq), supabase
│       └── __tests__/       # Vitest unit tests & Supertest API tests
├── supabase/
│   └── migrations/
│       └── 001_initial_schema.sql   # Tables, HNSW pgvector index, RPC, RLS, Storage
├── legacy/                  # Original v1 Python/FastAPI/FAISS/Ollama code
└── README.md
```

---

## Database Schema (PostgreSQL + `pgvector`)

Defined in [`supabase/migrations/001_initial_schema.sql`](./supabase/migrations/001_initial_schema.sql):
- **`documents`** — metadata, page/chunk counts, storage path, processing status (`processing | ready | failed`)
- **`document_chunks`** — chunk text, `page_number`, `chunk_index`, and `vector(384)` embedding with an **HNSW cosine similarity index**
- **`conversations`** — user chat threads optionally scoped to a single document
- **`messages`** — persisted user/assistant turns with `citations` (`jsonb`)
- **`match_document_chunks(...)`** — SQL RPC performing filtered cosine similarity search
- **Row Level Security (RLS)** enabled on all tables and private storage bucket `pdfs`

---

## API Endpoints

All routes except `/api/health` require `Authorization: Bearer <supabase_access_token>`.

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Service status, version, configured models |
| `GET` | `/api/documents` | List the authenticated user's PDFs |
| `POST` | `/api/documents` | Upload a PDF (`multipart/form-data`, field `file`), chunk, embed, and store |
| `DELETE` | `/api/documents/:id` | Delete a PDF from Storage and Postgres (cascades chunks) |
| `GET` | `/api/conversations` | List chat conversations ordered by `updated_at` |
| `POST` | `/api/conversations` | Create a new conversation |
| `GET` | `/api/conversations/:id/messages` | Load message history and citations |
| `DELETE` | `/api/conversations/:id` | Delete a conversation and its messages |
| `POST` | `/api/chat` | Retrieve top-K chunks via `pgvector` and stream answer via SSE (`meta`, `token`, `done`, `error`) |

---

## Local Setup

### 1. Create a Supabase Project
1. Create a free project at [supabase.com](https://supabase.com).
2. Open **SQL Editor**, paste [`supabase/migrations/001_initial_schema.sql`](./supabase/migrations/001_initial_schema.sql), and run it.
3. From **Project Settings → API**, copy your **Project URL**, **`anon` public key**, and **`service_role` secret key**.

### 2. Get Free API Keys
- **Groq API Key:** [console.groq.com/keys](https://console.groq.com/keys)
- **Hugging Face Token:** [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) (read permission is enough)

### 3. Configure & Run the Backend (`server/`)
```bash
cd server
cp .env.example .env
# Fill in SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY, GROQ_API_KEY, HF_API_TOKEN

npm install
npm run dev
```
The API starts at `http://localhost:4000`.

### 4. Configure & Run the Frontend (`client/`)
```bash
cd client
cp .env.example .env
# Fill in VITE_SUPABASE_URL, VITE_SUPABASE_ANON_KEY, VITE_API_URL=http://localhost:4000

npm install
npm run dev
```
Open `http://localhost:5173`.

---

## Running Tests & Typechecks

```bash
cd server
npm test          # Vitest unit & Supertest API tests
npm run typecheck # TypeScript strict check
npm run build     # Compile to dist/

cd ../client
npm run typecheck # TypeScript strict check
npm run build     # Production Vite bundle
```

---

## Deployment (Free Tier)

1. **Database / Auth / Storage:** Supabase (already hosted).
2. **Backend (`server/`):** Deploy to **Render** or **Railway** (root directory: `server`, build: `npm install && npm run build`, start: `npm start`). Set all env vars from `server/.env.example`, and set `CLIENT_ORIGIN` to your Vercel URL.
3. **Frontend (`client/`):** Deploy to **Vercel** (root directory: `client`, framework: Vite). Set `VITE_SUPABASE_URL`, `VITE_SUPABASE_ANON_KEY`, and `VITE_API_URL` to your deployed backend URL.

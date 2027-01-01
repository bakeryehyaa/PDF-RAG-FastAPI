# DocuChat — Full-Stack AI PDF RAG Platform

> Upload PDFs, ask questions in plain language, and verify every answer with **clickable page citations**, **inline PDF preview**, and **PostgreSQL hybrid search (`pgvector` + `tsvector` / RRF)**.

*(The repository keeps its original name `PDF-RAG-FastAPI` to preserve Git history from the v1 Python prototype.)*

[![Live Demo](https://img.shields.io/badge/Live%20Demo-rag--chatbot.bakeryehya.tech-18181B?logo=vercel&logoColor=white)](https://rag-chatbot.bakeryehya.tech)
[![CI](https://github.com/bakeryehyaa/PDF-RAG-FastAPI/actions/workflows/ci.yml/badge.svg)](https://github.com/bakeryehyaa/PDF-RAG-FastAPI/actions/workflows/ci.yml)
![React](https://img.shields.io/badge/React-19-20232A?logo=react&logoColor=61DAFB)
![TypeScript](https://img.shields.io/badge/TypeScript-Strict-3178C6?logo=typescript&logoColor=white)
![Node.js](https://img.shields.io/badge/Node.js-Express-339933?logo=node.js&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-pgvector%20%2B%20FTS-4169E1?logo=postgresql&logoColor=white)
![Tests](https://img.shields.io/badge/Tests-Vitest%20%2B%20Supertest-6E9F18?logo=vitest&logoColor=white)

**[Try the Live App → rag-chatbot.bakeryehya.tech](https://rag-chatbot.bakeryehya.tech)** *(click **Try demo account** on the sign-in screen to explore pre-indexed PDFs instantly, or register with your name to upload your own).*

---

## Highlights

- **Hybrid RAG Retrieval (RRF):** Combines semantic cosine search (`pgvector` HNSW index) with PostgreSQL full-text keyword search (`tsvector` + GIN index) using **Reciprocal Rank Fusion (`k = 60`)**—with a live **`Hybrid | Semantic`** toggle and match-source badges (`Vector + Keyword`, `Semantic`, `Keyword`).
- **Verifiable Citations + Inline PDF Preview:** Inline `p.X` pills inside streamed Markdown answers open a slide-in **Source Inspector** showing relevance scores, excerpts, and a **PDF View** tab backed by short-lived signed URLs that jumps straight to the cited page.
- **Fast Real-Time Streaming:** Server-Sent Events (SSE) powered by **Groq (`openai/gpt-oss-20b`)**, with a working **Stop Generating** button (`AbortController`) and conversation history persistence.
- **Multi-User Security & Rate Limiting:** **Supabase Auth** (full-name signup metadata, JWT verification middleware on every protected route, auth success toasts), **Row Level Security (RLS)** on all tables, private per-user Storage folders, and sliding-window per-IP rate limiting (`120 req/min` API, `20 msg/min` chat, `10 uploads/hr` PDFs) with `Retry-After` headers.
- **1-Click Reviewer Demo Mode:** Optional pre-seeded demo account button on the sign-in screen (enabled via `VITE_DEMO_EMAIL` / `VITE_DEMO_PASSWORD`) so recruiters can explore sample PDFs immediately without registering.
- **Polished Responsive UI:** Light & Dark themes, split-screen auth showcase, drag-and-drop PDF upload (including full-window drop overlay), date-grouped chat history, inline two-step delete confirmations, toast notifications, and full mobile support (`dvh`, safe-area insets, no iOS input zoom).
- **Tested & Maintainable:** Strict TypeScript across client and server, Zod-validated env/request schemas, centralized error handling, and **Vitest + Supertest** unit & API tests.

---

## Preview

| Auth Screen (Split Layout) | Chat + Citations + PDF Preview | Light Mode / Mobile |
| :---: | :---: | :---: |
| ![Auth Screen](./docs/screenshots/auth.png) | ![Chat and PDF Preview](./docs/screenshots/chat-pdf-preview.png) | ![Light Mode and Mobile](./docs/screenshots/mobile-light.png) |

---

## Evolution: v1 → v2

This repository started as a single-user Python prototype (**v1**, preserved under the [`v1-python-fastapi`](../../releases/tag/v1-python-fastapi) git tag and in [`legacy/`](./legacy/)). I rewrote it end-to-end into a modular full-stack TypeScript application to mirror production web & AI engineering stacks.

| Layer | v1 (Prototype) | v2 (Current) |
|---|---|---|
| **Frontend** | Single static HTML file | **React 19 + Vite + TypeScript + Tailwind CSS v4** |
| **Backend** | FastAPI (single `/ask` route) | **Node.js + Express + TypeScript** (REST + SSE streaming) |
| **Auth** | None | **Supabase Auth** (Email/Password + JWT middleware) |
| **Vector Store** | In-memory FAISS (lost on restart) | **PostgreSQL + `pgvector`** (HNSW index, persistent) |
| **Retrieval** | Basic vector top-3 | **Hybrid RRF Search** (`pgvector` + `tsvector` GIN index) |
| **Chunking** | `textwrap.wrap(text, 500)` | **Sentence-aware overlapping chunking** with page tracking |
| **Storage & Preview** | Hardcoded `data/data.pdf` | Private **Supabase Storage** + signed-URL inline PDF viewer |
| **Embeddings** | Local `sentence-transformers` | **Google Gemini `gemini-embedding-001`** (384-dim, L2-normalized; optional HF fallback) |
| **LLM** | Local Ollama (`llama3`) | **Groq API (`openai/gpt-oss-20b`)** with live SSE streaming |
| **Testing** | None | **Vitest + Supertest** (unit & API tests) |

---

## Architecture

```text
React + Vite (TypeScript, Tailwind CSS)
   │
   ├── Auth (JWT session) ─────────────────► Supabase Auth
   │
   └── REST + SSE (Bearer JWT) ────────────► Node.js + Express API (TypeScript)
                                                ├── JWT auth middleware + Zod validation
                                                ├── Page-by-page PDF extraction & overlapping chunker
                                                ├── Gemini Embeddings (384-dim, L2-normalized)
                                                ├── Supabase PostgreSQL (pgvector HNSW + FTS GIN / RRF)
                                                ├── Supabase Storage (private PDFs + signed URLs)
                                                └── Groq LLM (streaming SSE tokens)
```

---

## Project Structure

```text
PDF-RAG-FastAPI/
├── client/                              # React 19 + Vite + TypeScript + Tailwind frontend
│   └── src/
│       ├── components/
│       │   ├── AuthScreen.tsx           # Split-screen editorial login / signup with preview card
│       │   ├── ChatView.tsx             # Streaming chat, starter prompts, Hybrid/Semantic toggle
│       │   ├── MarkdownRenderer.tsx     # XSS-safe Markdown + code copy + clickable p.X pills
│       │   ├── Sidebar.tsx              # Drag-drop upload, search filter, date-grouped history
│       │   ├── SourceInspector.tsx      # Citations drawer + inline PDF Preview (#page=N)
│       │   └── Toast.tsx                # Auto-dismissing toast notification stack
│       ├── lib/                         # Supabase client, typed API/SSE helpers, date utils
│       ├── App.tsx                      # Auth lifecycle, state, theme, AbortController, DnD
│       └── index.css                    # Semantic Light/Dark CSS tokens & mobile safe areas
├── server/                              # Node.js + Express + TypeScript backend
│   └── src/
│       ├── config/env.ts                # Zod-validated environment configuration
│       ├── middleware/                  # Supabase JWT auth & centralized error handler
│       ├── routes/                      # health, documents (+ signed URL), conversations, chat
│       ├── services/                    # pdf, chunker, embeddings (Gemini/HF), llm (Groq), supabase
│       └── __tests__/                   # Vitest unit tests & Supertest API tests
├── supabase/
│   └── migrations/
│       ├── 001_initial_schema.sql       # Tables, HNSW pgvector index, RPC, RLS, Storage, grants
│       └── 002_hybrid_search.sql        # Generated tsvector, GIN index, RRF hybrid search RPC
├── legacy/                              # Original v1 Python/FastAPI/FAISS/Ollama code
└── README.md
```

---

## Database Schema (PostgreSQL + `pgvector` + FTS)

Migrations live in [`supabase/migrations/`](./supabase/migrations/):
- **`documents`** — metadata, page/chunk counts, storage path, status (`processing | ready | failed`)
- **`document_chunks`** — chunk text, `page_number`, `chunk_index`, `embedding vector(384)` (**HNSW** cosine index), and generated **`fts tsvector`** (**GIN** index)
- **`conversations`** — chat threads optionally scoped to a single document
- **`messages`** — persisted user/assistant turns with `citations` (`jsonb`)
- **`match_document_chunks(...)`** — semantic cosine similarity RPC
- **`match_document_chunks_hybrid(...)`** — **Reciprocal Rank Fusion** RPC combining vector + `websearch_to_tsquery` rankings
- **Row Level Security (RLS)** enabled across all tables and the private `pdfs` Storage bucket, plus explicit role grants

---

## API Endpoints

All endpoints except `/api/health` require `Authorization: Bearer <supabase_access_token>`.

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Service status, version, configured LLM & embedding models |
| `GET` | `/api/documents` | List the authenticated user's uploaded PDFs |
| `POST` | `/api/documents` | Upload PDF (`multipart/form-data`, field `file`), extract pages, chunk, embed, store |
| `GET` | `/api/documents/:id/url` | Generate a 1-hour signed URL for inline PDF preview |
| `DELETE` | `/api/documents/:id` | Delete PDF from Storage and Postgres (cascades chunks) |
| `GET` | `/api/conversations` | List chat conversations ordered by `updated_at` |
| `POST` | `/api/conversations` | Create a new conversation |
| `GET` | `/api/conversations/:id/messages` | Load persisted messages and citations |
| `DELETE` | `/api/conversations/:id` | Delete a conversation and its messages |
| `POST` | `/api/chat` | Retrieve chunks (`searchMode: "hybrid" \| "semantic"`) and stream SSE (`meta`, `token`, `done`, `error`) |

---

## Local Setup

### 1. Supabase Setup
1. Create a free project at [supabase.com](https://supabase.com).
2. Open **SQL Editor** and run in order:
   1. [`supabase/migrations/001_initial_schema.sql`](./supabase/migrations/001_initial_schema.sql)
   2. [`supabase/migrations/002_hybrid_search.sql`](./supabase/migrations/002_hybrid_search.sql)
3. *(Optional for easier local signup)* Disable **Confirm email** under **Authentication → Sign In / Providers → Email**.
4. From **Project Settings → API**, copy your **Project URL**, **`anon` / publishable key**, and **`service_role` / secret key**.

### 2. Free API Keys (No Credit Card Required)
- **Groq API Key:** [console.groq.com/keys](https://console.groq.com/keys)
- **Google Gemini API Key (Embeddings):** [aistudio.google.com/apikey](https://aistudio.google.com/apikey)

### 3. Configure & Run the Backend (`server/`)
```bash
cd server
cp .env.example .env
# Fill in SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY, GROQ_API_KEY, GEMINI_API_KEY

npm install
npm run dev
```
Starts on `http://localhost:4000` (health check: `GET /api/health`).

### 4. Configure & Run the Frontend (`client/`)
```bash
cd client
cp .env.example .env
# Fill in VITE_SUPABASE_URL, VITE_SUPABASE_ANON_KEY, VITE_API_URL=http://localhost:4000

npm install
npm run dev
```
Open `http://localhost:5173`.

> **Testing on your phone over Wi-Fi:** Vite runs with `host: true` and proxies `/api` to `localhost:4000`, while Express allows private LAN origins when `NODE_ENV=development`—just open the `Network: http://192.168.x.x:5173` URL printed by Vite.

### 5. Optional: 1-Click Showcase Demo Account
To let reviewers explore without creating an account:
1. Create a demo user in Supabase Auth (e.g., `demo@example.com`).
2. Sign in once and upload 1–2 sample text-based PDFs so the workspace is pre-populated.
3. Add `VITE_DEMO_EMAIL` and `VITE_DEMO_PASSWORD` to `client/.env` (or your hosting env). A **"Try demo account"** button automatically appears on the login screen.

---

## Deployment

| Layer | Platform | URL / Notes |
|---|---|---|
| **Frontend (`client/`)** | **Vercel** | [rag-chatbot.bakeryehya.tech](https://rag-chatbot.bakeryehya.tech) (custom domain, auto-deploys from `main`) |
| **Backend (`server/`)** | **Render** | `https://pdf-rag-fastapi.onrender.com` (health check: [`/api/health`](https://pdf-rag-fastapi.onrender.com/api/health)) |
| **Database / Auth / Storage** | **Supabase** | Managed PostgreSQL (`pgvector` + `tsvector`), Auth, and private `pdfs` bucket |

---

## Scaling & Production Architecture Notes

This codebase intentionally keeps infrastructure minimal for a portfolio showcase while documenting the clean upgrade path for enterprise scale:
- **Asynchronous PDF ingestion:** `POST /api/documents` currently extracts, chunks, embeds, and inserts chunks synchronously within one HTTP request (fast and simple for showcase PDFs). For large 200+ page enterprise PDFs in production, move steps 3–6 onto a background job queue (e.g., **BullMQ + Redis**) and stream status updates to the client.
- **Distributed rate limiting:** The current zero-dependency sliding-window rate limiter ([`rateLimit.ts`](./server/src/middleware/rateLimit.ts)) stores buckets in memory. Behind multiple backend replicas, swap the in-memory `Map` for a shared **Redis** store.
- **Bundle splitting:** Vite `manualChunks` splits React, Supabase, and Lucide into dedicated cached vendor chunks for faster repeat loads.

---

## Tests & Verification

```bash
cd server
npm test          # Vitest unit (chunker, rate limiter) + Supertest API & mocked /api/chat SSE tests
npm run typecheck # Strict TypeScript check
npm run build     # Compile to dist/

cd ../client
npm run typecheck # Strict TypeScript check
npm run build     # Production Vite bundle (code-split vendor chunks)
```

---

## Author

**MohamadBaker Yehya** — Software Engineering / Full-Stack & AI Systems
- Live App: [rag-chatbot.bakeryehya.tech](https://rag-chatbot.bakeryehya.tech)
- GitHub: [@bakeryehyaa](https://github.com/bakeryehyaa)

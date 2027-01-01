-- ============================================================================
-- DocuChat RAG v2 — Initial PostgreSQL + pgvector Schema (Supabase)
-- ============================================================================
-- Run this script in the Supabase SQL Editor (or via `supabase db push`).
-- Embedding dimension defaults to 384 (matches sentence-transformers/
-- all-MiniLM-L6-v2 and BAAI/bge-small-en-v1.5 on Hugging Face Inference API).
-- ============================================================================

create extension if not exists pgcrypto;
create extension if not exists vector;

-- ----------------------------------------------------------------------------
-- 1. Documents
-- ----------------------------------------------------------------------------
create table if not exists public.documents (
    id uuid primary key default gen_random_uuid(),
    user_id uuid not null references auth.users(id) on delete cascade,
    title text not null,
    file_name text not null,
    storage_path text not null,
    file_size_bytes integer not null check (file_size_bytes > 0),
    page_count integer not null default 0,
    chunk_count integer not null default 0,
    status text not null default 'processing'
        check (status in ('processing', 'ready', 'failed')),
    error_message text,
    created_at timestamptz not null default now()
);

create index if not exists idx_documents_user_id
    on public.documents(user_id, created_at desc);

-- ----------------------------------------------------------------------------
-- 2. Document Chunks (with pgvector embeddings)
-- ----------------------------------------------------------------------------
create table if not exists public.document_chunks (
    id uuid primary key default gen_random_uuid(),
    document_id uuid not null references public.documents(id) on delete cascade,
    user_id uuid not null references auth.users(id) on delete cascade,
    page_number integer not null check (page_number >= 1),
    chunk_index integer not null check (chunk_index >= 0),
    content text not null,
    embedding vector(384) not null,
    created_at timestamptz not null default now()
);

create index if not exists idx_document_chunks_document_id
    on public.document_chunks(document_id);

create index if not exists idx_document_chunks_user_id
    on public.document_chunks(user_id);

-- HNSW index for fast approximate cosine similarity search
create index if not exists idx_document_chunks_embedding_hnsw
    on public.document_chunks
    using hnsw (embedding vector_cosine_ops);

-- ----------------------------------------------------------------------------
-- 3. Conversations
-- ----------------------------------------------------------------------------
create table if not exists public.conversations (
    id uuid primary key default gen_random_uuid(),
    user_id uuid not null references auth.users(id) on delete cascade,
    document_id uuid references public.documents(id) on delete set null,
    title text not null default 'New conversation',
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now()
);

create index if not exists idx_conversations_user_id
    on public.conversations(user_id, updated_at desc);

-- ----------------------------------------------------------------------------
-- 4. Messages
-- ----------------------------------------------------------------------------
create table if not exists public.messages (
    id uuid primary key default gen_random_uuid(),
    conversation_id uuid not null references public.conversations(id) on delete cascade,
    user_id uuid not null references auth.users(id) on delete cascade,
    role text not null check (role in ('user', 'assistant')),
    content text not null,
    citations jsonb not null default '[]'::jsonb,
    created_at timestamptz not null default now()
);

create index if not exists idx_messages_conversation_id
    on public.messages(conversation_id, created_at asc);

-- ----------------------------------------------------------------------------
-- 5. Updated-at trigger for conversations
-- ----------------------------------------------------------------------------
create or replace function public.set_updated_at()
returns trigger as $$
begin
    new.updated_at = now();
    return new;
end;
$$ language plpgsql;

drop trigger if exists trg_conversations_updated_at on public.conversations;
create trigger trg_conversations_updated_at
    before update on public.conversations
    for each row execute function public.set_updated_at();

-- ----------------------------------------------------------------------------
-- 6. Vector Similarity Search RPC
-- ----------------------------------------------------------------------------
create or replace function public.match_document_chunks(
    query_embedding vector(384),
    match_user_id uuid,
    match_document_id uuid default null,
    match_count integer default 5,
    similarity_threshold double precision default 0.25
)
returns table (
    id uuid,
    document_id uuid,
    document_title text,
    page_number integer,
    chunk_index integer,
    content text,
    similarity double precision
)
language sql
stable
as $$
    select
        c.id,
        c.document_id,
        d.title as document_title,
        c.page_number,
        c.chunk_index,
        c.content,
        1 - (c.embedding <=> query_embedding) as similarity
    from public.document_chunks c
    inner join public.documents d on d.id = c.document_id
    where c.user_id = match_user_id
      and d.status = 'ready'
      and (match_document_id is null or c.document_id = match_document_id)
      and 1 - (c.embedding <=> query_embedding) >= similarity_threshold
    order by c.embedding <=> query_embedding asc
    limit match_count;
$$;

-- ----------------------------------------------------------------------------
-- 7. Row Level Security (RLS)
-- ----------------------------------------------------------------------------
alter table public.documents enable row level security;
alter table public.document_chunks enable row level security;
alter table public.conversations enable row level security;
alter table public.messages enable row level security;

-- Documents
create policy "Users can view their own documents"
    on public.documents for select
    using (auth.uid() = user_id);

create policy "Users can insert their own documents"
    on public.documents for insert
    with check (auth.uid() = user_id);

create policy "Users can update their own documents"
    on public.documents for update
    using (auth.uid() = user_id);

create policy "Users can delete their own documents"
    on public.documents for delete
    using (auth.uid() = user_id);

-- Document Chunks
create policy "Users can view their own chunks"
    on public.document_chunks for select
    using (auth.uid() = user_id);

create policy "Users can insert their own chunks"
    on public.document_chunks for insert
    with check (auth.uid() = user_id);

create policy "Users can delete their own chunks"
    on public.document_chunks for delete
    using (auth.uid() = user_id);

-- Conversations
create policy "Users can view their own conversations"
    on public.conversations for select
    using (auth.uid() = user_id);

create policy "Users can insert their own conversations"
    on public.conversations for insert
    with check (auth.uid() = user_id);

create policy "Users can update their own conversations"
    on public.conversations for update
    using (auth.uid() = user_id);

create policy "Users can delete their own conversations"
    on public.conversations for delete
    using (auth.uid() = user_id);

-- Messages
create policy "Users can view their own messages"
    on public.messages for select
    using (auth.uid() = user_id);

create policy "Users can insert their own messages"
    on public.messages for insert
    with check (auth.uid() = user_id);

create policy "Users can delete their own messages"
    on public.messages for delete
    using (auth.uid() = user_id);

-- ----------------------------------------------------------------------------
-- 8. Private Storage Bucket for PDFs
-- ----------------------------------------------------------------------------
insert into storage.buckets (id, name, public)
values ('pdfs', 'pdfs', false)
on conflict (id) do nothing;

create policy "Users can upload PDFs to their own folder"
    on storage.objects for insert
    to authenticated
    with check (
        bucket_id = 'pdfs'
        and (storage.foldername(name))[1] = auth.uid()::text
    );

create policy "Users can read their own PDFs"
    on storage.objects for select
    to authenticated
    using (
        bucket_id = 'pdfs'
        and (storage.foldername(name))[1] = auth.uid()::text
    );

create policy "Users can delete their own PDFs"
    on storage.objects for delete
    to authenticated
    using (
        bucket_id = 'pdfs'
        and (storage.foldername(name))[1] = auth.uid()::text
    );

-- ----------------------------------------------------------------------------
-- 9. Explicit Role Grants (ensures service_role & authenticated access)
-- ----------------------------------------------------------------------------
grant usage on schema public to authenticated, service_role;

grant all on table public.documents to service_role;
grant all on table public.document_chunks to service_role;
grant all on table public.conversations to service_role;
grant all on table public.messages to service_role;

grant select, insert, update, delete on table public.documents to authenticated;
grant select, insert, delete on table public.document_chunks to authenticated;
grant select, insert, update, delete on table public.conversations to authenticated;
grant select, insert, delete on table public.messages to authenticated;

grant execute on function public.match_document_chunks(
    vector(384), uuid, uuid, integer, double precision
) to authenticated, service_role;

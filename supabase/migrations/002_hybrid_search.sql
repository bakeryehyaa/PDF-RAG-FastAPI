-- ============================================================================
-- DocuChat RAG v2 — Hybrid Search Migration (pgvector + PostgreSQL FTS / RRF)
-- ============================================================================
-- Combines dense semantic vector search (HNSW cosine) with sparse keyword
-- full-text search (tsvector + GIN) using Reciprocal Rank Fusion (RRF).
-- Safe to run on top of 001_initial_schema.sql.
-- ============================================================================

-- 1. Generated tsvector column for English full-text search
alter table public.document_chunks
    add column if not exists fts tsvector
    generated always as (to_tsvector('english', content)) stored;

-- 2. GIN index for fast inverted keyword lookup
create index if not exists idx_document_chunks_fts
    on public.document_chunks using gin (fts);

-- 3. Hybrid Search RPC using Reciprocal Rank Fusion (RRF)
create or replace function public.match_document_chunks_hybrid(
    query_text text,
    query_embedding vector(384),
    match_user_id uuid,
    match_document_id uuid default null,
    match_count integer default 5,
    rrf_k integer default 60
)
returns table (
    id uuid,
    document_id uuid,
    document_title text,
    page_number integer,
    chunk_index integer,
    content text,
    similarity double precision,
    keyword_score double precision,
    rrf_score double precision,
    match_source text
)
language sql
stable
as $$
    with parsed_query as (
        select websearch_to_tsquery('english', coalesce(query_text, '')) as tsq
    ),
    vector_candidates as (
        select
            c.id,
            row_number() over (order by c.embedding <=> query_embedding asc) as rank_ix
        from public.document_chunks c
        inner join public.documents d on d.id = c.document_id
        where c.user_id = match_user_id
          and d.status = 'ready'
          and (match_document_id is null or c.document_id = match_document_id)
        order by c.embedding <=> query_embedding asc
        limit greatest(match_count * 4, 20)
    ),
    keyword_candidates as (
        select
            c.id,
            ts_rank_cd(c.fts, pq.tsq)::double precision as kw_rank,
            row_number() over (order by ts_rank_cd(c.fts, pq.tsq) desc) as rank_ix
        from public.document_chunks c
        inner join public.documents d on d.id = c.document_id
        cross join parsed_query pq
        where c.user_id = match_user_id
          and d.status = 'ready'
          and (match_document_id is null or c.document_id = match_document_id)
          and pq.tsq <> ''::tsquery
          and c.fts @@ pq.tsq
        order by ts_rank_cd(c.fts, pq.tsq) desc
        limit greatest(match_count * 4, 20)
    ),
    fused as (
        select
            coalesce(v.id, k.id) as id,
            coalesce(k.kw_rank, 0.0) as keyword_score,
            (
                coalesce(1.0 / (rrf_k + v.rank_ix), 0.0) +
                coalesce(1.0 / (rrf_k + k.rank_ix), 0.0)
            )::double precision as rrf_score,
            case
                when v.id is not null and k.id is not null then 'both'
                when v.id is not null then 'semantic'
                else 'keyword'
            end as match_source
        from vector_candidates v
        full outer join keyword_candidates k on k.id = v.id
    )
    select
        c.id,
        c.document_id,
        d.title as document_title,
        c.page_number,
        c.chunk_index,
        c.content,
        (1 - (c.embedding <=> query_embedding))::double precision as similarity,
        f.keyword_score,
        f.rrf_score,
        f.match_source
    from fused f
    inner join public.document_chunks c on c.id = f.id
    inner join public.documents d on d.id = c.document_id
    order by f.rrf_score desc
    limit match_count;
$$;

-- 4. Explicit role grants
grant execute on function public.match_document_chunks_hybrid(
    text, vector(384), uuid, uuid, integer, integer
) to authenticated, service_role;

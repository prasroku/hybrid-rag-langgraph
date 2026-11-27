create extension if not exists vector;

create table if not exists documents (
    id uuid primary key default gen_random_uuid(),
    name text not null,
    storage_bucket text not null,
    storage_path text not null,
    created_at timestamptz not null default now()
);

create table if not exists chunks (
    id uuid primary key default gen_random_uuid(),
    document_id uuid not null,
    chunk_index int not null,
    page_start int not null,
    page_end int not null,
    content text not null,
    embedding vector(384),
    created_at timestamptz not null default now(),
    unique (document_id, chunk_index)
);

create index if not exists chunks_document_id_idx on chunks (document_id);

create index if not exists chunks_embedding_idx
    on chunks using hnsw (embedding vector_cosine_ops);

-- Supabase's standard "match_documents" pattern, adapted for chunks.
create or replace function match_chunks(
    query_embedding vector(384),
    match_count int default 5
)
returns table (
    id uuid,
    document_id uuid,
    chunk_index int,
    page_start int,
    page_end int,
    content text,
    similarity float
)
language sql stable
as $$
    select
        chunks.id,
        chunks.document_id,
        chunks.chunk_index,
        chunks.page_start,
        chunks.page_end,
        chunks.content,
        1 - (chunks.embedding <=> query_embedding) as similarity
    from chunks
    where chunks.embedding is not null
    order by chunks.embedding <=> query_embedding
    limit match_count;
$$;

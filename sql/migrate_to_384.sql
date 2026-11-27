drop function if exists match_chunks(vector(768), int);
drop index if exists chunks_embedding_idx;

-- Switching embedding model (768 -> 384 dims) invalidates existing vectors.
alter table chunks alter column embedding type vector(384) using null;

create index chunks_embedding_idx
    on chunks using hnsw (embedding vector_cosine_ops);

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

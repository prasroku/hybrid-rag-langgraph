-- Hybrid search: Postgres full-text (keyword) + pgvector (semantic), merged
-- with Reciprocal Rank Fusion. Run once after schema.sql - safe to re-run.

-- generated column, so existing chunks get filled in automatically and new
-- ones stay in sync without touching the ingest scripts
alter table chunks add column if not exists fts tsvector
    generated always as (to_tsvector('english', content)) stored;

create index if not exists chunks_fts_idx on chunks using gin (fts);

create or replace function hybrid_match_chunks(
    query_text text,
    query_embedding vector(384),
    match_count int default 5,
    full_text_weight float default 1,
    semantic_weight float default 1,
    rrf_k int default 50
)
returns table (
    id uuid,
    document_id uuid,
    chunk_index int,
    page_start int,
    page_end int,
    content text,
    similarity float,
    score float
)
language sql stable
as $$
    with q as (
        -- plainto_tsquery ANDs every word, so a full natural-language question
        -- rarely matches anything - swap to OR and let ts_rank sort it out
        select replace(plainto_tsquery('english', query_text)::text, '&', '|')::tsquery as tsq
    ),
    full_text as (
        select c.id, row_number() over (order by ts_rank_cd(c.fts, q.tsq) desc) as rank_ix
        from chunks c, q
        where c.fts @@ q.tsq
        order by rank_ix
        limit match_count * 2
    ),
    semantic as (
        -- order/limit first so the HNSW index gets used, rank afterwards
        select nearest.id, row_number() over () as rank_ix
        from (
            select chunks.id
            from chunks
            where chunks.embedding is not null
            order by chunks.embedding <=> query_embedding
            limit match_count * 2
        ) nearest
    )
    select
        c.id,
        c.document_id,
        c.chunk_index,
        c.page_start,
        c.page_end,
        c.content,
        -- still returned so the confidence check and UI have a cosine score;
        -- 0 for keyword-only hits on chunks that aren't embedded yet
        coalesce(1 - (c.embedding <=> query_embedding), 0) as similarity,
        coalesce(1.0 / (rrf_k + ft.rank_ix), 0) * full_text_weight
            + coalesce(1.0 / (rrf_k + s.rank_ix), 0) * semantic_weight as score
    from full_text ft
    full outer join semantic s on ft.id = s.id
    join chunks c on c.id = coalesce(ft.id, s.id)
    order by score desc
    limit match_count;
$$;

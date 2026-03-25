-- ============================================
-- Supabase Setup for RAG Backend
-- Run this in your Supabase SQL Editor
-- ============================================

-- 1. Enable pgvector extension
create extension if not exists vector;

-- 2. Documents table
create table if not exists documents (
  id bigserial primary key,
  filename text not null,
  created_at timestamptz default now()
);

-- 3. Chunks table with vector column
create table if not exists chunks (
  id bigserial primary key,
  document_id bigint references documents(id) on delete cascade,
  content text not null,
  embedding vector(1536),
  created_at timestamptz default now()
);

-- 4. Disable Row Level Security (allows anon key full access)
alter table documents enable row level security;
alter table chunks enable row level security;

create policy "Allow all on documents" on documents for all using (true) with check (true);
create policy "Allow all on chunks" on chunks for all using (true) with check (true);

-- 5. Index for fast similarity search
create index if not exists chunks_embedding_idx
  on chunks using ivfflat (embedding vector_cosine_ops)
  with (lists = 100);

-- 5. RPC function for similarity search
create or replace function match_chunks(
  query_embedding vector(1536),
  match_count int default 3
)
returns table (
  id bigint,
  content text,
  similarity float
)
language plpgsql
as $$
begin
  return query
  select
    chunks.id,
    chunks.content,
    1 - (chunks.embedding <=> query_embedding) as similarity
  from chunks
  order by chunks.embedding <=> query_embedding
  limit match_count;
end;
$$;

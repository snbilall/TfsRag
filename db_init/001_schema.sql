CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

CREATE TABLE IF NOT EXISTS chunks (
  id BIGSERIAL PRIMARY KEY,
  file_path TEXT NOT NULL,
  heading_path TEXT,
  anchor TEXT,
  content TEXT NOT NULL,
  tokens INT,
  updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  tsv tsvector,
  emb vector(1024)
);

CREATE INDEX IF NOT EXISTS idx_chunks_tsv ON chunks USING GIN (tsv);
CREATE INDEX IF NOT EXISTS idx_chunks_emb ON chunks USING ivfflat (emb vector_cosine_ops) WITH (lists = 200);
CREATE INDEX IF NOT EXISTS idx_chunks_updated_at ON chunks(updated_at);

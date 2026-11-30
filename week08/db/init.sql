CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS advanced_rag_chunks (
    id          TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    title       TEXT NOT NULL,
    category    TEXT NOT NULL,
    source      TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    text        TEXT NOT NULL,
    embedding   vector(1024) NOT NULL,
    metadata    JSONB NOT NULL DEFAULT '{}'::jsonb,
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_advanced_rag_document ON advanced_rag_chunks(document_id);
CREATE INDEX IF NOT EXISTS idx_advanced_rag_category ON advanced_rag_chunks(category);
-- 数据量增大后：CREATE INDEX ... USING hnsw (embedding vector_cosine_ops)

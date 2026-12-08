CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS kb_chunks (
    id             TEXT PRIMARY KEY,
    tenant         TEXT NOT NULL,
    kb             TEXT NOT NULL,
    doc_key        TEXT NOT NULL,
    version        INTEGER NOT NULL,
    document_id    TEXT NOT NULL,
    title          TEXT NOT NULL,
    category       TEXT NOT NULL DEFAULT '未分类',
    source         TEXT NOT NULL,
    section        TEXT,
    classification TEXT NOT NULL DEFAULT 'internal',
    acl            JSONB NOT NULL DEFAULT '{}'::jsonb,
    chunk_index    INTEGER NOT NULL,
    text           TEXT NOT NULL,
    embedding      vector(1024) NOT NULL,
    metadata       JSONB NOT NULL DEFAULT '{}'::jsonb,
    active         BOOLEAN NOT NULL DEFAULT TRUE,
    updated_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_kb_chunks_tenant ON kb_chunks(tenant);
CREATE INDEX IF NOT EXISTS idx_kb_chunks_tenant_kb ON kb_chunks(tenant, kb);
CREATE INDEX IF NOT EXISTS idx_kb_chunks_doc_key ON kb_chunks(doc_key);
CREATE INDEX IF NOT EXISTS idx_kb_chunks_classification ON kb_chunks(classification);
-- 数据量增大后：CREATE INDEX ... USING hnsw (embedding vector_cosine_ops)

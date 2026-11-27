-- Run in a dedicated database with pgvector installed.
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS knowledge_chunks (
 id BIGSERIAL PRIMARY KEY,
 document_id TEXT NOT NULL,
 document_type TEXT NOT NULL,
 title TEXT NOT NULL,
 content TEXT NOT NULL,
 metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
 embedding vector(1024)
);
CREATE INDEX IF NOT EXISTS knowledge_chunks_type_idx ON knowledge_chunks(document_type);

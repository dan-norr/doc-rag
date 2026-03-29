-- DocRAG Database Schema
-- PostgreSQL + pgvector | Multi-tenant internal document RAG

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS "pgcrypto";

-- Empresas / tenants
CREATE TABLE IF NOT EXISTS companies (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name        TEXT NOT NULL,
    slug        TEXT UNIQUE NOT NULL,   -- identificador legível (ex: "acme-corp")
    created_at  TIMESTAMPTZ DEFAULT NOW()
);

-- API keys por empresa (uma empresa pode ter múltiplas keys)
CREATE TABLE IF NOT EXISTS api_keys (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    company_id  UUID NOT NULL REFERENCES companies(id) ON DELETE CASCADE,
    key_hash    TEXT UNIQUE NOT NULL,   -- SHA-256 da key (nunca armazena a key em texto)
    label       TEXT,                  -- ex: "producao", "dev"
    created_at  TIMESTAMPTZ DEFAULT NOW(),
    revoked_at  TIMESTAMPTZ
);

-- Documentos indexados (chunks)
CREATE TABLE IF NOT EXISTS documents (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    company_id  UUID NOT NULL REFERENCES companies(id) ON DELETE CASCADE,
    source      TEXT NOT NULL,          -- nome do documento
    title       TEXT,                   -- titulo do chunk (ex: "2.3 Procedimento de Onboarding")
    chunk_text  TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    chunk_hash  TEXT NOT NULL,
    metadata    JSONB,                  -- heading, secao, pagina, tags
    embedding   vector(1536),
    created_at  TIMESTAMPTZ DEFAULT NOW(),
    UNIQUE (company_id, chunk_hash)     -- dedup por tenant
);

CREATE INDEX IF NOT EXISTS documents_embedding_idx
    ON documents USING hnsw (embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS documents_company_idx ON documents (company_id);
CREATE INDEX IF NOT EXISTS documents_source_idx  ON documents (company_id, source);
CREATE INDEX IF NOT EXISTS documents_metadata_idx ON documents USING GIN (metadata);
CREATE INDEX IF NOT EXISTS api_keys_hash_idx ON api_keys (key_hash) WHERE revoked_at IS NULL;

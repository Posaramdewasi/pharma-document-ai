-- =============================================================================
-- Migration: 002_finalize_embedding_dimension.sql
-- Project:   Pharma Document Intelligence System (pharma-document-ai)
-- Target:    Supabase PostgreSQL (15+) with pgvector (>= 0.5.0 for HNSW;
--            >= 0.8.0 recommended for hnsw.iterative_scan on filtered RAG)
-- Depends:   001_initial_schema.sql
--
-- Architecture Decision (TASK-008 / TASK-009):
--   - Primary provider / model : Voyage AI / voyage-4-large
--   - Embedding dimension      : 1024 (extensions.vector(1024))
--   - Similarity metric        : Cosine distance (extensions.vector_cosine_ops)
--   - Retrieval input types    : 'document' at ingestion, 'query' at search
--   - Fallback provider/model  : OpenAI / text-embedding-3-small (1536 dims;
--                                requires separate re-embedding & DDL migration)
--
-- Security & Compatibility Notes:
--   - Preserves all existing RLS policies, table/column grants, and revocations
--     established in 001_initial_schema.sql.
--   - Aborts safely if pgvector is missing, installed outside `extensions`,
--     below 0.5.0 (no HNSW), or if non-null embeddings exist with dim <> 1024.
--   - Avoids silent truncation or deletion of existing non-null embeddings.
-- =============================================================================

BEGIN;

SET LOCAL lock_timeout = '5s';

-- ---------------------------------------------------------------------------
-- 1. Preconditions & Compatibility Checks
-- ---------------------------------------------------------------------------
DO $$
DECLARE
    v_vector_schema   text;
    v_vector_version  text;
    v_ver_parts       text[];
    v_major           integer;
    v_minor           integer;
    v_current_type    text;
    v_bad_dim_count   bigint;
BEGIN
    -- 1.1 Verify target table and column from 001_initial_schema.sql exist,
    --     then lock the table before reading/validating dimensions to prevent
    --     concurrent writers from introducing incompatible vectors mid-check.
    IF to_regclass('public.document_chunks') IS NULL THEN
        RAISE EXCEPTION 'Precondition failed: public.document_chunks does not exist. Run 001_initial_schema.sql first.';
    END IF;

    LOCK TABLE public.document_chunks IN ACCESS EXCLUSIVE MODE;

    SELECT format_type(a.atttypid, a.atttypmod)
    INTO v_current_type
    FROM pg_attribute a
    WHERE a.attrelid = 'public.document_chunks'::regclass
      AND a.attname = 'embedding'
      AND NOT a.attisdropped;

    IF v_current_type IS NULL THEN
        RAISE EXCEPTION 'Precondition failed: public.document_chunks.embedding column not found.';
    END IF;

    -- 1.2 Verify pgvector is installed in the expected `extensions` schema
    --     (001_initial_schema.sql assumed CREATE EXTENSION vector WITH SCHEMA extensions).
    SELECT n.nspname, e.extversion
    INTO v_vector_schema, v_vector_version
    FROM pg_extension e
    JOIN pg_namespace n ON n.oid = e.extnamespace
    WHERE e.extname = 'vector';

    IF v_vector_schema IS NULL THEN
        RAISE EXCEPTION 'Precondition failed: pgvector extension ("vector") is not installed.';
    END IF;

    IF v_vector_schema <> 'extensions' THEN
        RAISE EXCEPTION
            'Precondition failed: pgvector is installed in schema "%" instead of "extensions". Move/reinstall extension before running 002.',
            v_vector_schema;
    END IF;

    -- 1.3 Verify pgvector >= 0.5.0 (minimum version supporting HNSW indexes).
    v_ver_parts := regexp_match(v_vector_version, '^([0-9]+)\.([0-9]+)');
    IF v_ver_parts IS NULL THEN
        RAISE EXCEPTION 'Precondition failed: unable to parse pgvector version "%".', v_vector_version;
    END IF;

    v_major := v_ver_parts[1]::integer;
    v_minor := v_ver_parts[2]::integer;
    IF (v_major = 0 AND v_minor < 5) THEN
        RAISE EXCEPTION
            'Precondition failed: pgvector % does not support HNSW indexes (requires >= 0.5.0).',
            v_vector_version;
    END IF;

    -- 1.4 Verify current column type is either untyped vector or already vector(1024).
    IF v_current_type NOT IN ('extensions.vector', 'vector', 'extensions.vector(1024)', 'vector(1024)') THEN
        RAISE EXCEPTION
            'Precondition failed: public.document_chunks.embedding already has incompatible type "%".',
            v_current_type;
    END IF;

    -- 1.5 Guard against silent data corruption/failure if non-null vectors exist
    --     with any dimension other than 1024.
    SELECT count(*)
    INTO v_bad_dim_count
    FROM public.document_chunks
    WHERE embedding IS NOT NULL
      AND extensions.vector_dims(embedding) <> 1024;

    IF v_bad_dim_count > 0 THEN
        RAISE EXCEPTION
            'Precondition failed: % row(s) in public.document_chunks have non-null embeddings with dimension <> 1024. Back up or clear incompatible embeddings explicitly before running 002.',
            v_bad_dim_count;
    END IF;
END;
$$;

-- ---------------------------------------------------------------------------
-- 2. Finalize Embedding Column Dimension (Voyage AI voyage-4-large: 1024)
-- ---------------------------------------------------------------------------
-- Standard 32-bit extensions.vector(1024) is within pgvector's 2,000-dimension
-- HNSW/IVFFlat index limit, so halfvec casting is not required.
-- Only execute ALTER COLUMN TYPE when the column is still untyped
-- extensions.vector (atttypmod = -1); skip if already vector(1024) to avoid
-- an unnecessary table rewrite and index rebuild on repeat execution.
DO $$
DECLARE
    v_atttypmod integer;
BEGIN
    SELECT a.atttypmod
    INTO v_atttypmod
    FROM pg_attribute a
    WHERE a.attrelid = 'public.document_chunks'::regclass
      AND a.attname = 'embedding'
      AND a.atttypid = 'extensions.vector'::regtype
      AND NOT a.attisdropped;

    IF v_atttypmod = -1 THEN
        ALTER TABLE public.document_chunks
            ALTER COLUMN embedding TYPE extensions.vector(1024)
            USING embedding::extensions.vector(1024);
    END IF;
END;
$$;

-- ---------------------------------------------------------------------------
-- 3. Embedding Model Provenance Tracking
-- ---------------------------------------------------------------------------
-- Track which model generated each non-null embedding vector. Enables
-- selective backfill/re-embedding across shared-space models (e.g., voyage-4
-- vs voyage-4-large) and audits before future provider migrations.
ALTER TABLE public.document_chunks
    ADD COLUMN IF NOT EXISTS embedding_model text NULL;

-- Preserve any pre-existing 1024-dim non-null rows honestly without assuming
-- which model produced them prior to migration 002.
UPDATE public.document_chunks
SET embedding_model = 'unknown-pre-002'
WHERE embedding IS NOT NULL
  AND embedding_model IS NULL;

-- Enforce clean invariants:
--   1. Non-empty trimmed model identifier when present.
--   2. Every non-null embedding records its model, and un-embedded chunks
--      (embedding IS NULL) do not carry a stale/misleading model label.
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1
        FROM pg_constraint
        WHERE conrelid = 'public.document_chunks'::regclass
          AND conname = 'chk_document_chunks_embedding_model_nonempty'
    ) THEN
        ALTER TABLE public.document_chunks
            ADD CONSTRAINT chk_document_chunks_embedding_model_nonempty
            CHECK (embedding_model IS NULL OR char_length(btrim(embedding_model)) > 0);
    END IF;

    IF NOT EXISTS (
        SELECT 1
        FROM pg_constraint
        WHERE conrelid = 'public.document_chunks'::regclass
          AND conname = 'chk_document_chunks_embedding_model_sync'
    ) THEN
        ALTER TABLE public.document_chunks
            ADD CONSTRAINT chk_document_chunks_embedding_model_sync
            CHECK ((embedding IS NULL) = (embedding_model IS NULL));
    END IF;
END;
$$;

-- ---------------------------------------------------------------------------
-- 4. Cosine HNSW Index for Semantic Search
-- ---------------------------------------------------------------------------
-- Initial parameters (m = 16, ef_construction = 64) balance build speed, RAM,
-- and recall for ~100k pharmaceutical chunks.
-- Query-time notes:
--   - Use cosine distance operator OPERATOR(extensions.<=>) (or ensure
--     `extensions` is in search_path).
--   - With permission-filtered RAG, HNSW alone does NOT guarantee K results
--     when a user can access only a small slice of the corpus; tune
--     hnsw.ef_search and enable hnsw.iterative_scan (requires pgvector >= 0.8.0)
--     or over-fetch in the retrieval query.
CREATE INDEX IF NOT EXISTS idx_document_chunks_embedding_hnsw
    ON public.document_chunks
    USING hnsw (embedding extensions.vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

COMMIT;

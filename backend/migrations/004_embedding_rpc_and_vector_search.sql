-- =============================================================================
-- Migration: 004_embedding_rpc_and_vector_search.sql
-- Project:   Pharma Document Intelligence System (pharma-document-ai)
-- Target:    Supabase PostgreSQL (15+) with pgvector (>= 0.5.0; 0.8.2 verified)
-- Depends:   001_initial_schema.sql, 002_finalize_embedding_dimension.sql,
--            003_atomic_ingestion_and_retry_rpcs.sql
--
-- Purpose:
--   1. Upgrade `replace_document_chunks` and `append_document_chunks` so every
--      chunk MUST supply a non-null, non-zero 1024-dimensional embedding vector
--      and non-blank `embedding_model` provenance (blocking outdated Phase 2
--      workers that omit embeddings), while rejecting archived documents.
--   2. Enforce at the database trigger layer that no document can transition
--      to `ready` without at least one embedded chunk and zero unembedded chunks.
--   3. Add `match_document_chunks`, a server-only (service_role) similarity
--      search RPC using pgvector cosine distance (`extensions.vector_cosine_ops`)
--      with explicit 1024-dimension + non-zero validation and inside-SQL
--      `documents.status = 'ready'` + owner/shared/admin authorization BEFORE
--      top-K rows leave the database.
--
-- Security Notes:
--   - All functions are SECURITY INVOKER with fixed `SET search_path = public, extensions`.
--   - EXECUTE is revoked from PUBLIC, anon, and authenticated; only
--     `service_role` may execute these RPCs after FastAPI JWT + DB profile verification.
--   - Existing RLS policies, 001/002/003 migrations, and table grants are preserved.
-- =============================================================================

BEGIN;

SET LOCAL lock_timeout = '5s';

-- ---------------------------------------------------------------------------
-- 1. Preconditions
-- ---------------------------------------------------------------------------
DO $$
DECLARE
    v_vector_schema   text;
    v_vector_version  text;
    v_ver_parts       text[];
    v_major           integer;
    v_minor           integer;
    v_embedding_type  text;
BEGIN
    IF to_regclass('public.profiles') IS NULL
       OR to_regclass('public.documents') IS NULL
       OR to_regclass('public.document_permissions') IS NULL
       OR to_regclass('public.document_chunks') IS NULL THEN
        RAISE EXCEPTION 'Precondition failed: required tables from 001_initial_schema.sql do not exist.';
    END IF;

    SELECT n.nspname, e.extversion
    INTO v_vector_schema, v_vector_version
    FROM pg_extension e
    JOIN pg_namespace n ON n.oid = e.extnamespace
    WHERE e.extname = 'vector';

    IF v_vector_schema <> 'extensions' THEN
        RAISE EXCEPTION 'Precondition failed: pgvector must be installed in schema "extensions".';
    END IF;

    v_ver_parts := regexp_match(v_vector_version, '^([0-9]+)\.([0-9]+)');
    IF v_ver_parts IS NULL THEN
        RAISE EXCEPTION 'Precondition failed: unable to parse pgvector version "%".', v_vector_version;
    END IF;

    v_major := v_ver_parts[1]::integer;
    v_minor := v_ver_parts[2]::integer;
    IF (v_major = 0 AND v_minor < 5) THEN
        RAISE EXCEPTION 'Precondition failed: pgvector % does not support HNSW (requires >= 0.5.0).', v_vector_version;
    END IF;

    SELECT format_type(a.atttypid, a.atttypmod)
    INTO v_embedding_type
    FROM pg_attribute a
    WHERE a.attrelid = 'public.document_chunks'::regclass
      AND a.attname = 'embedding'
      AND NOT a.attisdropped;

    IF v_embedding_type NOT IN ('extensions.vector(1024)', 'vector(1024)') THEN
        RAISE EXCEPTION
            'Precondition failed: document_chunks.embedding is "%", expected extensions.vector(1024). Run 002_finalize_embedding_dimension.sql first.',
            v_embedding_type;
    END IF;

    IF NOT EXISTS (
        SELECT 1
        FROM pg_attribute a
        WHERE a.attrelid = 'public.document_chunks'::regclass
          AND a.attname = 'embedding_model'
          AND NOT a.attisdropped
    ) THEN
        RAISE EXCEPTION 'Precondition failed: document_chunks.embedding_model missing. Run 002_finalize_embedding_dimension.sql first.';
    END IF;
END;
$$;

-- ---------------------------------------------------------------------------
-- 2. Strict Phase 3 Atomic Chunk Replacement & Append RPCs
-- ---------------------------------------------------------------------------
CREATE OR REPLACE FUNCTION public.replace_document_chunks(
    p_document_id uuid,
    p_chunks jsonb
)
RETURNS SETOF public.document_chunks
LANGUAGE plpgsql
SET search_path = public, extensions
AS $$
DECLARE
    v_doc_status   text;
    v_zero_vector  extensions.vector(1024);
BEGIN
    IF p_chunks IS NULL OR jsonb_typeof(p_chunks) <> 'array' THEN
        RAISE EXCEPTION 'p_chunks must be a JSON array'
            USING ERRCODE = 'invalid_parameter_value';
    END IF;

    IF EXISTS (
        SELECT 1
        FROM jsonb_array_elements(p_chunks) AS elem
        WHERE NULLIF(btrim(elem->>'embedding'), '') IS NULL
           OR NULLIF(btrim(elem->>'embedding_model'), '') IS NULL
    ) THEN
        RAISE EXCEPTION 'Every chunk must provide both a non-null embedding and embedding_model'
            USING ERRCODE = 'check_violation';
    END IF;

    v_zero_vector := array_fill(0::real, ARRAY[1024])::extensions.vector(1024);
    IF EXISTS (
        SELECT 1
        FROM jsonb_array_elements(p_chunks) AS elem
        WHERE NULLIF(btrim(elem->>'embedding'), '')::extensions.vector(1024) = v_zero_vector
    ) THEN
        RAISE EXCEPTION 'Chunk embedding must not be the zero vector'
            USING ERRCODE = 'check_violation';
    END IF;

    SELECT d.status
    INTO v_doc_status
    FROM public.documents d
    WHERE d.id = p_document_id
    FOR UPDATE;

    IF NOT FOUND THEN
        RAISE EXCEPTION 'Document % was not found', p_document_id
            USING ERRCODE = 'no_data_found';
    END IF;

    IF v_doc_status = 'archived' THEN
        RAISE EXCEPTION 'Cannot replace chunks for archived document %', p_document_id
            USING ERRCODE = 'check_violation';
    END IF;

    DELETE FROM public.document_chunks
    WHERE document_id = p_document_id;

    IF jsonb_array_length(p_chunks) = 0 THEN
        RETURN;
    END IF;

    RETURN QUERY
    INSERT INTO public.document_chunks (
        document_id,
        chunk_index,
        chunk_text,
        page_number,
        section,
        paragraph_start,
        paragraph_end,
        embedding,
        embedding_model
    )
    SELECT
        p_document_id,
        (elem->>'chunk_index')::integer,
        elem->>'chunk_text',
        NULLIF(elem->>'page_number', '')::integer,
        NULLIF(elem->>'section', ''),
        NULLIF(elem->>'paragraph_start', '')::integer,
        NULLIF(elem->>'paragraph_end', '')::integer,
        NULLIF(btrim(elem->>'embedding'), '')::extensions.vector(1024),
        NULLIF(btrim(elem->>'embedding_model'), '')
    FROM jsonb_array_elements(p_chunks) AS elem
    RETURNING *;
END;
$$;

CREATE OR REPLACE FUNCTION public.append_document_chunks(
    p_document_id uuid,
    p_chunks jsonb
)
RETURNS SETOF public.document_chunks
LANGUAGE plpgsql
SET search_path = public, extensions
AS $$
DECLARE
    v_doc_status   text;
    v_zero_vector  extensions.vector(1024);
BEGIN
    IF p_chunks IS NULL OR jsonb_typeof(p_chunks) <> 'array' THEN
        RAISE EXCEPTION 'p_chunks must be a JSON array'
            USING ERRCODE = 'invalid_parameter_value';
    END IF;

    IF EXISTS (
        SELECT 1
        FROM jsonb_array_elements(p_chunks) AS elem
        WHERE NULLIF(btrim(elem->>'embedding'), '') IS NULL
           OR NULLIF(btrim(elem->>'embedding_model'), '') IS NULL
    ) THEN
        RAISE EXCEPTION 'Every chunk must provide both a non-null embedding and embedding_model'
            USING ERRCODE = 'check_violation';
    END IF;

    v_zero_vector := array_fill(0::real, ARRAY[1024])::extensions.vector(1024);
    IF EXISTS (
        SELECT 1
        FROM jsonb_array_elements(p_chunks) AS elem
        WHERE NULLIF(btrim(elem->>'embedding'), '')::extensions.vector(1024) = v_zero_vector
    ) THEN
        RAISE EXCEPTION 'Chunk embedding must not be the zero vector'
            USING ERRCODE = 'check_violation';
    END IF;

    SELECT d.status
    INTO v_doc_status
    FROM public.documents d
    WHERE d.id = p_document_id
    FOR UPDATE;

    IF NOT FOUND THEN
        RAISE EXCEPTION 'Document % was not found', p_document_id
            USING ERRCODE = 'no_data_found';
    END IF;

    IF v_doc_status = 'archived' THEN
        RAISE EXCEPTION 'Cannot append chunks for archived document %', p_document_id
            USING ERRCODE = 'check_violation';
    END IF;

    IF jsonb_array_length(p_chunks) = 0 THEN
        RETURN;
    END IF;

    RETURN QUERY
    INSERT INTO public.document_chunks (
        document_id,
        chunk_index,
        chunk_text,
        page_number,
        section,
        paragraph_start,
        paragraph_end,
        embedding,
        embedding_model
    )
    SELECT
        p_document_id,
        (elem->>'chunk_index')::integer,
        elem->>'chunk_text',
        NULLIF(elem->>'page_number', '')::integer,
        NULLIF(elem->>'section', ''),
        NULLIF(elem->>'paragraph_start', '')::integer,
        NULLIF(elem->>'paragraph_end', '')::integer,
        NULLIF(btrim(elem->>'embedding'), '')::extensions.vector(1024),
        NULLIF(btrim(elem->>'embedding_model'), '')
    FROM jsonb_array_elements(p_chunks) AS elem
    RETURNING *;
END;
$$;

-- ---------------------------------------------------------------------------
-- 3. Prevent Documents From Entering `ready` Without Embedded Chunks
-- ---------------------------------------------------------------------------
CREATE OR REPLACE FUNCTION public.enforce_ready_document_has_embeddings()
RETURNS trigger
LANGUAGE plpgsql
SET search_path = public, extensions
AS $$
BEGIN
    IF NEW.status = 'ready' AND NEW.status IS DISTINCT FROM OLD.status THEN
        IF NOT EXISTS (
            SELECT 1
            FROM public.document_chunks dc
            WHERE dc.document_id = NEW.id
              AND dc.embedding IS NOT NULL
              AND dc.embedding_model IS NOT NULL
        ) OR EXISTS (
            SELECT 1
            FROM public.document_chunks dc
            WHERE dc.document_id = NEW.id
              AND (dc.embedding IS NULL OR dc.embedding_model IS NULL)
        ) THEN
            RAISE EXCEPTION 'Document % cannot become ready without fully embedded chunks', NEW.id
                USING ERRCODE = 'check_violation';
        END IF;
    END IF;

    RETURN NEW;
END;
$$;

DROP TRIGGER IF EXISTS trg_documents_require_embedded_chunks_for_ready ON public.documents;
CREATE TRIGGER trg_documents_require_embedded_chunks_for_ready
    BEFORE UPDATE ON public.documents
    FOR EACH ROW
    EXECUTE FUNCTION public.enforce_ready_document_has_embeddings();

-- ---------------------------------------------------------------------------
-- 4. Permission-Filtered Cosine Similarity Search RPC
-- ---------------------------------------------------------------------------
CREATE OR REPLACE FUNCTION public.match_document_chunks(
    p_caller_id uuid,
    p_query_embedding extensions.vector(1024),
    p_match_count integer DEFAULT 6,
    p_min_similarity double precision DEFAULT 0.0,
    p_document_ids uuid[] DEFAULT NULL
)
RETURNS TABLE (
    chunk_id uuid,
    document_id uuid,
    document_title text,
    original_filename text,
    mime_type text,
    chunk_index integer,
    chunk_text text,
    page_number integer,
    section text,
    paragraph_start integer,
    paragraph_end integer,
    embedding_model text,
    similarity double precision
)
LANGUAGE plpgsql
SET search_path = public, extensions
AS $$
DECLARE
    v_role         text;
    v_limit        integer;
    v_min_sim      double precision;
    v_zero_vector  extensions.vector(1024);
BEGIN
    IF p_caller_id IS NULL THEN
        RAISE EXCEPTION 'p_caller_id is required'
            USING ERRCODE = 'invalid_parameter_value';
    END IF;

    IF p_query_embedding IS NULL THEN
        RAISE EXCEPTION 'p_query_embedding is required'
            USING ERRCODE = 'invalid_parameter_value';
    END IF;

    IF extensions.vector_dims(p_query_embedding) <> 1024 THEN
        RAISE EXCEPTION 'p_query_embedding must have exactly 1024 dimensions, got %',
            extensions.vector_dims(p_query_embedding)
            USING ERRCODE = 'invalid_parameter_value';
    END IF;

    v_zero_vector := array_fill(0::real, ARRAY[1024])::extensions.vector(1024);
    IF p_query_embedding = v_zero_vector THEN
        RAISE EXCEPTION 'p_query_embedding must not be the zero vector'
            USING ERRCODE = 'invalid_parameter_value';
    END IF;

    v_min_sim := COALESCE(p_min_similarity, 0.0);
    IF v_min_sim = 'NaN'::double precision OR v_min_sim < 0.0 OR v_min_sim > 1.0 THEN
        RAISE EXCEPTION 'p_min_similarity must be between 0.0 and 1.0'
            USING ERRCODE = 'invalid_parameter_value';
    END IF;

    IF p_document_ids IS NOT NULL AND COALESCE(array_length(p_document_ids, 1), 0) = 0 THEN
        RAISE EXCEPTION 'p_document_ids must not be an empty array'
            USING ERRCODE = 'invalid_parameter_value';
    END IF;

    v_limit := GREATEST(1, LEAST(COALESCE(p_match_count, 6), 50));

    SELECT p.role
    INTO v_role
    FROM public.profiles p
    WHERE p.id = p_caller_id;

    IF NOT FOUND THEN
        RETURN;
    END IF;

    -- Enable HNSW iterative scan on pgvector >= 0.8.0 so filtered top-K
    -- authorization queries keep scanning cleanly for authorized 'ready' docs.
    IF EXISTS (SELECT 1 FROM pg_settings WHERE name = 'hnsw.iterative_scan') THEN
        PERFORM set_config('hnsw.iterative_scan', 'strict_order', true);
    END IF;

    RETURN QUERY
    SELECT
        dc.id AS chunk_id,
        dc.document_id,
        d.title AS document_title,
        d.original_filename,
        d.mime_type,
        dc.chunk_index,
        dc.chunk_text,
        dc.page_number,
        dc.section,
        dc.paragraph_start,
        dc.paragraph_end,
        dc.embedding_model,
        (1.0 - (dc.embedding OPERATOR(extensions.<=>) p_query_embedding))::double precision AS similarity
    FROM public.document_chunks dc
    JOIN public.documents d
      ON d.id = dc.document_id
    WHERE d.status = 'ready'
      AND dc.embedding IS NOT NULL
      AND dc.embedding_model IS NOT NULL
      AND (p_document_ids IS NULL OR d.id = ANY(p_document_ids))
      AND (
          v_role = 'admin'
          OR d.owner_id = p_caller_id
          OR EXISTS (
              SELECT 1
              FROM public.document_permissions dp
              WHERE dp.document_id = d.id
                AND dp.user_id = p_caller_id
          )
      )
      AND (dc.embedding OPERATOR(extensions.<=>) p_query_embedding) <= 2.0
      AND (1.0 - (dc.embedding OPERATOR(extensions.<=>) p_query_embedding)) >= v_min_sim
    ORDER BY dc.embedding OPERATOR(extensions.<=>) p_query_embedding ASC
    LIMIT v_limit;
END;
$$;

-- ---------------------------------------------------------------------------
-- 5. Least-Privilege Function Execution Grants
-- ---------------------------------------------------------------------------
REVOKE ALL ON FUNCTION public.replace_document_chunks(uuid, jsonb) FROM PUBLIC, anon, authenticated;
REVOKE ALL ON FUNCTION public.append_document_chunks(uuid, jsonb) FROM PUBLIC, anon, authenticated;
REVOKE ALL ON FUNCTION public.enforce_ready_document_has_embeddings() FROM PUBLIC, anon;
REVOKE ALL ON FUNCTION public.match_document_chunks(uuid, extensions.vector, integer, double precision, uuid[]) FROM PUBLIC, anon, authenticated;

GRANT EXECUTE ON FUNCTION public.replace_document_chunks(uuid, jsonb) TO service_role;
GRANT EXECUTE ON FUNCTION public.append_document_chunks(uuid, jsonb) TO service_role;
GRANT EXECUTE ON FUNCTION public.enforce_ready_document_has_embeddings() TO authenticated, service_role;
GRANT EXECUTE ON FUNCTION public.match_document_chunks(uuid, extensions.vector, integer, double precision, uuid[]) TO service_role;

COMMIT;

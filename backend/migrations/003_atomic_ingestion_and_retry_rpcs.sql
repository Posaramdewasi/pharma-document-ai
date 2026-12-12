-- =============================================================================
-- Migration: 003_atomic_ingestion_and_retry_rpcs.sql
-- Project:   Pharma Document Intelligence System (pharma-document-ai)
-- Target:    Supabase PostgreSQL (15+)
-- Depends:   001_initial_schema.sql, 002_finalize_embedding_dimension.sql
--
-- Purpose:
--   Provide server-only (service_role) atomic PostgreSQL RPC functions for:
--     1. Failed document ingestion retries (`retry_failed_document_ingestion`):
--        atomically locks the document row, verifies status = 'failed' and no
--        active job exists, transitions status failed -> pending, and enqueues
--        a new ingestion_jobs row in one transaction.
--     2. Atomic chunk replacement and batched appends (`replace_document_chunks`,
--        `append_document_chunks`): deletes prior chunks and inserts new Phase 2
--        chunks (embedding = NULL, embedding_model = NULL) atomically while
--        preserving chk_document_chunks_embedding_model_sync.
--
-- Security Notes:
--   - All functions are SECURITY INVOKER with fixed `SET search_path = public`.
--   - EXECUTE is revoked from PUBLIC, anon, and authenticated; only
--     `service_role` may execute these RPCs.
--   - Does not modify existing RLS policies, triggers, or table grants.
-- =============================================================================

BEGIN;

SET LOCAL lock_timeout = '5s';

-- ---------------------------------------------------------------------------
-- 1. Preconditions
-- ---------------------------------------------------------------------------
DO $$
BEGIN
    IF to_regclass('public.documents') IS NULL
       OR to_regclass('public.document_chunks') IS NULL
       OR to_regclass('public.ingestion_jobs') IS NULL THEN
        RAISE EXCEPTION 'Precondition failed: required tables from 001_initial_schema.sql do not exist.';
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
-- 2. Atomic Failed Ingestion Retry RPC
-- ---------------------------------------------------------------------------
CREATE OR REPLACE FUNCTION public.retry_failed_document_ingestion(p_document_id uuid)
RETURNS public.ingestion_jobs
LANGUAGE plpgsql
SET search_path = public
AS $$
DECLARE
    v_doc  public.documents%ROWTYPE;
    v_job  public.ingestion_jobs%ROWTYPE;
BEGIN
    SELECT *
    INTO v_doc
    FROM public.documents
    WHERE id = p_document_id
    FOR UPDATE;

    IF NOT FOUND THEN
        RAISE EXCEPTION 'Document % was not found', p_document_id
            USING ERRCODE = 'no_data_found';
    END IF;

    IF v_doc.status = 'archived' THEN
        RAISE EXCEPTION 'Archived documents cannot be retried directly'
            USING ERRCODE = 'check_violation';
    END IF;

    IF v_doc.status <> 'failed' THEN
        RAISE EXCEPTION 'Only failed documents can be retried (current status: %)', v_doc.status
            USING ERRCODE = 'check_violation';
    END IF;

    IF EXISTS (
        SELECT 1
        FROM public.ingestion_jobs j
        WHERE j.document_id = p_document_id
          AND j.status IN ('queued', 'processing')
    ) THEN
        RAISE EXCEPTION 'An active ingestion job already exists for document %', p_document_id
            USING ERRCODE = 'unique_violation';
    END IF;

    UPDATE public.documents
    SET status = 'pending'
    WHERE id = p_document_id;

    INSERT INTO public.ingestion_jobs (document_id, status, attempts)
    VALUES (p_document_id, 'queued', 0)
    RETURNING * INTO v_job;

    RETURN v_job;
END;
$$;

-- ---------------------------------------------------------------------------
-- 3. Atomic Document Chunk Replacement & Batched Append RPCs
-- ---------------------------------------------------------------------------
CREATE OR REPLACE FUNCTION public.replace_document_chunks(
    p_document_id uuid,
    p_chunks jsonb
)
RETURNS SETOF public.document_chunks
LANGUAGE plpgsql
SET search_path = public
AS $$
BEGIN
    IF p_chunks IS NULL OR jsonb_typeof(p_chunks) <> 'array' THEN
        RAISE EXCEPTION 'p_chunks must be a JSON array'
            USING ERRCODE = 'invalid_parameter_value';
    END IF;

    PERFORM 1
    FROM public.documents d
    WHERE d.id = p_document_id
    FOR UPDATE;

    IF NOT FOUND THEN
        RAISE EXCEPTION 'Document % was not found', p_document_id
            USING ERRCODE = 'no_data_found';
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
        NULL,
        NULL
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
SET search_path = public
AS $$
BEGIN
    IF p_chunks IS NULL OR jsonb_typeof(p_chunks) <> 'array' THEN
        RAISE EXCEPTION 'p_chunks must be a JSON array'
            USING ERRCODE = 'invalid_parameter_value';
    END IF;

    PERFORM 1
    FROM public.documents d
    WHERE d.id = p_document_id
    FOR UPDATE;

    IF NOT FOUND THEN
        RAISE EXCEPTION 'Document % was not found', p_document_id
            USING ERRCODE = 'no_data_found';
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
        NULL,
        NULL
    FROM jsonb_array_elements(p_chunks) AS elem
    RETURNING *;
END;
$$;

-- ---------------------------------------------------------------------------
-- 4. Least-Privilege Function Execution Grants
-- ---------------------------------------------------------------------------
REVOKE ALL ON FUNCTION public.retry_failed_document_ingestion(uuid) FROM PUBLIC, anon, authenticated;
REVOKE ALL ON FUNCTION public.replace_document_chunks(uuid, jsonb) FROM PUBLIC, anon, authenticated;
REVOKE ALL ON FUNCTION public.append_document_chunks(uuid, jsonb) FROM PUBLIC, anon, authenticated;

GRANT EXECUTE ON FUNCTION public.retry_failed_document_ingestion(uuid) TO service_role;
GRANT EXECUTE ON FUNCTION public.replace_document_chunks(uuid, jsonb) TO service_role;
GRANT EXECUTE ON FUNCTION public.append_document_chunks(uuid, jsonb) TO service_role;

COMMIT;

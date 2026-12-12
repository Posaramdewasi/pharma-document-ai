-- =============================================================================
-- Migration: 001_initial_schema.sql
-- Project:   Pharma Document Intelligence System (pharma-document-ai)
-- Target:    Supabase PostgreSQL (15+) with pgvector
-- Notes:
--   1. Design-only initial migration. Do not hardcode an embedding dimension
--      until the hosted embedding provider and model are finalized.
--   2. Follow-up migration (e.g. 002_finalize_embedding_dimension.sql) must
--      alter public.document_chunks.embedding to extensions.vector(<DIM>) and
--      create the vector similarity index (HNSW or IVFFlat).
-- =============================================================================

BEGIN;

-- ---------------------------------------------------------------------------
-- 1. Extensions & Utility Functions
-- ---------------------------------------------------------------------------
CREATE SCHEMA IF NOT EXISTS extensions;
CREATE EXTENSION IF NOT EXISTS pgcrypto WITH SCHEMA extensions;
CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA extensions;
GRANT USAGE ON SCHEMA extensions TO authenticated, service_role;

-- Automatically update updated_at timestamps on row modification.
-- Runs as SECURITY INVOKER (default); no elevated privileges needed.
CREATE OR REPLACE FUNCTION public.set_updated_at()
RETURNS trigger
LANGUAGE plpgsql
SET search_path = public
AS $$
BEGIN
    NEW.updated_at = now();
    RETURN NEW;
END;
$$;

-- Enforce valid document lifecycle state transitions even for trusted writers.
-- Requires new documents to start in 'pending' and prevents skipping ingestion
-- or resurrecting archived documents directly to 'ready'.
CREATE OR REPLACE FUNCTION public.enforce_document_status_transition()
RETURNS trigger
LANGUAGE plpgsql
SET search_path = public
AS $$
BEGIN
    IF TG_OP = 'INSERT' THEN
        IF NEW.status <> 'pending' THEN
            RAISE EXCEPTION 'New documents must start in pending status, got %', NEW.status
                USING ERRCODE = 'check_violation';
        END IF;
        RETURN NEW;
    END IF;

    IF NEW.status IS NOT DISTINCT FROM OLD.status THEN
        RETURN NEW;
    END IF;

    IF OLD.status = 'pending' AND NEW.status IN ('processing', 'failed', 'archived') THEN
        RETURN NEW;
    ELSIF OLD.status = 'processing' AND NEW.status IN ('ready', 'failed', 'pending', 'archived') THEN
        RETURN NEW;
    ELSIF OLD.status = 'ready' AND NEW.status IN ('pending', 'archived') THEN
        RETURN NEW;
    ELSIF OLD.status = 'failed' AND NEW.status IN ('pending', 'processing', 'archived') THEN
        RETURN NEW;
    ELSIF OLD.status = 'archived' AND NEW.status = 'pending' THEN
        RETURN NEW;
    END IF;

    RAISE EXCEPTION 'Invalid document status transition from % to %', OLD.status, NEW.status
        USING ERRCODE = 'check_violation';
END;
$$;

-- Prevent redundant or invalid document permission grants to the document owner.
CREATE OR REPLACE FUNCTION public.validate_document_permission_write()
RETURNS trigger
LANGUAGE plpgsql
SET search_path = public
AS $$
BEGIN
    IF EXISTS (
        SELECT 1
        FROM public.documents d
        WHERE d.id = NEW.document_id
          AND d.owner_id = NEW.user_id
    ) THEN
        RAISE EXCEPTION 'Document owner already has full access and cannot be added to document_permissions'
            USING ERRCODE = 'check_violation';
    END IF;

    RETURN NEW;
END;
$$;

-- Enforce append-only immutability on audit_logs (including against service_role),
-- while still permitting ON DELETE SET NULL on actor_id after the referenced
-- profile row has been deleted.
CREATE OR REPLACE FUNCTION public.enforce_audit_logs_immutable()
RETURNS trigger
LANGUAGE plpgsql
SET search_path = public
AS $$
BEGIN
    IF TG_OP IN ('DELETE', 'TRUNCATE') THEN
        RAISE EXCEPTION 'audit_logs records cannot be deleted or truncated'
            USING ERRCODE = 'insufficient_privilege';
    END IF;

    IF TG_OP = 'UPDATE' THEN
        IF OLD.actor_id IS NOT NULL
           AND NEW.actor_id IS NULL
           AND NEW.id = OLD.id
           AND NEW.action = OLD.action
           AND NEW.resource_type = OLD.resource_type
           AND NEW.resource_id IS NOT DISTINCT FROM OLD.resource_id
           AND NEW.metadata = OLD.metadata
           AND NEW.created_at = OLD.created_at
           AND NOT EXISTS (
               SELECT 1
               FROM public.profiles p
               WHERE p.id = OLD.actor_id
           )
        THEN
            RETURN NEW;
        END IF;

        RAISE EXCEPTION 'audit_logs records are append-only and cannot be modified'
            USING ERRCODE = 'insufficient_privilege';
    END IF;

    RETURN NULL;
END;
$$;

-- ---------------------------------------------------------------------------
-- 2. Tables
-- ---------------------------------------------------------------------------

-- 2.1 User profiles linked 1:1 to Supabase auth.users
CREATE TABLE public.profiles (
    id          uuid        PRIMARY KEY REFERENCES auth.users(id) ON DELETE CASCADE,
    full_name   text        NULL CHECK (full_name IS NULL OR char_length(btrim(full_name)) > 0),
    role        text        NOT NULL DEFAULT 'employee' CHECK (role IN ('admin', 'employee')),
    created_at  timestamptz NOT NULL DEFAULT now(),
    updated_at  timestamptz NOT NULL DEFAULT now()
);

CREATE TRIGGER trg_profiles_set_updated_at
    BEFORE UPDATE ON public.profiles
    FOR EACH ROW
    EXECUTE FUNCTION public.set_updated_at();

-- 2.2 Uploaded pharmaceutical documents (PDF / DOCX)
CREATE TABLE public.documents (
    id                uuid        PRIMARY KEY DEFAULT gen_random_uuid(),
    owner_id          uuid        NOT NULL REFERENCES public.profiles(id) ON DELETE RESTRICT,
    title             text        NOT NULL CHECK (char_length(btrim(title)) > 0),
    original_filename text        NOT NULL CHECK (char_length(btrim(original_filename)) > 0),
    storage_path      text        NOT NULL UNIQUE CHECK (char_length(btrim(storage_path)) > 0),
    mime_type         text        NOT NULL CHECK (
                                      mime_type IN (
                                          'application/pdf',
                                          'application/vnd.openxmlformats-officedocument.wordprocessingml.document'
                                      )
                                  ),
    file_size         bigint      NOT NULL CHECK (file_size > 0),
    status            text        NOT NULL DEFAULT 'pending' CHECK (
                                      status IN ('pending', 'processing', 'ready', 'failed', 'archived')
                                  ),
    created_at        timestamptz NOT NULL DEFAULT now(),
    updated_at        timestamptz NOT NULL DEFAULT now()
);

CREATE TRIGGER trg_documents_set_updated_at
    BEFORE UPDATE ON public.documents
    FOR EACH ROW
    EXECUTE FUNCTION public.set_updated_at();

CREATE TRIGGER trg_documents_validate_status_transition
    BEFORE INSERT OR UPDATE ON public.documents
    FOR EACH ROW
    EXECUTE FUNCTION public.enforce_document_status_transition();

-- 2.3 Explicit per-user document sharing and access control
CREATE TABLE public.document_permissions (
    id                uuid        PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id       uuid        NOT NULL REFERENCES public.documents(id) ON DELETE CASCADE,
    user_id           uuid        NOT NULL REFERENCES public.profiles(id) ON DELETE CASCADE,
    granted_by        uuid        NOT NULL REFERENCES public.profiles(id) ON DELETE RESTRICT,
    permission_level  text        NOT NULL CHECK (permission_level IN ('read', 'write', 'admin')),
    created_at        timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT uq_document_permissions_doc_user UNIQUE (document_id, user_id),
    CONSTRAINT chk_document_permissions_no_self_grant CHECK (user_id <> granted_by)
);

CREATE TRIGGER trg_document_permissions_validate_write
    BEFORE INSERT OR UPDATE ON public.document_permissions
    FOR EACH ROW
    EXECUTE FUNCTION public.validate_document_permission_write();

-- 2.4 Extracted document chunks and embeddings for permission-filtered RAG
-- DESIGN DEPENDENCY:
--   embedding uses untyped extensions.vector (nullable, no fixed dimension)
--   because the hosted embedding provider/model has not been finalized yet.
--   Do NOT add an HNSW/IVFFlat index until a follow-up migration sets
--   extensions.vector(<FINAL_DIMENSION>).
CREATE TABLE public.document_chunks (
    id               uuid               PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id      uuid               NOT NULL REFERENCES public.documents(id) ON DELETE CASCADE,
    chunk_index      integer            NOT NULL CHECK (chunk_index >= 0),
    chunk_text       text               NOT NULL CHECK (char_length(btrim(chunk_text)) > 0),
    page_number      integer            NULL CHECK (page_number IS NULL OR page_number >= 1),
    section          text               NULL CHECK (section IS NULL OR char_length(btrim(section)) > 0),
    paragraph_start  integer            NULL CHECK (paragraph_start IS NULL OR paragraph_start >= 0),
    paragraph_end    integer            NULL CHECK (
                                            paragraph_end IS NULL
                                            OR (
                                                paragraph_end >= 0
                                                AND (paragraph_start IS NULL OR paragraph_end >= paragraph_start)
                                            )
                                        ),
    embedding        extensions.vector  NULL,
    created_at       timestamptz        NOT NULL DEFAULT now(),
    CONSTRAINT uq_document_chunks_doc_chunk_index UNIQUE (document_id, chunk_index)
);

-- 2.5 Asynchronous document ingestion and retry queue state
CREATE TABLE public.ingestion_jobs (
    id             uuid        PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id    uuid        NOT NULL REFERENCES public.documents(id) ON DELETE CASCADE,
    status         text        NOT NULL DEFAULT 'queued' CHECK (
                                   status IN ('queued', 'processing', 'succeeded', 'failed', 'cancelled')
                               ),
    attempts       integer     NOT NULL DEFAULT 0 CHECK (attempts >= 0),
    error_message  text        NULL,
    next_retry_at  timestamptz NULL,
    created_at     timestamptz NOT NULL DEFAULT now(),
    updated_at     timestamptz NOT NULL DEFAULT now()
);

CREATE TRIGGER trg_ingestion_jobs_set_updated_at
    BEFORE UPDATE ON public.ingestion_jobs
    FOR EACH ROW
    EXECUTE FUNCTION public.set_updated_at();

-- 2.6 User Q&A conversations
CREATE TABLE public.conversations (
    id          uuid        PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id     uuid        NOT NULL REFERENCES public.profiles(id) ON DELETE CASCADE,
    title       text        NOT NULL DEFAULT 'New Conversation' CHECK (char_length(btrim(title)) > 0),
    created_at  timestamptz NOT NULL DEFAULT now(),
    updated_at  timestamptz NOT NULL DEFAULT now()
);

CREATE TRIGGER trg_conversations_set_updated_at
    BEFORE UPDATE ON public.conversations
    FOR EACH ROW
    EXECUTE FUNCTION public.set_updated_at();

-- 2.7 Conversation messages
CREATE TABLE public.messages (
    id               uuid        PRIMARY KEY DEFAULT gen_random_uuid(),
    conversation_id  uuid        NOT NULL REFERENCES public.conversations(id) ON DELETE CASCADE,
    role             text        NOT NULL CHECK (role IN ('user', 'assistant', 'system')),
    content          text        NOT NULL CHECK (char_length(btrim(content)) > 0),
    created_at       timestamptz NOT NULL DEFAULT now()
);

-- 2.8 Immutable server-controlled audit trail
CREATE TABLE public.audit_logs (
    id             uuid        PRIMARY KEY DEFAULT gen_random_uuid(),
    actor_id       uuid        NULL REFERENCES public.profiles(id) ON DELETE SET NULL,
    action         text        NOT NULL CHECK (char_length(btrim(action)) > 0),
    resource_type  text        NOT NULL CHECK (char_length(btrim(resource_type)) > 0),
    resource_id    uuid        NULL,
    metadata       jsonb       NOT NULL DEFAULT '{}'::jsonb CHECK (jsonb_typeof(metadata) = 'object'),
    created_at     timestamptz NOT NULL DEFAULT now()
);

CREATE TRIGGER trg_audit_logs_immutable
    BEFORE UPDATE OR DELETE ON public.audit_logs
    FOR EACH ROW
    EXECUTE FUNCTION public.enforce_audit_logs_immutable();

CREATE TRIGGER trg_audit_logs_no_truncate
    BEFORE TRUNCATE ON public.audit_logs
    FOR EACH STATEMENT
    EXECUTE FUNCTION public.enforce_audit_logs_immutable();

-- ---------------------------------------------------------------------------
-- 3. Indexes
-- ---------------------------------------------------------------------------

-- profiles
CREATE INDEX idx_profiles_role ON public.profiles (role);

-- documents
CREATE INDEX idx_documents_owner_id ON public.documents (owner_id);
CREATE INDEX idx_documents_status ON public.documents (status);
CREATE INDEX idx_documents_created_at ON public.documents (created_at DESC);

-- document_permissions (uq_document_permissions_doc_user covers (document_id, user_id))
CREATE INDEX idx_document_permissions_user_doc ON public.document_permissions (user_id, document_id);
CREATE INDEX idx_document_permissions_granted_by ON public.document_permissions (granted_by);

-- document_chunks (uq_document_chunks_doc_chunk_index covers (document_id, chunk_index))
CREATE INDEX idx_document_chunks_document_id ON public.document_chunks (document_id);
-- NOTE: Vector ANN index (HNSW / IVFFlat) intentionally omitted until embedding
--       dimension is finalized in a follow-up migration.

-- ingestion_jobs
CREATE INDEX idx_ingestion_jobs_document_id ON public.ingestion_jobs (document_id);
CREATE INDEX idx_ingestion_jobs_worker_poll
    ON public.ingestion_jobs (status, next_retry_at)
    WHERE status IN ('queued', 'failed');
CREATE UNIQUE INDEX uq_ingestion_jobs_active_document
    ON public.ingestion_jobs (document_id)
    WHERE status IN ('queued', 'processing');

-- conversations & messages
CREATE INDEX idx_conversations_user_updated ON public.conversations (user_id, updated_at DESC);
CREATE INDEX idx_messages_conversation_created ON public.messages (conversation_id, created_at ASC);

-- audit_logs
CREATE INDEX idx_audit_logs_actor_created ON public.audit_logs (actor_id, created_at DESC);
CREATE INDEX idx_audit_logs_resource_created ON public.audit_logs (resource_type, resource_id, created_at DESC);
CREATE INDEX idx_audit_logs_action_created ON public.audit_logs (action, created_at DESC);
CREATE INDEX idx_audit_logs_created_at ON public.audit_logs (created_at DESC);

-- ---------------------------------------------------------------------------
-- 4. Row-Level Security (RLS) & Privilege Hardening
-- ---------------------------------------------------------------------------
-- Security design principles:
--   - Deny all access to PUBLIC and anon; grant explicit least-privilege access
--     per table/column to authenticated.
--   - Enforce least-privilege authenticated policies without SECURITY DEFINER
--     or circular cross-table RLS recursion.
--   - Prevent employee -> admin privilege escalation via column-level GRANT
--     and server-only role management.
--   - Route security-sensitive writes (documents, document_permissions,
--     document_chunks, ingestion_jobs, messages, audit_logs) through trusted
--     FastAPI service_role endpoints so authorization, state transitions, and
--     audit logging occur consistently.

REVOKE ALL ON ALL TABLES IN SCHEMA public FROM PUBLIC, anon, authenticated, service_role;
GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO service_role;
REVOKE UPDATE, DELETE ON public.audit_logs FROM service_role;

REVOKE ALL ON FUNCTION public.set_updated_at() FROM PUBLIC, anon;
REVOKE ALL ON FUNCTION public.enforce_document_status_transition() FROM PUBLIC, anon;
REVOKE ALL ON FUNCTION public.validate_document_permission_write() FROM PUBLIC, anon;
REVOKE ALL ON FUNCTION public.enforce_audit_logs_immutable() FROM PUBLIC, anon;
GRANT EXECUTE ON FUNCTION public.set_updated_at() TO authenticated, service_role;
GRANT EXECUTE ON FUNCTION public.enforce_document_status_transition() TO authenticated, service_role;
GRANT EXECUTE ON FUNCTION public.validate_document_permission_write() TO authenticated, service_role;
GRANT EXECUTE ON FUNCTION public.enforce_audit_logs_immutable() TO authenticated, service_role;

ALTER TABLE public.profiles ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.documents ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.document_permissions ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.document_chunks ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.ingestion_jobs ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.conversations ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.messages ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.audit_logs ENABLE ROW LEVEL SECURITY;

-- 4.1 profiles:
-- Users may read their own profile and update only their own full_name.
-- Provisioning, role assignments, and admin user listing/management are
-- restricted to FastAPI backend service_role endpoints (non-recursive RLS).
GRANT SELECT, UPDATE (full_name) ON public.profiles TO authenticated;

CREATE POLICY profiles_select_own
    ON public.profiles
    FOR SELECT
    TO authenticated
    USING (id = auth.uid());

CREATE POLICY profiles_update_own_full_name
    ON public.profiles
    FOR UPDATE
    TO authenticated
    USING (id = auth.uid())
    WITH CHECK (id = auth.uid());

-- 4.2 documents:
-- Read access for owner, explicitly shared users, or admins.
-- All writes (upload/insert, metadata/status updates, delete) are mediated by
-- FastAPI service_role to enforce Storage synchronization, ingestion_jobs
-- creation, valid status transitions, and mandatory audit_logs entries.
GRANT SELECT ON public.documents TO authenticated;

CREATE POLICY documents_select_authorized
    ON public.documents
    FOR SELECT
    TO authenticated
    USING (
        owner_id = auth.uid()
        OR EXISTS (
            SELECT 1
            FROM public.document_permissions dp
            WHERE dp.document_id = documents.id
              AND dp.user_id = auth.uid()
        )
        OR EXISTS (
            SELECT 1
            FROM public.profiles p
            WHERE p.id = auth.uid()
              AND p.role = 'admin'
        )
    );

-- 4.3 document_permissions:
-- NOTE: Policies intentionally avoid querying public.documents to prevent
-- circular RLS recursion (documents -> document_permissions -> documents).
-- All sharing grants, updates, and revocations are mediated by FastAPI
-- service_role so owner/admin authorization, anti-self-grant checks, and
-- audit_logs emission occur atomically.
GRANT SELECT ON public.document_permissions TO authenticated;

CREATE POLICY document_permissions_select_relevant
    ON public.document_permissions
    FOR SELECT
    TO authenticated
    USING (
        user_id = auth.uid()
        OR granted_by = auth.uid()
        OR EXISTS (
            SELECT 1
            FROM public.profiles p
            WHERE p.id = auth.uid()
              AND p.role = 'admin'
        )
    );

-- 4.4 document_chunks:
-- Strictly read-only for authorized users on 'ready' documents only;
-- prevents pending, processing, failed, or archived documents from entering
-- retrieval. Writes are server/worker-only via service_role.
GRANT SELECT ON public.document_chunks TO authenticated;

CREATE POLICY document_chunks_select_authorized
    ON public.document_chunks
    FOR SELECT
    TO authenticated
    USING (
        EXISTS (
            SELECT 1
            FROM public.documents d
            WHERE d.id = document_chunks.document_id
              AND d.status = 'ready'
              AND (
                  d.owner_id = auth.uid()
                  OR EXISTS (
                      SELECT 1
                      FROM public.document_permissions dp
                      WHERE dp.document_id = d.id
                        AND dp.user_id = auth.uid()
                  )
                  OR EXISTS (
                      SELECT 1
                      FROM public.profiles p
                      WHERE p.id = auth.uid()
                        AND p.role = 'admin'
                  )
              )
        )
    );

-- 4.5 ingestion_jobs:
-- Read-only visibility restricted to the document owner or admins so internal
-- job failures/error messages are not exposed to ordinary shared readers.
-- Job creation and status updates are server/worker-only via service_role.
GRANT SELECT ON public.ingestion_jobs TO authenticated;

CREATE POLICY ingestion_jobs_select_authorized
    ON public.ingestion_jobs
    FOR SELECT
    TO authenticated
    USING (
        EXISTS (
            SELECT 1
            FROM public.documents d
            WHERE d.id = ingestion_jobs.document_id
              AND (
                  d.owner_id = auth.uid()
                  OR EXISTS (
                      SELECT 1
                      FROM public.profiles p
                      WHERE p.id = auth.uid()
                        AND p.role = 'admin'
                  )
              )
        )
    );

-- 4.6 conversations:
-- Strictly scoped to the owning user; updates restricted to title column.
GRANT SELECT, INSERT, UPDATE (title), DELETE ON public.conversations TO authenticated;

CREATE POLICY conversations_select_own
    ON public.conversations
    FOR SELECT
    TO authenticated
    USING (user_id = auth.uid());

CREATE POLICY conversations_insert_own
    ON public.conversations
    FOR INSERT
    TO authenticated
    WITH CHECK (user_id = auth.uid());

CREATE POLICY conversations_update_own
    ON public.conversations
    FOR UPDATE
    TO authenticated
    USING (user_id = auth.uid())
    WITH CHECK (user_id = auth.uid());

CREATE POLICY conversations_delete_own
    ON public.conversations
    FOR DELETE
    TO authenticated
    USING (user_id = auth.uid());

-- 4.7 messages:
-- Read-only for the owning user of the parent conversation; writes are
-- mediated by FastAPI service_role to prevent clients from forging 'system'
-- or 'assistant' prompt-history messages directly.
GRANT SELECT ON public.messages TO authenticated;

CREATE POLICY messages_select_own_conversation
    ON public.messages
    FOR SELECT
    TO authenticated
    USING (
        EXISTS (
            SELECT 1
            FROM public.conversations c
            WHERE c.id = messages.conversation_id
              AND c.user_id = auth.uid()
        )
    );

-- 4.8 audit_logs:
-- Strictly append-only and server-controlled (service_role INSERT only);
-- read-only for admins.
GRANT SELECT ON public.audit_logs TO authenticated;

CREATE POLICY audit_logs_select_admin
    ON public.audit_logs
    FOR SELECT
    TO authenticated
    USING (
        EXISTS (
            SELECT 1
            FROM public.profiles p
            WHERE p.id = auth.uid()
              AND p.role = 'admin'
        )
    );

COMMIT;

# Database Migrations — Pharma Document Intelligence System

This directory contains PostgreSQL / Supabase SQL migrations for `pharma-document-ai`.

> **Status:** `001`, `002`, and `003` have been executed and verified on staging. `004_embedding_rpc_and_vector_search.sql` is pending staging execution.

### Migration Order
1. `001_initial_schema.sql` — Creates `extensions`, core tables, triggers, indexes, privileges, and RLS policies with `public.document_chunks.embedding` untyped (`extensions.vector`).
2. `002_finalize_embedding_dimension.sql` — Validates preconditions (`vector` in `extensions`, pgvector `>= 0.5.0`, no non-`1024`-dim non-null vectors), alters `document_chunks.embedding` to `extensions.vector(1024)`, adds `embedding_model` provenance tracking, and creates the cosine HNSW index `idx_document_chunks_embedding_hnsw`.
3. `003_atomic_ingestion_and_retry_rpcs.sql` — Adds `service_role`-only `SECURITY INVOKER` atomic RPCs (`retry_failed_document_ingestion`, `replace_document_chunks`, `append_document_chunks`) to prevent partial chunk writes or stuck `pending` retry states.
4. `004_embedding_rpc_and_vector_search.sql` — Upgrades `replace_document_chunks` and `append_document_chunks` to require non-null, non-zero `extensions.vector(1024)` + `embedding_model` provenance (preventing un-upgraded Phase 2 workers from inserting unembedded chunks) and reject archived documents, adds trigger `trg_documents_require_embedded_chunks_for_ready` so no document can become `ready` without fully embedded chunks, and adds `match_document_chunks` (`service_role`-only cosine search enforcing 1024-dim non-zero query vectors, `status = 'ready'`, authorization before ranking, and `hnsw.iterative_scan = strict_order`).

---

## 1. Schema & Table Relationships

All tables reside in `public` and use `uuid` primary keys (`gen_random_uuid()` except `profiles.id`, which references `auth.users(id)`), `timestamptz` timestamps, and strict `CHECK` constraints.

```text
auth.users (Supabase Auth)
  └── 1:1 ── public.profiles (role: 'admin' | 'employee')
                ├── 1:N (owner_id, RESTRICT)   ── public.documents
                │                                    ├── 1:N (CASCADE) ── public.document_permissions
                │                                    ├── 1:N (CASCADE) ── public.document_chunks
                │                                    └── 1:N (CASCADE) ── public.ingestion_jobs
                ├── 1:N (user_id, CASCADE)     ── public.document_permissions
                ├── 1:N (granted_by, RESTRICT) ── public.document_permissions
                ├── 1:N (user_id, CASCADE)     ── public.conversations
                │                                    └── 1:N (CASCADE) ── public.messages
                └── 1:N (actor_id, SET NULL)   ── public.audit_logs
```

### Referential Integrity & Cascade Behavior
- **`profiles.id -> auth.users(id) ON DELETE CASCADE`**: Deleting an Auth user cleans up the profile if no `RESTRICT` references block it.
- **`documents.owner_id -> profiles(id) ON DELETE RESTRICT`**: Prevents deleting a profile that still owns documents. Transfer ownership or delete documents first.
- **`document_permissions.document_id -> documents(id) ON DELETE CASCADE`** and **`user_id -> profiles(id) ON DELETE CASCADE`**: Removing a document or shared user removes associated grants.
- **`document_permissions.granted_by -> profiles(id) ON DELETE RESTRICT`**: Preserves grant provenance. Departing users should be disabled/banned in Supabase Auth rather than hard-deleted, or have `documents.owner_id` and `document_permissions.granted_by` reassigned first.
- **`document_permissions` uniqueness & self-grant protection**:
  - `UNIQUE (document_id, user_id)` prevents duplicate permission entries.
  - `CHECK (user_id <> granted_by)` prevents self-granting.
  - `trg_document_permissions_validate_write` prevents adding the document's `owner_id` to `document_permissions`.
- **`document_chunks.document_id -> documents(id) ON DELETE CASCADE`**: Deleting a document removes all its chunks and embeddings. `UNIQUE (document_id, chunk_index)` enforces ordered, duplicate-free chunking.
- **`ingestion_jobs.document_id -> documents(id) ON DELETE CASCADE`**: Tracks asynchronous ingestion attempts, errors, and backoff `next_retry_at`. Partial unique index `uq_ingestion_jobs_active_document` ensures at most one active (`queued` or `processing`) job exists per document.
- **`conversations` & `messages`**: User-owned Q&A sessions; deleting a conversation cascades to its messages.
- **`audit_logs.actor_id -> profiles(id) ON DELETE SET NULL`**: Preserves immutable audit records even if an actor profile is deleted, while supporting system-level events (`actor_id IS NULL`).

---

## 2. Index Strategy

| Table | Index | Purpose |
|---|---|---|
| `profiles` | `idx_profiles_role` | Fast role lookups in admin checks and policies |
| `documents` | `idx_documents_owner_id`, `idx_documents_status`, `idx_documents_created_at` | Owner listing, `'ready'` status filtering, and chronological sorting |
| `document_permissions` | `uq_document_permissions_doc_user`, `idx_document_permissions_user_doc`, `idx_document_permissions_granted_by` | Duplicate prevention and fast `(user_id, document_id)` permission checks during RAG retrieval |
| `document_chunks` | `uq_document_chunks_doc_chunk_index`, `idx_document_chunks_document_id`, `idx_document_chunks_embedding_hnsw` *(002)* | Ordered chunk reconstruction, document-scoped cleanup, and cosine HNSW ANN similarity search (`extensions.vector_cosine_ops`) |
| `ingestion_jobs` | `idx_ingestion_jobs_document_id`, `idx_ingestion_jobs_worker_poll`, `uq_ingestion_jobs_active_document` | Partial polling index on `('queued', 'failed')` and active-job uniqueness |
| `conversations` | `idx_conversations_user_updated` | User conversation sidebar sorted by recent activity |
| `messages` | `idx_messages_conversation_created` | Chronological message loading per conversation |
| `audit_logs` | `idx_audit_logs_actor_created`, `idx_audit_logs_resource_created`, `idx_audit_logs_action_created`, `idx_audit_logs_created_at` | Admin audit queries by actor, resource, action type, and timestamp |

---

## 3. Finalized Embedding Schema & Provider Architecture

`001_initial_schema.sql` intentionally left `public.document_chunks.embedding` as untyped `extensions.vector NULL`. `002_finalize_embedding_dimension.sql` locks the schema to the selected primary embedding configuration:

- **Locked Primary Provider / Model:** **Voyage AI — `voyage-4-large`**
- **Vector Type & Dimension:** **`extensions.vector(1024)`** (within pgvector's 2,000-dimension `vector` HNSW limit; no `halfvec` cast required)
- **Similarity Metric & Operator Class:** **Cosine distance** (`extensions.vector_cosine_ops`, queried via `OPERATOR(extensions.<=>)` or with `extensions` in `search_path`)
- **Asymmetric Input Types:** `input_type="document"` during ingestion, `input_type="query"` during RAG search
- **HNSW Index (`idx_document_chunks_embedding_hnsw`):** `USING hnsw (embedding extensions.vector_cosine_ops) WITH (m = 16, ef_construction = 64)` (requires **pgvector `>= 0.5.0`**; **pgvector `>= 0.8.0`** recommended for `hnsw.iterative_scan` on permission-filtered RAG queries, because standard HNSW does **not** guarantee `K` results under selective `WHERE`/RLS filters)
- **Fallback Provider / Model:** **OpenAI — `text-embedding-3-small`** (**`1536` dimensions**)

### Embedding Model Provenance (`embedding_model`)
`002_finalize_embedding_dimension.sql` adds `embedding_model text NULL` with `chk_document_chunks_embedding_model_nonempty` and `chk_document_chunks_embedding_model_sync` (`(embedding IS NULL) = (embedding_model IS NULL)`). A single `embedding_model` column is sufficient here because `1024` dimensions and cosine distance are already enforced structurally by `extensions.vector(1024)` and the HNSW operator class; it tracks shared-space model mixes (e.g., `voyage-4-large` vs `voyage-4`) and flags any pre-`002` 1024-dim vectors as `'unknown-pre-002'`.

### Why Switching Providers Requires Re-Embedding & Expand-and-Contract Migration
1. **Incompatible Vector Spaces & Dimensions:** Embeddings from Voyage AI (`voyage-4-large`, `1024`d) and OpenAI (`text-embedding-3-small`, `1536`d) occupy incompatible mathematical vector spaces and dimensions. **1024-dimensional Voyage vectors cannot be reused, cast, or queried as 1536-dimensional OpenAI vectors**; pgvector also rejects direct in-place casting from `vector(1024)` to `vector(1536)`.
2. **Recommended Expand-and-Contract Migration (e.g., `voyage-4-large` 1024d -> `text-embedding-3-small` 1536d):**
   1. **Expand:** Add a separate 1536-dimensional embedding column (e.g., `embedding_v2 extensions.vector(1536)`) alongside the existing `embedding` (`extensions.vector(1024)`) column, without overwriting existing Voyage vectors.
   2. **Backfill:** Run the ingestion/backfill worker to generate new 1536-dimensional OpenAI embeddings into the new column for all active chunks while live RAG traffic continues querying the existing 1024-dimensional column.
   3. **Index:** Create a new cosine HNSW index (`USING hnsw (embedding_v2 extensions.vector_cosine_ops)`) on the 1536-dimensional column (use `CREATE INDEX CONCURRENTLY` outside a transaction block on live populated tables).
   4. **Validate & Switch:** Verify backfill completeness and retrieval accuracy on the new index, then update the application/RAG queries and worker writes to target the new 1536-dimensional column.
   5. **Contract:** Only after post-switch production verification and taking a database backup/snapshot, drop the old `1024`-dim HNSW index (`idx_document_chunks_embedding_hnsw`) and retire the legacy `1024`-dim column.

### Pre-Deployment Checks (Before Applying `002_finalize_embedding_dimension.sql`)
1. **Extension Schema & Version:** Confirm `vector` is installed in `extensions` and pgvector is `>= 0.5.0` (`>= 0.8.0` if relying on `hnsw.iterative_scan`):
   ```sql
   SELECT extname, extnamespace::regnamespace, extversion
   FROM pg_extension
   WHERE extname IN ('pgcrypto', 'vector');
   ```
2. **Existing Chunk Data Check:** Confirm no rows in `public.document_chunks` hold non-null vectors with dimension `<> 1024` (the migration's `DO $$` precondition block aborts automatically if any exist so no vectors are silently discarded).
3. **Provider Privacy Gate:** Before ingesting real pharmaceutical documents into Voyage AI, attach a payment method and toggle **Opted Out** (`Organization -> Terms of Service`) in the Voyage dashboard to activate Zero-Day Data Retention.

---

## 4. Final Security Model

### 4.1 Database Privilege & RLS Baseline
- **No `SECURITY DEFINER` functions:** All trigger functions (`set_updated_at`, `enforce_document_status_transition`, `validate_document_permission_write`, `enforce_audit_logs_immutable`) run as `SECURITY INVOKER` with `SET search_path = public`. `EXECUTE` is revoked from `PUBLIC` and `anon`, and granted to `authenticated` and `service_role`.
- **Zero `PUBLIC` and `anon` table access:** `REVOKE ALL ON ALL TABLES IN SCHEMA public FROM PUBLIC, anon, authenticated, service_role;` runs first, followed by minimal explicit `GRANT`s (`service_role` receives `SELECT, INSERT, UPDATE, DELETE` on operational tables and `SELECT, INSERT` only on `audit_logs`, with no `TRUNCATE` privilege on any table). Future migrations creating new tables must explicitly `REVOKE ALL` and enable RLS because Supabase default privileges apply to newly created objects.
- **Schema usage:** `GRANT USAGE ON SCHEMA extensions TO authenticated, service_role;` enables `vector` operator access without granting `anon` access.
- **Server-mediated writes for sensitive workflows:** Direct `INSERT`, `UPDATE`, and `DELETE` from `authenticated` are revoked on `documents`, `document_permissions`, `document_chunks`, `ingestion_jobs`, `messages`, and `audit_logs`. All mutations on those tables pass through FastAPI (`service_role`), preventing clients from bypassing Storage cleanup, ingestion state machines, prompt-history integrity, or audit logging.

| Table | `anon` | `authenticated` Privileges | RLS Scope |
|---|---|---|---|
| `profiles` | None | `SELECT`, `UPDATE (full_name)` | Own row only (`id = auth.uid()`) |
| `documents` | None | `SELECT` | Owner, shared via `document_permissions`, or `admin` |
| `document_permissions` | None | `SELECT` | Target `user_id`, `granted_by`, or `admin` |
| `document_chunks` | None | `SELECT` | Authorized on parent `documents` **AND** `documents.status = 'ready'` |
| `ingestion_jobs` | None | `SELECT` | Parent document `owner_id` or `admin` |
| `conversations` | None | `SELECT`, `INSERT`, `UPDATE (title)`, `DELETE` | Own row only (`user_id = auth.uid()`) |
| `messages` | None | `SELECT` | Parent `conversations.user_id = auth.uid()` |
| `audit_logs` | None | `SELECT` | `admin` only (`profiles.role = 'admin'`) |

### 4.2 Document Permissions (`document_permissions`)
- **How owners grant and revoke access:** Document owners and admins manage sharing exclusively via FastAPI endpoints (e.g., `GET/POST/PATCH/DELETE /api/v1/documents/{document_id}/permissions`), which execute DB writes using `service_role` and write `audit_logs` atomically.
- **Database constraints & triggers:**
  - `uq_document_permissions_doc_user` prevents duplicate `(document_id, user_id)` rows.
  - `chk_document_permissions_no_self_grant` (`user_id <> granted_by`) prevents users from granting themselves access.
  - `trg_document_permissions_validate_write` prevents granting permissions to `documents.owner_id`.
- **Non-recursive RLS:** `document_permissions` `SELECT` policy intentionally avoids querying `public.documents` to prevent circular RLS recursion (`documents -> document_permissions -> documents`). Owners view all shares on their documents through the FastAPI permissions endpoint (`service_role` after owner check).
- **Required FastAPI authorization checks for sharing endpoints:**
  1. Verify caller's Supabase JWT and load caller `profiles` row (`id`, `role`).
  2. Load target `documents` row (`id`, `owner_id`, `status`). Return `404` if missing.
  3. Authorize: allow **only** if `document.owner_id == caller.id` or `caller.role == 'admin'`. Ordinary `'read'`, `'write'`, or `'admin'` collaborators cannot manage sharing unless explicitly elevated by policy, and non-owners/non-admins receive `403 Forbidden`.
  4. Validate target user: verify `target_user_id` exists in `public.profiles`, `target_user_id != caller.id`, and `target_user_id != document.owner_id`.
  5. Set `granted_by = caller.id` server-side (never accept `granted_by` from request body).
  6. Validate `permission_level in {'read', 'write', 'admin'}` (reject invalid or duplicate grants cleanly with `409 Conflict` or intentional upsert via `PATCH`).
  7. Record `document.permission_granted`, `document.permission_updated`, or `document.permission_revoked` in `audit_logs` in the same operation.

### 4.3 Document Status Lifecycle (`documents.status`)
- **No arbitrary client status modification:** `authenticated` has no `INSERT`, `UPDATE`, or `DELETE` privilege on `public.documents`. Neither employees nor `'write'` collaborators can set `status = 'ready'`, `'failed'`, or `'archived'` directly via Supabase PostgREST.
- **Allowed state transitions (enforced by `trg_documents_validate_status_transition` on `INSERT` and `UPDATE`):**
  - On `INSERT`: must start as `'pending'` (rejects direct insertion into `'ready'`, `'processing'`, `'failed'`, or `'archived'`).
  - `pending` -> `processing` | `failed` | `archived` (cannot jump directly to `ready`)
  - `processing` -> `ready` | `failed` | `pending` | `archived`
  - `ready` -> `pending` (explicit re-index) | `archived`
  - `failed` -> `pending` | `processing` | `archived`
  - `archived` -> `pending` (unarchive requires re-verification/re-ingestion; cannot jump directly to `ready`)
- **Role restrictions in FastAPI:**
  - `pending -> processing -> ready | failed`: trusted ingestion worker (`service_role`) only.
  - `-> archived` and `archived -> pending` (or `ready -> pending` re-index): document `owner_id` or `profiles.role = 'admin'` only via FastAPI. Collaborators (`'write'`) cannot archive or alter processing status.
- **RAG exclusion:** `document_chunks_select_authorized` requires `d.status = 'ready'`, blocking `pending`, `processing`, `failed`, and `archived` documents at the database RLS layer as well as in FastAPI retrieval queries.

### 4.4 Profile Security & Provisioning (`profiles`)
- **No self-assigned admin roles:** `INSERT`, `UPDATE`, and `DELETE` on `public.profiles` are revoked from `authenticated` except `UPDATE (full_name)`. Client-supplied `raw_user_meta_data` in Supabase Auth must **never** be trusted for `role`.
- **Recommended provisioning strategy:**
  1. **Admin-provisioned / invite-only (recommended for pharma):** Disable open self-signup in Supabase Auth. Admins create/invite users via FastAPI (`POST /api/v1/admin/users`), which creates the `auth.users` account via Supabase Auth Admin API, inserts `public.profiles` via `service_role` with an explicit validated role (default `'employee'`), and emits an `audit_logs` entry.
  2. **If SSO / self-signup is enabled:** Keep `INSERT` revoked on `public.profiles` and have FastAPI's onboarding/session bootstrap endpoint provision the missing `public.profiles` row via `service_role` with hardcoded `role = 'employee'` (never reading `role` from request input or `user_metadata`).
- **Admin listing & management without recursive RLS:**
  - `profiles_select_own` strictly checks `id = auth.uid()` and never self-queries `public.profiles`. That prevents infinite RLS recursion when `documents`, `document_chunks`, `document_permissions`, `ingestion_jobs`, and `audit_logs` policies check `profiles.role = 'admin'`, and prevents ordinary employees from enumerating colleague profiles via PostgREST.
  - Admins list users (`GET /api/v1/admin/users`) and update roles (`PATCH /api/v1/admin/users/{id}/role`) exclusively through FastAPI endpoints that verify `caller.role == 'admin'` first, query/update `public.profiles` with `service_role`, prevent removing the last remaining admin, and log `profile.role_updated` in `audit_logs`.
  - When an employee shares a document, FastAPI should resolve the recipient server-side (e.g., exact email lookup or scoped directory endpoint) rather than exposing full `profiles` table reads to employees.

### 4.5 RAG Access Control & Safe `service_role` Usage
Because FastAPI uses `SUPABASE_SERVICE_ROLE_KEY` (which bypasses RLS), every retrieval path **must** re-enforce authorization in SQL/RPC **before** chunks are returned or sent to the LLM:
1. **Authenticate caller:** Validate the Supabase JWT on every request and resolve `caller_id` (`sub`) and `caller_role` from `public.profiles` (fail closed if missing or inactive/banned).
2. **Mandatory pre-LLM filter conditions:** Every vector/hybrid retrieval query joining `public.document_chunks dc` and `public.documents d` **must** enforce:
   - `d.status = 'ready'` (excludes `pending`, `processing`, `failed`, `archived`)
   - AND authorization:
     - If `caller_role == 'admin'`: allowed across `'ready'` documents (still enforce explicit document scope if user selected specific documents).
     - Otherwise (`'employee'`):
       ```sql
       d.owner_id = :caller_id
       OR EXISTS (
           SELECT 1
           FROM public.document_permissions dp
           WHERE dp.document_id = d.id
             AND dp.user_id = :caller_id
       )
       ```
3. **Never filter post-retrieval:** Authorization and `d.status = 'ready'` **must** execute inside the retrieval query (never fetch top-K globally and filter in Python, which causes authorization leakage and missing results, and never send unauthorized chunks to an LLM prompt or reranker).
4. **Safe `service_role` boundaries:**
   - Never use `service_role` for unauthenticated routes or without an explicit `caller_id`/`caller_role` authorization gate.
   - Never expose `SUPABASE_SERVICE_ROLE_KEY` in frontend bundles, client responses, or logs.
   - Keep `conversations` and `messages` queries in FastAPI strictly filtered by `user_id = :caller_id`.
   - Use FastAPI (`service_role`) to write both `'user'` and `'assistant'` rows in `public.messages` so clients cannot inject forged `'system'` or `'assistant'` messages into conversation history.

### 4.6 Audit Logging (`audit_logs`)
- **Immutability:** `INSERT`, `UPDATE`, `DELETE`, and `TRUNCATE` are revoked from `PUBLIC`, `anon`, and `authenticated`; `UPDATE`, `DELETE`, and `TRUNCATE` are also revoked from `service_role`. Only `admin` (`profiles.role = 'admin'`) can `SELECT`. `trg_audit_logs_immutable` and `trg_audit_logs_no_truncate` block `DELETE`, `TRUNCATE`, and payload/timestamp `UPDATE`s even by `service_role`, permitting `actor_id -> NULL` updates only after the referenced `profiles` row no longer exists (`ON DELETE SET NULL`).
- **Mandatory auditable events (generated by FastAPI / worker via `service_role`):**
  - `document.uploaded` / `document.created` (`resource_type = 'document'`)
  - `document.metadata_updated` (e.g., title edits)
  - `document.status_changed` (transitions including `ready`, `failed`, `archived`, `unarchived`)
  - `document.downloaded` / `document.signed_url_issued`
  - `document.deleted`
  - `document.permission_granted`, `document.permission_updated`, `document.permission_revoked` (`resource_type = 'document_permission'` or `'document'`)
  - `profile.provisioned`, `profile.role_updated`, `profile.deactivated` (`resource_type = 'profile'`)
  - `admin.audit_logs_viewed` / `admin.users_listed` (administrative inspection events)
  - `rag.query_executed` (user ID, conversation ID, referenced `document_id` list — never log raw secrets/keys)

---

## 5. Required Supabase Setup

1. **Auth settings:** Disable open self-signup for admin-provisioned pharma deployments (or enforce FastAPI `service_role` onboarding with hardcoded `role = 'employee'`).
2. **Storage bucket:** Create a **private** Supabase Storage bucket (e.g., `pharma-documents`) with no public access and strict Storage RLS (or backend-only signed URLs) matching `documents` ownership/sharing rules.
3. **Secrets hygiene:** Keep `SUPABASE_SERVICE_ROLE_KEY` exclusively in backend environment configuration (`backend/.env` locally, secret manager in cloud hosting). Never expose it in frontend `VITE_*` variables, client code, or API responses.

---

## 6. Safe Migration Execution & Staging Verification Steps

1. Complete the **Pre-Migration Backup Procedure** (Section 7) before running any migration.
2. Verify `pgcrypto` and `vector` extension placement (`SELECT extname, extnamespace::regnamespace, extversion FROM pg_extension WHERE extname IN ('pgcrypto', 'vector');`).
3. Run `001_initial_schema.sql`, then `002_finalize_embedding_dimension.sql`, then `003_atomic_ingestion_and_retry_rpcs.sql`, then `004_embedding_rpc_and_vector_search.sql` against **staging** first. Each migration file must execute as a **single PostgreSQL transaction** using a fail-fast runner such as `psql -v ON_ERROR_STOP=1` (or an equivalent runner that preserves the file's explicit `BEGIN; ... COMMIT;` boundaries). **Do not** use statement-splitting or autocommit runners that strip or ignore `BEGIN`/`COMMIT` boundaries, as doing so breaks atomicity and causes `SET LOCAL` / `LOCK TABLE` in `002` to misbehave or fail. Note: if rebuilding the HNSW index on a large populated production table in a future migration, use `CREATE INDEX CONCURRENTLY` outside a transaction block.
4. Execute **live database verification** in staging (static review alone does not prove runtime behavior):
   - Confirm all 8 tables, constraints (including `chk_document_chunks_embedding_model_sync`), triggers, and indexes (including `idx_document_chunks_embedding_hnsw`) exist.
   - Confirm `document_chunks.embedding` is `extensions.vector(1024)` and `pg_tables.rowsecurity = true` for all 8 tables.
   - Run automated SQL/JWT tests as `anon`, `employee` (non-owner), `owner`, `shared_read`, `shared_write`, and `admin` verifying:
     - `anon` is denied on all 8 tables.
     - `employee` cannot `UPDATE (role)` on `profiles`, cannot `INSERT/UPDATE/DELETE` `documents`, `document_permissions`, `document_chunks`, `ingestion_jobs`, `messages`, or `audit_logs`.
     - `document_chunks` `SELECT` returns zero rows when `documents.status IN ('pending', 'processing', 'failed', 'archived')`.
     - `trg_documents_validate_status_transition` rejects invalid transitions (e.g., `pending -> ready`, `archived -> ready`).
     - `chk_document_permissions_no_self_grant` and `trg_document_permissions_validate_write` reject self-grants and owner-grants.
     - `trg_audit_logs_immutable` rejects `UPDATE` and `DELETE` on `audit_logs`.
5. Verify FastAPI endpoints (once implemented in `backend/app/`) enforce all authorization, status, RAG pre-filtering, and audit-logging rules above before production deployment.

---

## 7. Pre-Migration Backup Procedure (Before Staging or Production Runs)

1. **Confirm Target Project & Environment:** Explicitly verify the target Supabase project reference, database host, and environment (`staging` vs `production`) before connecting or executing any SQL so migrations are never applied to an unintended environment.
2. **Create a Recoverable Backup/Snapshot:**
   - Use a backup/snapshot method supported by the configured Supabase plan or PostgreSQL hosting tier (for example, Supabase automated backups, Point-in-Time Recovery (PITR), or a manual snapshot/branch where available).
   - **Plan limitation note:** Backup cadence, manual snapshot triggers, and PITR availability vary by Supabase plan—do **not** assume PITR or on-demand snapshots are enabled without checking the target project's backup settings first.
3. **Alternative Logical Backup (`pg_dump`) & Limitations:**
   - Where platform snapshots/PITR are unavailable or an extra portable copy is needed, take a custom-format logical backup (`pg_dump -Fc`) before running migrations.
   - **Known limitations of logical backups:**
     - Dumping only `public` excludes Supabase-managed `auth.users`, `storage` metadata/objects, and Supabase project/Auth settings; restoring `public.profiles` requires matching `auth.users` IDs due to `profiles.id -> auth.users(id)`.
     - Restoring `extensions`, `vector`, and `pgcrypto` objects requires appropriate privileges on the target database, and logical restores are slower than physical snapshots on large vector tables.
4. **Record Backup & Migration Metadata:** Log the backup ID/file name, exact timestamp (UTC), target project ref, and planned migration files (`001_initial_schema.sql`, `002_finalize_embedding_dimension.sql`) in the deployment record.
5. **Verify Backup Availability & Restore Readiness:** Confirm the backup/snapshot completed without errors, verify its artifact/entry is visible and accessible, and confirm the team knows the exact restore workflow before running DDL.

---

## 8. Migration Failure & Recovery Procedure

### 8.1 Failure Before `COMMIT`
- Both `001_initial_schema.sql` and `002_finalize_embedding_dimension.sql` wrap all statements inside explicit `BEGIN; ... COMMIT;` boundaries (`002` also sets `SET LOCAL lock_timeout = '5s';` at transaction start and acquires `ACCESS EXCLUSIVE` on `public.document_chunks` after verifying the table exists).
- When executed as a single PostgreSQL transaction (for example, via `psql -v ON_ERROR_STOP=1` and not a statement-splitting/autocommit runner), any error before `COMMIT`—such as a missing table/extension, `pgvector < 0.5.0`, non-1024-dim existing vectors, lock timeout, or syntax error—puts the current transaction into an **aborted state**. PostgreSQL ignores subsequent statements until the transaction ends, and rollback occurs when the transaction ends via `ROLLBACK` (or `COMMIT` on the aborted transaction), leaving the database unchanged.
- **Action:** Inspect the error, resolve the failing precondition (for example, extension schema placement or active lock holder), and retry the failed migration in a **fresh transaction** (`002_finalize_embedding_dimension.sql` is idempotent and safe to retry in a fresh transaction after correcting the failure cause).

### 8.2 Failure After `001` Commits, Before `002` Completes
- If `001_initial_schema.sql` has already committed and `002_finalize_embedding_dimension.sql` fails before `COMMIT`, `002` rolls back automatically while the `001` baseline schema remains intact (`document_chunks.embedding` stays untyped `extensions.vector`, no `embedding_model` column or HNSW index is added).
- **Action:** Do **not** tear down `001` unless abandoning the deployment. Resolve the precondition blocking `002` (such as `vector` extension version/schema, lock contention, or incompatible pre-existing vectors) and re-run `002_finalize_embedding_dimension.sql`. If abandoning the release altogether, restore from the verified pre-migration backup.

### 8.3 Failure or Regression Discovered After Both `001` and `002` Commit
- **Why post-`COMMIT` rollback is not automatic:** Once `COMMIT` succeeds, all tables, triggers, `extensions.vector(1024)` conversion, `'unknown-pre-002'` provenance backfill, constraints, and `idx_document_chunks_embedding_hnsw` are durable in PostgreSQL WAL; PostgreSQL has no automatic undo after commit.
- **Why manual `DROP TABLE` / `DELETE` is not a safe default rollback strategy:**
  - Manually dropping tables or deleting rows discards any post-migration data, triggers destructive `ON DELETE CASCADE` chains (`documents` -> `document_permissions`/`document_chunks`/`ingestion_jobs`, `conversations` -> `messages`), or fails mid-way on `ON DELETE RESTRICT` foreign keys (`documents.owner_id`, `document_permissions.granted_by`) and `audit_logs` immutability triggers (`trg_audit_logs_immutable`, `trg_audit_logs_no_truncate`).
  - Manual teardown also risks leaving drifted privileges, helper functions, extension state, or orphaned files in Supabase Storage.
- **Safe Recovery Action:**
  1. Pause API traffic and any ingestion workers.
  2. Restore the database to the **verified pre-migration backup/snapshot** (or PITR point prior to migration execution), or recreate the staging environment from the pre-migration backup.

---

## 9. Post-Restore Verification Checklist

After any backup or snapshot restoration, verify the database matches the intended baseline state before re-enabling traffic:

1. **Expected Tables & Columns:** Confirm the expected `public` tables (`profiles`, `documents`, `document_permissions`, `document_chunks`, `ingestion_jobs`, `conversations`, `messages`, `audit_logs`) and column definitions match the restored baseline (including whether `002` columns/types—`extensions.vector(1024)` and `embedding_model`—should be present or absent at the restored point).
2. **`pgvector` & `pgcrypto` Extensions & Schema:** Query `pg_extension` joined with `pg_namespace` to confirm `pgcrypto` and `vector` exist in `extensions` and `vector` satisfies version expectations (`>= 0.5.0` for HNSW; `>= 0.8.0` for `hnsw.iterative_scan`).
3. **RLS Policies & Grants:** Confirm `pg_tables.rowsecurity = true` on all `public` tables, `PUBLIC` and `anon` have zero table/function privileges, and `authenticated` and `service_role` grants and RLS policies match the expected baseline.
4. **Triggers & Constraints:** Confirm all expected triggers (`trg_*_set_updated_at`, `trg_documents_validate_status_transition`, `trg_document_permissions_validate_write`, `trg_audit_logs_immutable`, `trg_audit_logs_no_truncate`) and `CHECK` / `UNIQUE` / `FOREIGN KEY` constraints exist and are active.
5. **HNSW Index State:** If restored to a post-`002` state, verify `idx_document_chunks_embedding_hnsw` exists (`USING hnsw` with `extensions.vector_cosine_ops`) and `pg_index.indisvalid = true`. If restored to a pre-`002` state, confirm no leftover invalid/partial vector index remains.
6. **Application Connectivity & Integration Alignment:** Verify FastAPI (`backend`) connects cleanly using configured environment credentials (never exposing secrets), `/health` responds normally, and `public.profiles` remains consistent with `auth.users` and private Storage bucket state.

# Pharma Document Intelligence Backend

FastAPI backend for Phase 2 core document management and Phase 3 AI embeddings (`voyage-4-large`, 1024-dim), permission-filtered `pgvector` similarity search, and grounded RAG Q&A with verified citations.

> **LLM Provider Note:** Phase 3 implements a provider-agnostic `LLMProviderProtocol` (`OpenAICompatibleLLMProvider` + fail-closed `UnconfiguredLLMProvider`). No hosted LLM vendor or API key is assumed; configure `LLM_PROVIDER`, `LLM_MODEL`, and `LLM_API_KEY` before enabling grounded answer synthesis on retrieved chunks.

---

## 1. Architecture Overview

- `app/core/`: Pydantic `Settings` (`config.py`), domain exceptions (`exceptions.py`), cached Supabase JWT verifier (`security.py`), service-role client & idempotent private storage wrapper (`supabase.py`).
- `app/models/` & `app/schemas/`: Domain enums/dataclasses and Pydantic request/response models.
- `app/repositories/`: Service-role PostgREST/RPC repositories (`profiles`, `documents`, `permissions`, `chunks`, `ingestion_jobs`, `audit_logs`).
- `app/services/`: Business logic, embeddings, LLM abstraction, and RAG (`audit.py`, `extraction.py`, `embeddings.py`, `llm.py`, `documents.py`, `admin.py`, `rag.py`).
- `app/workers/`: Database-backed ingestion queue worker with Voyage AI embeddings (`ingestion_worker.py`).
- `app/api/v1/`: FastAPI dependencies and `/api/v1` endpoints (`auth`, `admin`, `documents`, `rag`).

---

## 2. Environment Setup

1. Ensure Python 3.11+ and the virtual environment in `backend/.venv` are active:
   ```powershell
   cd backend
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. Copy `backend/.env.example` to `backend/.env` and fill in your Supabase project values (never commit `backend/.env`):
   - `SUPABASE_URL` (required in `production` for issuer/JWKS verification)
   - `SUPABASE_ANON_KEY`
   - `SUPABASE_SERVICE_ROLE_KEY` (backend-only; never expose to frontend)
   - `SUPABASE_JWT_SECRET` (optional HS256 fallback; asymmetric JWKS is loaded from `SUPABASE_URL/auth/v1/.well-known/jwks.json`)
   - `SUPABASE_STORAGE_BUCKET` (private bucket, default `pharma-documents`)
   - `VOYAGE_API_KEY` (required for ingestion worker document embeddings and RAG search/chat query embeddings)
   - `LLM_PROVIDER` / `LLM_MODEL` / `LLM_API_KEY` / `LLM_BASE_URL` (optional while unconfigured; required for RAG answer synthesis when chunks are retrieved)
3. Apply database migrations in `backend/migrations/` in exact order against your Supabase PostgreSQL instance as documented in [migrations/README.md](migrations/README.md):
   1. `001_initial_schema.sql`
   2. `002_finalize_embedding_dimension.sql`
   3. `003_atomic_ingestion_and_retry_rpcs.sql` (adds atomic `service_role` RPCs for `retry_failed_document_ingestion`, `replace_document_chunks`, and `append_document_chunks`)
   4. `004_embedding_rpc_and_vector_search.sql` (updates chunk RPCs to persist `extensions.vector(1024)` + `embedding_model` and adds permission-filtered `match_document_chunks`)

---

## 3. Security Controls & Operational Behavior

- **JWKS Caching & Error Behavior:** `get_jwt_verifier` reuses a cached `SupabaseJWTVerifier` across requests with `PyJWKClient(cache_keys=True, cache_jwk_set=True)`, bounded by `JWKS_CACHE_TTL_SECONDS` (default `300s`) and `JWKS_TIMEOUT_SECONDS` (default `5.0s`). Unknown/forged `kid` (`PyJWKClientError`), expired, or malformed JWTs return `401`; transient JWKS network failures (`PyJWKClientConnectionError`) return `503` without exposing upstream details or tokens. In `APP_ENV=production`, `SUPABASE_URL` is mandatory even when `HS256` is enabled.
- **Admin Audit Behavior:** `require_admin` records `auth.forbidden` in `audit_logs` when an employee calls admin routes; if audit persistence fails transiently, the error is logged without secrets and `403 Forbidden` is still enforced.
- **Existence Concealment:** Unauthorized `GET /api/v1/documents/{id}` and `GET /api/v1/documents/{id}/download` requests log `auth.forbidden` and return `404` to reduce document-ID enumeration.
- **Retryable Deletion Saga:** `DELETE /api/v1/documents/{id}` archives the document first, cancels queued jobs, logs `document.delete_requested`, performs idempotent Storage deletion (treating missing objects as already deleted), deletes the DB row, and logs `document.deleted`. If Storage or DB deletion fails, the failure is logged as `document.delete_failed` and the document remains `archived` so deletion can be retried safely.
- **DOCX ZIP-Bomb Protection:** Both upload validation and DOCX extraction inspect ZIP archive metadata before opening `python-docx`, enforcing `DOCX_MAX_UNCOMPRESSED_BYTES` (default 50 MB), `DOCX_MAX_MEMBER_UNCOMPRESSED_BYTES` (default 20 MB), `DOCX_MAX_COMPRESSION_RATIO` (default `100.0`), `DOCX_MAX_ARCHIVE_ENTRIES` (default `2000`), and rejecting path-traversal entry names.
- **Permission-Filtered Vector Search & Grounded RAG (`/api/v1/rag/*`):**
  - Query embeddings use Voyage AI `voyage-4-large` with `input_type="query"` (document chunks use `input_type="document"`), validated to 1024 finite dimensions.
  - `match_document_chunks` enforces `documents.status = 'ready'` and `admin` / `owner_id` / `document_permissions` authorization inside PostgreSQL **before** ranking or returning chunks to the LLM.
  - Citations map 1:1 to retrieved chunks (PDF page numbers; DOCX section and paragraph ranges without inventing page numbers), out-of-range markers are stripped, and empty retrieval returns an insufficient-evidence response without invoking the LLM.
  - `conversations` and `messages` are strictly isolated per `user_id`.

---

## 4. Running the API Server & Ingestion Worker

From `backend/`:

```powershell
# API server
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000

# Database-backed ingestion worker (no Redis required)
.\.venv\Scripts\python.exe -m app.workers.ingestion_worker
```

---

## 5. Running Automated Tests & Known Limitations

All unit tests mock Supabase, JWKS, and object storage in memory and do **not** connect to a live database.

From `backend/`:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

**Known limitations pending live Supabase staging verification:**
- Migration `004_embedding_rpc_and_vector_search.sql` has not yet been executed against staging (`001`, `002`, and `003` are verified on staging; `004` is pending deployment).
- Live Voyage AI (`VOYAGE_API_KEY`) and hosted LLM provider API calls, end-to-end `match_document_chunks` pgvector queries, Supabase Storage `storage3` calls, and live JWKS key rotation have not yet been executed against live external services.
- Hosted LLM vendor selection (`LLM_PROVIDER`, `LLM_MODEL`, `LLM_API_KEY`) remains unconfigured until explicitly chosen.
- `public.profiles` rows are assumed to be provisioned via the admin/onboarding workflow before login.

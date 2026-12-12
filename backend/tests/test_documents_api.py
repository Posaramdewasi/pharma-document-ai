"""Tests for document upload, ZIP-bomb blocking, deletion saga, permissions, and retries."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from io import BytesIO
from uuid import UUID, uuid4
import zipfile

import docx
from fastapi.testclient import TestClient
import jwt

from app.api.dependencies import (
    get_app_settings,
    get_audit_service,
    get_document_service,
    get_jwt_verifier,
    get_profile_repository,
)
from app.core.security import SupabaseJWTVerifier
from app.main import app
from app.models.domain import DocumentStatus, IngestionJobStatus, UserProfile, UserRole
from app.services.audit import AuditService
from app.services.documents import DocumentService
from app.services.extraction import DOCX_MIME_TYPE, PDF_MIME_TYPE
from tests.conftest import (
    InMemoryAuditRepo,
    InMemoryDocumentRepo,
    InMemoryJobRepo,
    InMemoryPermissionRepo,
    InMemoryProfileRepo,
    InMemoryStorage,
    make_test_settings,
)


def _token(user_id, secret: str) -> str:
    now = datetime.now(timezone.utc)
    return jwt.encode(
        {
            "sub": str(user_id),
            "aud": "authenticated",
            "iss": "https://test-project.supabase.co/auth/v1",
            "iat": int(now.timestamp()),
            "exp": int((now + timedelta(minutes=15)).timestamp()),
        },
        secret,
        algorithm="HS256",
    )


def _valid_docx_bytes() -> bytes:
    d = docx.Document()
    d.add_paragraph("GMP Batch SOP")
    buf = BytesIO()
    d.save(buf)
    return buf.getvalue()


def _zip_bomb_docx_bytes() -> bytes:
    buf = BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", "<Types/>")
        archive.writestr("word/document.xml", b"Z" * (3 * 1024 * 1024))
    return buf.getvalue()


def _setup_test_app():
    settings = make_test_settings()
    owner_id = uuid4()
    collab_id = uuid4()
    outsider_id = uuid4()
    admin_id = uuid4()

    profiles_repo = InMemoryProfileRepo(
        [
            UserProfile(id=owner_id, full_name="Owner", role=UserRole.EMPLOYEE),
            UserProfile(id=collab_id, full_name="Collaborator", role=UserRole.EMPLOYEE),
            UserProfile(id=outsider_id, full_name="Outsider", role=UserRole.EMPLOYEE),
            UserProfile(id=admin_id, full_name="Admin", role=UserRole.ADMIN),
        ]
    )
    docs_repo = InMemoryDocumentRepo()
    perms_repo = InMemoryPermissionRepo()
    jobs_repo = InMemoryJobRepo()
    storage = InMemoryStorage()
    audit_repo = InMemoryAuditRepo()
    audit = AuditService(audit_repo)
    doc_service = DocumentService(
        settings=settings,
        documents_repo=docs_repo,
        permissions_repo=perms_repo,
        jobs_repo=jobs_repo,
        profiles_repo=profiles_repo,
        storage=storage,
        audit=audit,
    )
    verifier = SupabaseJWTVerifier(settings)

    app.dependency_overrides[get_app_settings] = lambda: settings
    app.dependency_overrides[get_jwt_verifier] = lambda: verifier
    app.dependency_overrides[get_profile_repository] = lambda: profiles_repo
    app.dependency_overrides[get_audit_service] = lambda: audit
    app.dependency_overrides[get_document_service] = lambda: doc_service

    secret = settings.SUPABASE_JWT_SECRET.get_secret_value()
    tokens = {
        "owner": _token(owner_id, secret),
        "collab": _token(collab_id, secret),
        "outsider": _token(outsider_id, secret),
        "admin": _token(admin_id, secret),
    }
    ids = {
        "owner": owner_id,
        "collab": collab_id,
        "outsider": outsider_id,
        "admin": admin_id,
    }
    return TestClient(app, raise_server_exceptions=False), ids, tokens, docs_repo, jobs_repo, storage, audit_repo


def test_upload_validation_zip_bomb_and_partial_failure_rollbacks() -> None:
    """Invalid/ZIP-bomb uploads fail cleanly; DB, job, or audit failures compensate storage & DB."""
    client, _ids, tokens, docs_repo, jobs_repo, storage, audit_repo = _setup_test_app()
    try:
        # Invalid extension
        assert (
            client.post(
                "/api/v1/documents",
                files={"file": ("notes.txt", b"hello", "text/plain")},
                headers={"Authorization": f"Bearer {tokens['owner']}"},
            ).status_code
            == 400
        )

        # MIME mismatch
        assert (
            client.post(
                "/api/v1/documents",
                files={"file": ("sop.pdf", b"%PDF-1.4\n", "text/plain")},
                headers={"Authorization": f"Bearer {tokens['owner']}"},
            ).status_code
            == 400
        )

        # Empty upload
        assert (
            client.post(
                "/api/v1/documents",
                files={"file": ("sop.pdf", b"", PDF_MIME_TYPE)},
                headers={"Authorization": f"Bearer {tokens['owner']}"},
            ).status_code
            == 400
        )

        # Oversized upload (> 1 MB test cap)
        assert (
            client.post(
                "/api/v1/documents",
                files={"file": ("big.pdf", b"%PDF-1.4" + b"0" * (1024 * 1024 + 5), PDF_MIME_TYPE)},
                headers={"Authorization": f"Bearer {tokens['owner']}"},
            ).status_code
            == 400
        )

        # Malformed DOCX and DOCX ZIP bomb
        assert (
            client.post(
                "/api/v1/documents",
                files={"file": ("fake.docx", b"PK\x03\x04not-a-docx", DOCX_MIME_TYPE)},
                headers={"Authorization": f"Bearer {tokens['owner']}"},
            ).status_code
            == 400
        )
        bomb_resp = client.post(
            "/api/v1/documents",
            files={"file": ("bomb.docx", _zip_bomb_docx_bytes(), DOCX_MIME_TYPE)},
            headers={"Authorization": f"Bearer {tokens['owner']}"},
        )
        assert bomb_resp.status_code == 400

        # Storage failure -> 502, nothing in DB
        storage.fail_upload = True
        assert (
            client.post(
                "/api/v1/documents",
                files={"file": ("sop.docx", _valid_docx_bytes(), DOCX_MIME_TYPE)},
                headers={"Authorization": f"Bearer {tokens['owner']}"},
            ).status_code
            == 502
        )
        assert docs_repo.items == {}
        storage.fail_upload = False

        # DB failure cleans up uploaded object in private storage
        docs_repo.fail_on_create = True
        assert (
            client.post(
                "/api/v1/documents",
                files={"file": ("sop.docx", _valid_docx_bytes(), DOCX_MIME_TYPE)},
                headers={"Authorization": f"Bearer {tokens['owner']}"},
            ).status_code
            == 500
        )
        assert storage.objects == {}
        docs_repo.fail_on_create = False

        # Job enqueue failure compensates DB document AND storage
        jobs_repo.fail_on_create_queued = True
        assert (
            client.post(
                "/api/v1/documents",
                files={"file": ("sop.docx", _valid_docx_bytes(), DOCX_MIME_TYPE)},
                headers={"Authorization": f"Bearer {tokens['owner']}"},
            ).status_code
            == 500
        )
        assert docs_repo.items == {}
        assert storage.objects == {}
        jobs_repo.fail_on_create_queued = False

        # Audit insert failure compensates DB document, queued job, AND storage
        audit_repo.fail_on_action = "document.uploaded"
        assert (
            client.post(
                "/api/v1/documents",
                files={"file": ("sop.docx", _valid_docx_bytes(), DOCX_MIME_TYPE)},
                headers={"Authorization": f"Bearer {tokens['owner']}"},
            ).status_code
            == 500
        )
        assert docs_repo.items == {}
        assert storage.objects == {}
        audit_repo.fail_on_action = None

        # Valid DOCX upload -> 201 + pending + queued job + audit
        ok = client.post(
            "/api/v1/documents",
            files={"file": ("batch_sop.docx", _valid_docx_bytes(), DOCX_MIME_TYPE)},
            data={"title": "Batch Release SOP"},
            headers={"Authorization": f"Bearer {tokens['owner']}"},
        )
        assert ok.status_code == 201
        body = ok.json()
        assert body["status"] == "pending"
        assert body["title"] == "Batch Release SOP"
        assert "storage_path" not in body
        assert len(storage.objects) == 1
        assert any(e.action == "document.uploaded" for e in audit_repo.entries)
    finally:
        app.dependency_overrides.clear()


def test_document_sharing_outsider_concealment_and_write_boundaries() -> None:
    """Outsider reads return 404 (existence concealment) + audit; mutations return 403."""
    client, ids, tokens, _docs_repo, _jobs_repo, _storage, audit_repo = _setup_test_app()
    try:
        created = client.post(
            "/api/v1/documents",
            files={"file": ("sop.pdf", b"%PDF-1.4\n%%EOF", PDF_MIME_TYPE)},
            headers={"Authorization": f"Bearer {tokens['owner']}"},
        )
        doc_id = created.json()["id"]

        # Outsider read lookups return 404 (concealing document existence) while auditing
        assert (
            client.get(
                f"/api/v1/documents/{doc_id}",
                headers={"Authorization": f"Bearer {tokens['outsider']}"},
            ).status_code
            == 404
        )
        assert (
            client.get(
                f"/api/v1/documents/{doc_id}/download",
                headers={"Authorization": f"Bearer {tokens['outsider']}"},
            ).status_code
            == 404
        )
        assert (
            client.get(
                "/api/v1/documents",
                headers={"Authorization": f"Bearer {tokens['outsider']}"},
            ).json()["total"]
            == 0
        )

        # Outsider blocked from PATCH, archive, DELETE, permissions, and retry (403)
        assert (
            client.patch(
                f"/api/v1/documents/{doc_id}",
                json={"title": "Outsider Edit"},
                headers={"Authorization": f"Bearer {tokens['outsider']}"},
            ).status_code
            == 403
        )
        assert (
            client.post(
                f"/api/v1/documents/{doc_id}/archive",
                headers={"Authorization": f"Bearer {tokens['outsider']}"},
            ).status_code
            == 403
        )
        assert (
            client.delete(
                f"/api/v1/documents/{doc_id}",
                headers={"Authorization": f"Bearer {tokens['outsider']}"},
            ).status_code
            == 403
        )
        assert (
            client.get(
                f"/api/v1/documents/{doc_id}/permissions",
                headers={"Authorization": f"Bearer {tokens['outsider']}"},
            ).status_code
            == 403
        )
        assert (
            client.post(
                f"/api/v1/documents/{doc_id}/permissions",
                json={"user_id": str(ids["collab"]), "permission_level": "read"},
                headers={"Authorization": f"Bearer {tokens['outsider']}"},
            ).status_code
            == 403
        )
        assert (
            client.patch(
                f"/api/v1/documents/{doc_id}/permissions/{ids['collab']}",
                json={"permission_level": "write"},
                headers={"Authorization": f"Bearer {tokens['outsider']}"},
            ).status_code
            == 403
        )
        assert (
            client.delete(
                f"/api/v1/documents/{doc_id}/permissions/{ids['collab']}",
                headers={"Authorization": f"Bearer {tokens['outsider']}"},
            ).status_code
            == 403
        )
        assert (
            client.post(
                f"/api/v1/documents/{doc_id}/retry",
                headers={"Authorization": f"Bearer {tokens['outsider']}"},
            ).status_code
            == 403
        )

        # Owner cannot grant to self
        assert (
            client.post(
                f"/api/v1/documents/{doc_id}/permissions",
                json={"user_id": str(ids["owner"]), "permission_level": "read"},
                headers={"Authorization": f"Bearer {tokens['owner']}"},
            ).status_code
            == 400
        )

        # Grant read permission to collaborator
        grant_resp = client.post(
            f"/api/v1/documents/{doc_id}/permissions",
            json={"user_id": str(ids["collab"]), "permission_level": "read"},
            headers={"Authorization": f"Bearer {tokens['owner']}"},
        )
        assert grant_resp.status_code == 201

        # Duplicate grant -> 409
        assert (
            client.post(
                f"/api/v1/documents/{doc_id}/permissions",
                json={"user_id": str(ids["collab"]), "permission_level": "write"},
                headers={"Authorization": f"Bearer {tokens['owner']}"},
            ).status_code
            == 409
        )

        # Read collaborator can read metadata & get signed URL, but cannot edit title or share
        assert (
            client.get(
                f"/api/v1/documents/{doc_id}",
                headers={"Authorization": f"Bearer {tokens['collab']}"},
            ).status_code
            == 200
        )
        dl = client.get(
            f"/api/v1/documents/{doc_id}/download",
            headers={"Authorization": f"Bearer {tokens['collab']}"},
        )
        assert dl.status_code == 200
        assert "/sign/" in dl.json()["signed_url"]
        assert (
            client.patch(
                f"/api/v1/documents/{doc_id}",
                json={"title": "Hacked Title"},
                headers={"Authorization": f"Bearer {tokens['collab']}"},
            ).status_code
            == 403
        )

        # Upgrade collaborator to write -> can update title, still cannot archive/delete/share
        assert (
            client.patch(
                f"/api/v1/documents/{doc_id}/permissions/{ids['collab']}",
                json={"permission_level": "write"},
                headers={"Authorization": f"Bearer {tokens['owner']}"},
            ).status_code
            == 200
        )
        assert (
            client.patch(
                f"/api/v1/documents/{doc_id}",
                json={"title": "Updated SOP Title"},
                headers={"Authorization": f"Bearer {tokens['collab']}"},
            ).status_code
            == 200
        )
        assert (
            client.post(
                f"/api/v1/documents/{doc_id}/archive",
                headers={"Authorization": f"Bearer {tokens['collab']}"},
            ).status_code
            == 403
        )

        # Revoke permission -> collaborator loses read access (returns 404)
        assert (
            client.delete(
                f"/api/v1/documents/{doc_id}/permissions/{ids['collab']}",
                headers={"Authorization": f"Bearer {tokens['owner']}"},
            ).status_code
            == 204
        )
        assert (
            client.get(
                f"/api/v1/documents/{doc_id}",
                headers={"Authorization": f"Bearer {tokens['collab']}"},
            ).status_code
            == 404
        )

        # Admin can list all docs and delete
        assert (
            client.get(
                "/api/v1/documents",
                headers={"Authorization": f"Bearer {tokens['admin']}"},
            ).json()["total"]
            == 1
        )
        assert (
            client.delete(
                f"/api/v1/documents/{doc_id}",
                headers={"Authorization": f"Bearer {tokens['admin']}"},
            ).status_code
            == 204
        )

        actions = {e.action for e in audit_repo.entries}
        assert {
            "document.uploaded",
            "document.permission_granted",
            "document.permission_updated",
            "document.permission_revoked",
            "document.metadata_updated",
            "document.signed_url_issued",
            "document.delete_requested",
            "document.deleted",
            "auth.forbidden",
        }.issubset(actions)
    finally:
        app.dependency_overrides.clear()


def test_deletion_saga_handles_storage_db_and_audit_failures_safely() -> None:
    """Archive-first deletion preserves DB on storage error and retries idempotently."""
    client, _ids, tokens, docs_repo, _jobs_repo, storage, audit_repo = _setup_test_app()
    try:
        created = client.post(
            "/api/v1/documents",
            files={"file": ("saga.docx", _valid_docx_bytes(), DOCX_MIME_TYPE)},
            headers={"Authorization": f"Bearer {tokens['owner']}"},
        )
        doc_id = created.json()["id"]
        doc_uuid = UUID(doc_id)

        # 1. Storage failure preserves archived DB row and records delete_failed (never deleted!)
        storage.fail_delete = True
        fail_storage_resp = client.delete(
            f"/api/v1/documents/{doc_id}",
            headers={"Authorization": f"Bearer {tokens['owner']}"},
        )
        assert fail_storage_resp.status_code == 502
        preserved = docs_repo.get_by_id(doc_uuid)
        assert preserved is not None and preserved.status == DocumentStatus.ARCHIVED
        assert len(storage.objects) == 1
        assert any(e.action == "document.delete_failed" for e in audit_repo.entries)
        assert not any(e.action == "document.deleted" for e in audit_repo.entries)
        assert all("storage_path" not in e.metadata for e in audit_repo.entries)
        storage.fail_delete = False

        # 2. DB delete failure after storage delete keeps retryability and records delete_failed
        docs_repo.fail_on_delete = True
        fail_db_resp = client.delete(
            f"/api/v1/documents/{doc_id}",
            headers={"Authorization": f"Bearer {tokens['owner']}"},
        )
        assert fail_db_resp.status_code == 500
        assert docs_repo.get_by_id(doc_uuid) is not None
        assert storage.objects == {}
        assert not any(e.action == "document.deleted" for e in audit_repo.entries)
        docs_repo.fail_on_delete = False

        # 3. Retry when storage object is already absent succeeds idempotently
        retry_ok = client.delete(
            f"/api/v1/documents/{doc_id}",
            headers={"Authorization": f"Bearer {tokens['owner']}"},
        )
        assert retry_ok.status_code == 204
        assert docs_repo.get_by_id(doc_uuid) is None
        assert any(e.action == "document.deleted" for e in audit_repo.entries)

        # 4. Audit failure is never silently swallowed
        created2 = client.post(
            "/api/v1/documents",
            files={"file": ("saga2.docx", _valid_docx_bytes(), DOCX_MIME_TYPE)},
            headers={"Authorization": f"Bearer {tokens['owner']}"},
        )
        doc2_id = created2.json()["id"]
        audit_repo.fail_on_action = "document.delete_requested"
        audit_fail_resp = client.delete(
            f"/api/v1/documents/{doc2_id}",
            headers={"Authorization": f"Bearer {tokens['owner']}"},
        )
        assert audit_fail_resp.status_code == 500
        assert docs_repo.get_by_id(UUID(doc2_id)) is not None
        assert len(storage.objects) == 1
    finally:
        app.dependency_overrides.clear()


def test_ingestion_status_and_retry_failure_rollback() -> None:
    """Retry rolls back pending status if job enqueue fails and rejects non-failed docs."""
    client, _ids, tokens, docs_repo, jobs_repo, _storage, audit_repo = _setup_test_app()
    try:
        created = client.post(
            "/api/v1/documents",
            files={"file": ("sop.docx", _valid_docx_bytes(), DOCX_MIME_TYPE)},
            headers={"Authorization": f"Bearer {tokens['owner']}"},
        )
        doc_id = created.json()["id"]
        doc_uuid = UUID(doc_id)

        # Cannot retry while pending/queued
        assert (
            client.post(
                f"/api/v1/documents/{doc_id}/retry",
                headers={"Authorization": f"Bearer {tokens['owner']}"},
            ).status_code
            == 409
        )

        # Simulate failed job & failed document
        job = jobs_repo.get_latest_for_document(doc_uuid)
        assert job is not None
        claimed = jobs_repo.try_claim_job(job)
        assert claimed is not None
        jobs_repo.mark_failed(
            claimed.id,
            error_message="Transient error",
            next_retry_at=None,
            expected_status=IngestionJobStatus.PROCESSING,
        )
        docs_repo.update_status(doc_uuid, DocumentStatus.FAILED)

        # Outsider cannot inspect status
        assert (
            client.get(
                f"/api/v1/documents/{doc_id}/status",
                headers={"Authorization": f"Bearer {tokens['outsider']}"},
            ).status_code
            == 403
        )

        # If create_queued fails during retry, status rolls back to failed (not stuck pending!)
        jobs_repo.fail_on_create_queued = True
        assert (
            client.post(
                f"/api/v1/documents/{doc_id}/retry",
                headers={"Authorization": f"Bearer {tokens['owner']}"},
            ).status_code
            == 500
        )
        assert docs_repo.get_by_id(doc_uuid).status == DocumentStatus.FAILED
        jobs_repo.fail_on_create_queued = False

        # Subsequent retry succeeds cleanly
        retry_resp = client.post(
            f"/api/v1/documents/{doc_id}/retry",
            headers={"Authorization": f"Bearer {tokens['owner']}"},
        )
        assert retry_resp.status_code == 200
        assert retry_resp.json()["document_status"] == "pending"
        assert retry_resp.json()["job"]["status"] == "queued"

        # Concurrent retry while active job exists -> 409
        assert (
            client.post(
                f"/api/v1/documents/{doc_id}/retry",
                headers={"Authorization": f"Bearer {tokens['owner']}"},
            ).status_code
            == 409
        )
        assert any(e.action == "document.ingestion_retried" for e in audit_repo.entries)
    finally:
        app.dependency_overrides.clear()

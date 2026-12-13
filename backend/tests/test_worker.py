"""Tests for IngestionWorker claiming, retries, archival races, and atomic RPC repos."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

import docx
import httpx
import pytest

from app.core.exceptions import (
    ConflictError,
    EmbeddingError,
    InvalidStateTransitionError,
    NotFoundError,
    ServiceConfigurationError,
)
from app.models.domain import (
    DocumentStatus,
    IngestionJobRecord,
    IngestionJobStatus,
    PreparedChunk,
    UserRole,
)
from app.repositories.audit_logs import SupabaseAuditLogRepository
from app.repositories.chunks import SupabaseDocumentChunkRepository
from app.repositories.documents import SupabaseDocumentRepository
from app.repositories.ingestion_jobs import SupabaseIngestionJobRepository
from app.services.audit import AuditService
from app.services.extraction import DOCX_MIME_TYPE, PDF_MIME_TYPE
from app.workers.ingestion_worker import IngestionWorker
from tests.conftest import (
    FakeEmbeddingService,
    InMemoryAuditRepo,
    InMemoryChunkRepo,
    InMemoryDocumentRepo,
    InMemoryJobRepo,
    InMemoryStorage,
    make_test_settings,
    unit_vector_1024,
)


def _valid_docx_bytes(text: str = "Pharmacopeia USP <788> particulate matter test.") -> bytes:
    d = docx.Document()
    d.add_paragraph("1. Procedure", style="Heading 1")
    d.add_paragraph(text)
    buf = BytesIO()
    d.save(buf)
    return buf.getvalue()


def _create_worker(
    *,
    docs_repo: InMemoryDocumentRepo,
    chunks_repo: InMemoryChunkRepo,
    jobs_repo: InMemoryJobRepo,
    storage: InMemoryStorage,
    audit_repo: InMemoryAuditRepo,
    embedding_service: FakeEmbeddingService | None = None,
) -> IngestionWorker:
    return IngestionWorker(
        settings=make_test_settings(),
        documents_repo=docs_repo,
        chunks_repo=chunks_repo,
        jobs_repo=jobs_repo,
        storage=storage,
        audit=AuditService(audit_repo),
        embedding_service=embedding_service or FakeEmbeddingService(),
    )


def test_worker_processes_docx_and_prevents_duplicate_claims() -> None:
    """Worker claims queued job once, embeds chunks with voyage-4-large, and marks ready."""
    docs_repo = InMemoryDocumentRepo()
    chunks_repo = InMemoryChunkRepo()
    jobs_repo = InMemoryJobRepo()
    storage = InMemoryStorage()
    audit_repo = InMemoryAuditRepo()

    doc_id = uuid4()
    owner_id = uuid4()
    path = f"{owner_id}/{doc_id}/sop.docx"
    storage.upload(path, _valid_docx_bytes(), DOCX_MIME_TYPE)
    docs_repo.create(
        document_id=doc_id,
        owner_id=owner_id,
        title="USP 788 SOP",
        original_filename="sop.docx",
        storage_path=path,
        mime_type=DOCX_MIME_TYPE,
        file_size=len(storage.objects[path][0]),
    )
    jobs_repo.create_queued(doc_id)

    worker_a = _create_worker(
        docs_repo=docs_repo,
        chunks_repo=chunks_repo,
        jobs_repo=jobs_repo,
        storage=storage,
        audit_repo=audit_repo,
    )
    worker_b = _create_worker(
        docs_repo=docs_repo,
        chunks_repo=chunks_repo,
        jobs_repo=jobs_repo,
        storage=storage,
        audit_repo=audit_repo,
    )

    result_a = worker_a.run_once()
    result_b = worker_b.run_once()

    assert result_a is not None and result_a.status == IngestionJobStatus.SUCCEEDED
    assert result_b is None
    assert docs_repo.get_by_id(doc_id).status == DocumentStatus.READY

    persisted_chunks = chunks_repo.list_for_document(doc_id)
    assert len(persisted_chunks) >= 1
    assert all(c.embedding_model == "voyage-4-large" for c in persisted_chunks)
    assert all(c.embedding is not None and len(c.embedding) == 1024 for c in persisted_chunks)
    assert all(c.page_number is None for c in persisted_chunks)


def test_worker_cancels_when_document_archived_before_chunk_write() -> None:
    """If a document is archived mid-extraction, worker cancels without writing chunks or ready."""
    docs_repo = InMemoryDocumentRepo()
    chunks_repo = InMemoryChunkRepo()
    jobs_repo = InMemoryJobRepo()

    class _ArchivingOnDownloadStorage(InMemoryStorage):
        def download(self, path: str) -> bytes:
            data = super().download(path)
            docs_repo.update_status(doc_id, DocumentStatus.ARCHIVED)
            return data

    storage = _ArchivingOnDownloadStorage()
    audit_repo = InMemoryAuditRepo()

    doc_id = uuid4()
    owner_id = uuid4()
    path = f"{owner_id}/{doc_id}/sop.docx"
    storage.upload(path, _valid_docx_bytes(), DOCX_MIME_TYPE)
    docs_repo.create(
        document_id=doc_id,
        owner_id=owner_id,
        title="Archived Midflight SOP",
        original_filename="sop.docx",
        storage_path=path,
        mime_type=DOCX_MIME_TYPE,
        file_size=len(storage.objects[path][0]),
    )
    jobs_repo.create_queued(doc_id)

    worker = _create_worker(
        docs_repo=docs_repo,
        chunks_repo=chunks_repo,
        jobs_repo=jobs_repo,
        storage=storage,
        audit_repo=audit_repo,
    )
    res = worker.run_once()
    assert res is not None and res.status == IngestionJobStatus.CANCELLED
    assert docs_repo.get_by_id(doc_id).status == DocumentStatus.ARCHIVED
    assert chunks_repo.list_for_document(doc_id) == []


def test_worker_bounded_retries_and_permanent_extraction_failure() -> None:
    """Transient errors retry with backoff; chunk insert failure and extraction errors fail safely."""
    docs_repo = InMemoryDocumentRepo()
    chunks_repo = InMemoryChunkRepo()
    jobs_repo = InMemoryJobRepo()
    storage = InMemoryStorage(fail_download=True)
    audit_repo = InMemoryAuditRepo()

    doc_id = uuid4()
    owner_id = uuid4()
    path = f"{owner_id}/{doc_id}/sop.docx"
    storage.upload(path, _valid_docx_bytes(), DOCX_MIME_TYPE)
    docs_repo.create(
        document_id=doc_id,
        owner_id=owner_id,
        title="Retry Test SOP",
        original_filename="sop.docx",
        storage_path=path,
        mime_type=DOCX_MIME_TYPE,
        file_size=100,
    )
    jobs_repo.create_queued(doc_id)

    worker = _create_worker(
        docs_repo=docs_repo,
        chunks_repo=chunks_repo,
        jobs_repo=jobs_repo,
        storage=storage,
        audit_repo=audit_repo,
    )

    t0 = datetime(2026, 12, 12, 12, 0, tzinfo=timezone.utc)
    r1 = worker.run_once(now=t0)
    assert r1 is not None and r1.status == IngestionJobStatus.FAILED and r1.attempts == 1
    assert r1.next_retry_at == t0 + timedelta(seconds=30)
    assert docs_repo.get_by_id(doc_id).status == DocumentStatus.FAILED

    assert worker.run_once(now=t0 + timedelta(seconds=10)) is None

    r2 = worker.run_once(now=t0 + timedelta(seconds=31))
    assert r2 is not None and r2.attempts == 2
    assert r2.next_retry_at == t0 + timedelta(seconds=31 + 60)

    r3 = worker.run_once(now=t0 + timedelta(seconds=100))
    assert r3 is not None and r3.attempts == 3 and r3.next_retry_at is None
    assert worker.run_once(now=t0 + timedelta(hours=1)) is None

    # Permanent ExtractionError does not schedule retries
    doc2_id = uuid4()
    bad_path = f"{owner_id}/{doc2_id}/corrupt.docx"
    storage.fail_download = False
    storage.upload(bad_path, b"not-a-zip", DOCX_MIME_TYPE)
    docs_repo.create(
        document_id=doc2_id,
        owner_id=owner_id,
        title="Corrupt DOCX",
        original_filename="corrupt.docx",
        storage_path=bad_path,
        mime_type=DOCX_MIME_TYPE,
        file_size=9,
    )
    jobs_repo.create_queued(doc2_id)
    r_bad = worker.run_once(now=t0)
    assert r_bad is not None and r_bad.status == IngestionJobStatus.FAILED
    assert r_bad.attempts == 1
    assert r_bad.next_retry_at is None
    assert docs_repo.get_by_id(doc2_id).status == DocumentStatus.FAILED


def test_worker_recovers_stale_interrupted_processing_jobs() -> None:
    """Interrupted processing jobs beyond lease timeout recover for retry cleanly."""
    docs_repo = InMemoryDocumentRepo()
    chunks_repo = InMemoryChunkRepo()
    jobs_repo = InMemoryJobRepo()
    storage = InMemoryStorage()
    audit_repo = InMemoryAuditRepo()

    doc_id = uuid4()
    owner_id = uuid4()
    path = f"{owner_id}/{doc_id}/sop.docx"
    storage.upload(path, _valid_docx_bytes(), DOCX_MIME_TYPE)
    docs_repo.create(
        document_id=doc_id,
        owner_id=owner_id,
        title="Interrupted SOP",
        original_filename="sop.docx",
        storage_path=path,
        mime_type=DOCX_MIME_TYPE,
        file_size=len(storage.objects[path][0]),
    )
    docs_repo.update_status(doc_id, DocumentStatus.PROCESSING)

    stale_time = datetime(2026, 12, 12, 10, 0, tzinfo=timezone.utc)
    stale_job = IngestionJobRecord(
        id=uuid4(),
        document_id=doc_id,
        status=IngestionJobStatus.PROCESSING,
        attempts=1,
        error_message=None,
        next_retry_at=None,
        created_at=stale_time,
        updated_at=stale_time,
    )
    jobs_repo.items[stale_job.id] = stale_job

    worker = _create_worker(
        docs_repo=docs_repo,
        chunks_repo=chunks_repo,
        jobs_repo=jobs_repo,
        storage=storage,
        audit_repo=audit_repo,
    )

    now = stale_time + timedelta(minutes=20)
    recovered = worker.recover_stale_jobs(now=now)
    assert recovered == 1
    assert docs_repo.get_by_id(doc_id).status == DocumentStatus.FAILED

    done = worker.run_once(now=now + timedelta(seconds=31))
    assert done is not None and done.status == IngestionJobStatus.SUCCEEDED
    assert docs_repo.get_by_id(doc_id).status == DocumentStatus.READY


def test_supabase_chunk_repo_uses_atomic_and_batched_rpcs() -> None:
    """SupabaseDocumentChunkRepository calls replace_document_chunks and batches appends."""
    doc_id = uuid4()
    calls: list[tuple[str, dict]] = []

    def fake_rpc(fn_name: str, params: dict):
        calls.append((fn_name, params))
        rows = [
            {
                "id": str(uuid4()),
                "document_id": str(doc_id),
                "chunk_index": item["chunk_index"],
                "chunk_text": item["chunk_text"],
                "page_number": item["page_number"],
                "section": item["section"],
                "paragraph_start": item["paragraph_start"],
                "paragraph_end": item["paragraph_end"],
                "embedding_model": None,
            }
            for item in params["p_chunks"]
        ]
        return SimpleNamespace(execute=lambda: SimpleNamespace(data=rows))

    mock_client = MagicMock()
    mock_client.rpc.side_effect = fake_rpc
    repo = SupabaseDocumentChunkRepository(mock_client)

    chunks = [
        PreparedChunk(
            chunk_index=i,
            chunk_text=f"Chunk {i}",
            page_number=1,
            embedding=unit_vector_1024(i),
            embedding_model="voyage-4-large",
        )
        for i in range(5)
    ]
    saved = repo.replace_for_document(doc_id, chunks, batch_size=2)
    assert len(saved) == 5
    assert [name for name, _ in calls] == [
        "replace_document_chunks",
        "append_document_chunks",
        "append_document_chunks",
    ]
    assert [len(params["p_chunks"]) for _, params in calls] == [2, 2, 1]
    assert all(
        item["embedding"].startswith("[") and item["embedding_model"] == "voyage-4-large"
        for _, params in calls
        for item in params["p_chunks"]
    )

    # Phase 3 strict repository guard: reject unembedded or wrong-dimension chunks before RPC.
    with pytest.raises(EmbeddingError):
        repo.replace_for_document(
            doc_id,
            [PreparedChunk(chunk_index=0, chunk_text="No embedding", page_number=1)],
        )
    with pytest.raises(EmbeddingError):
        repo.replace_for_document(
            doc_id,
            [
                PreparedChunk(
                    chunk_index=0,
                    chunk_text="Wrong dim",
                    page_number=1,
                    embedding=(0.5,) * 512,
                    embedding_model="voyage-4-large",
                )
            ],
        )


def test_supabase_job_repo_retry_rpc_maps_postgres_errors() -> None:
    """SupabaseIngestionJobRepository.retry_failed_document calls RPC and maps error codes."""
    doc_id = uuid4()
    job_id = uuid4()
    now = datetime.now(timezone.utc).isoformat()

    mock_client = MagicMock()
    mock_client.rpc.return_value.execute.return_value = SimpleNamespace(
        data={
            "id": str(job_id),
            "document_id": str(doc_id),
            "status": "queued",
            "attempts": 0,
            "error_message": None,
            "next_retry_at": None,
            "created_at": now,
            "updated_at": now,
        }
    )
    repo = SupabaseIngestionJobRepository(mock_client)
    job = repo.retry_failed_document(doc_id)
    assert job.id == job_id
    assert job.status == IngestionJobStatus.QUEUED

    for code, exc_cls in (
        ("P0002", NotFoundError),
        ("23505", ConflictError),
        ("23514", InvalidStateTransitionError),
    ):
        err = Exception("rpc error")
        err.code = code  # type: ignore[attr-defined]
        mock_client.rpc.return_value.execute.side_effect = err
        with pytest.raises(exc_cls):
            repo.retry_failed_document(doc_id)


def test_worker_embedding_failure_marks_failed_excludes_from_search_and_allows_retry() -> None:
    """Transient embedding errors mark failed without READY/chunks, and retry succeeds cleanly."""
    docs_repo = InMemoryDocumentRepo()
    chunks_repo = InMemoryChunkRepo(documents_repo=docs_repo)
    jobs_repo = InMemoryJobRepo()
    storage = InMemoryStorage()
    audit_repo = InMemoryAuditRepo()

    doc_id = uuid4()
    owner_id = uuid4()
    path = f"{owner_id}/{doc_id}/usp788.docx"
    storage.upload(path, _valid_docx_bytes(), DOCX_MIME_TYPE)
    docs_repo.create(
        document_id=doc_id,
        owner_id=owner_id,
        title="USP 788",
        original_filename="usp788.docx",
        storage_path=path,
        mime_type=DOCX_MIME_TYPE,
        file_size=len(storage.objects[path][0]),
    )
    jobs_repo.create_queued(doc_id)

    failing_embedder = FakeEmbeddingService(
        fail_with=EmbeddingError("Simulated Voyage outage")
    )
    worker = _create_worker(
        docs_repo=docs_repo,
        chunks_repo=chunks_repo,
        jobs_repo=jobs_repo,
        storage=storage,
        audit_repo=audit_repo,
        embedding_service=failing_embedder,
    )

    t0 = datetime(2026, 12, 12, 13, 0, tzinfo=timezone.utc)
    failed_job = worker.run_once(now=t0)
    assert failed_job is not None and failed_job.status == IngestionJobStatus.FAILED
    assert failed_job.next_retry_at == t0 + timedelta(seconds=30)
    assert docs_repo.get_by_id(doc_id).status == DocumentStatus.FAILED
    assert chunks_repo.list_for_document(doc_id) == []

    # Failed/unready document is never searchable.
    hits = chunks_repo.match_authorized(
        caller_id=owner_id,
        caller_role=UserRole.EMPLOYEE,
        query_embedding=unit_vector_1024(1),
        min_similarity=0.0,
    )
    assert hits == []

    # Clear outage and retry after backoff -> succeeds and becomes searchable.
    failing_embedder.fail_with = None
    retried_job = worker.run_once(now=t0 + timedelta(seconds=31))
    assert retried_job is not None and retried_job.status == IngestionJobStatus.SUCCEEDED
    assert docs_repo.get_by_id(doc_id).status == DocumentStatus.READY

    hits_after_retry = chunks_repo.match_authorized(
        caller_id=owner_id,
        caller_role=UserRole.EMPLOYEE,
        query_embedding=unit_vector_1024(1),
        min_similarity=0.5,
    )
    assert len(hits_after_retry) >= 1
    assert hits_after_retry[0].embedding_model == "voyage-4-large"


def test_worker_missing_embedding_service_fails_permanently_without_ready() -> None:
    """Worker without configured embedding_service fails closed instead of marking ready."""
    docs_repo = InMemoryDocumentRepo()
    chunks_repo = InMemoryChunkRepo()
    jobs_repo = InMemoryJobRepo()
    storage = InMemoryStorage()
    audit_repo = InMemoryAuditRepo()

    doc_id = uuid4()
    owner_id = uuid4()
    path = f"{owner_id}/{doc_id}/sop.docx"
    storage.upload(path, _valid_docx_bytes(), DOCX_MIME_TYPE)
    docs_repo.create(
        document_id=doc_id,
        owner_id=owner_id,
        title="Unconfigured Embedder SOP",
        original_filename="sop.docx",
        storage_path=path,
        mime_type=DOCX_MIME_TYPE,
        file_size=len(storage.objects[path][0]),
    )
    jobs_repo.create_queued(doc_id)

    worker = IngestionWorker(
        settings=make_test_settings(),
        documents_repo=docs_repo,
        chunks_repo=chunks_repo,
        jobs_repo=jobs_repo,
        storage=storage,
        audit=AuditService(audit_repo),
        embedding_service=None,
    )
    job = worker.run_once()
    assert job is not None and job.status == IngestionJobStatus.FAILED
    assert job.next_retry_at is None
    assert docs_repo.get_by_id(doc_id).status == DocumentStatus.FAILED
    assert chunks_repo.list_for_document(doc_id) == []


def test_supabase_chunk_repo_serializes_embeddings_and_calls_match_rpc() -> None:
    """SupabaseDocumentChunkRepository sends vector strings in RPCs and parses match hits."""
    doc_id = uuid4()
    caller_id = uuid4()
    chunk_id = uuid4()
    vec = unit_vector_1024(4)
    calls: list[tuple[str, dict]] = []

    def fake_rpc(fn_name: str, params: dict):
        calls.append((fn_name, params))
        if fn_name == "match_document_chunks":
            return SimpleNamespace(
                execute=lambda: SimpleNamespace(
                    data=[
                        {
                            "chunk_id": str(chunk_id),
                            "document_id": str(doc_id),
                            "document_title": "Sterility SOP",
                            "original_filename": "sterility.pdf",
                            "mime_type": PDF_MIME_TYPE,
                            "chunk_index": 0,
                            "chunk_text": "Membrane filtration uses 0.45 um filter.",
                            "page_number": 2,
                            "section": None,
                            "paragraph_start": None,
                            "paragraph_end": None,
                            "embedding_model": "voyage-4-large",
                            "similarity": 0.91,
                        }
                    ]
                )
            )
        rows = [
            {
                "id": str(uuid4()),
                "document_id": str(doc_id),
                "chunk_index": item["chunk_index"],
                "chunk_text": item["chunk_text"],
                "page_number": item["page_number"],
                "section": item["section"],
                "paragraph_start": item["paragraph_start"],
                "paragraph_end": item["paragraph_end"],
                "embedding_model": item["embedding_model"],
            }
            for item in params["p_chunks"]
        ]
        return SimpleNamespace(execute=lambda: SimpleNamespace(data=rows))

    mock_client = MagicMock()
    mock_client.rpc.side_effect = fake_rpc
    repo = SupabaseDocumentChunkRepository(mock_client)

    saved = repo.replace_for_document(
        doc_id,
        [
            PreparedChunk(
                chunk_index=0,
                chunk_text="Membrane filtration uses 0.45 um filter.",
                page_number=2,
                embedding=vec,
                embedding_model="voyage-4-large",
            )
        ],
    )
    assert len(saved) == 1
    assert saved[0].embedding_model == "voyage-4-large"
    assert calls[0][1]["p_chunks"][0]["embedding"].startswith("[")
    assert calls[0][1]["p_chunks"][0]["embedding_model"] == "voyage-4-large"

    hits = repo.match_authorized(
        caller_id=caller_id,
        caller_role=UserRole.EMPLOYEE,
        query_embedding=vec,
        limit=5,
        min_similarity=0.5,
        document_ids=[doc_id],
    )
    assert len(hits) == 1
    assert hits[0].chunk_id == chunk_id
    assert hits[0].page_number == 2
    assert hits[0].similarity == pytest.approx(0.91)
    assert calls[1][0] == "match_document_chunks"
    assert calls[1][1]["p_caller_id"] == str(caller_id)
    assert calls[1][1]["p_document_ids"] == [str(doc_id)]


def test_worker_cancels_if_document_archived_during_embedding_persistence_window() -> None:
    """If a document is archived during embedding generation, chunks are never written and job cancels."""
    docs_repo = InMemoryDocumentRepo()
    chunks_repo = InMemoryChunkRepo()
    jobs_repo = InMemoryJobRepo()
    storage = InMemoryStorage()
    audit_repo = InMemoryAuditRepo()

    doc_id = uuid4()
    owner_id = uuid4()
    path = f"{owner_id}/{doc_id}/sop.docx"
    storage.upload(path, _valid_docx_bytes(), DOCX_MIME_TYPE)
    docs_repo.create(
        document_id=doc_id,
        owner_id=owner_id,
        title="Archived During Embedding SOP",
        original_filename="sop.docx",
        storage_path=path,
        mime_type=DOCX_MIME_TYPE,
        file_size=len(storage.objects[path][0]),
    )
    jobs_repo.create_queued(doc_id)

    class _ArchivingEmbedder(FakeEmbeddingService):
        def embed_documents(self, texts):
            docs_repo.update_status(doc_id, DocumentStatus.ARCHIVED)
            return super().embed_documents(texts)

    worker = _create_worker(
        docs_repo=docs_repo,
        chunks_repo=chunks_repo,
        jobs_repo=jobs_repo,
        storage=storage,
        audit_repo=audit_repo,
        embedding_service=_ArchivingEmbedder(),
    )
    res = worker.run_once()
    assert res is not None and res.status == IngestionJobStatus.CANCELLED
    assert docs_repo.get_by_id(doc_id).status == DocumentStatus.ARCHIVED
    assert chunks_repo.list_for_document(doc_id) == []


def test_chunk_repo_retries_replace_on_write_error_without_duplicating() -> None:
    """Atomic replace_document_chunks retries transient WriteError and succeeds cleanly."""
    doc_id = uuid4()
    vec = unit_vector_1024(2)
    attempts = 0

    def fake_rpc(fn_name: str, params: dict):
        nonlocal attempts
        assert fn_name == "replace_document_chunks"

        def _exec():
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise httpx.WriteError("[WinError 10054] connection reset during write")
            return SimpleNamespace(
                data=[
                    {
                        "id": str(uuid4()),
                        "document_id": str(doc_id),
                        "chunk_index": item["chunk_index"],
                        "chunk_text": item["chunk_text"],
                        "page_number": item["page_number"],
                        "section": item["section"],
                        "paragraph_start": item["paragraph_start"],
                        "paragraph_end": item["paragraph_end"],
                        "embedding_model": item["embedding_model"],
                    }
                    for item in params["p_chunks"]
                ]
            )

        return SimpleNamespace(execute=_exec)

    mock_client = MagicMock()
    mock_client.rpc.side_effect = fake_rpc
    sleeps: list[float] = []
    repo = SupabaseDocumentChunkRepository(
        mock_client,
        max_transport_retries=2,
        sleep_fn=sleeps.append,
    )

    saved = repo.replace_for_document(
        doc_id,
        [
            PreparedChunk(
                chunk_index=0,
                chunk_text="Validated filtration procedure.",
                page_number=1,
                embedding=vec,
                embedding_model="voyage-4-large",
            )
        ],
    )
    assert attempts == 2
    assert sleeps == [0.5]
    assert len(saved) == 1
    assert saved[0].chunk_index == 0


def test_chunk_repo_does_not_retry_append_after_read_error() -> None:
    """Non-idempotent append_document_chunks retries WriteError but never ReadError."""
    doc_id = uuid4()
    vec = unit_vector_1024(3)
    chunks = [
        PreparedChunk(
            chunk_index=i,
            chunk_text=f"Chunk {i}",
            page_number=1,
            embedding=vec,
            embedding_model="voyage-4-large",
        )
        for i in range(3)
    ]

    append_attempts = 0

    def fake_rpc(fn_name: str, params: dict):
        def _exec():
            nonlocal append_attempts
            if fn_name == "replace_document_chunks":
                return SimpleNamespace(
                    data=[
                        {
                            "id": str(uuid4()),
                            "document_id": str(doc_id),
                            "chunk_index": item["chunk_index"],
                            "chunk_text": item["chunk_text"],
                            "page_number": item["page_number"],
                            "section": item["section"],
                            "paragraph_start": item["paragraph_start"],
                            "paragraph_end": item["paragraph_end"],
                            "embedding_model": item["embedding_model"],
                        }
                        for item in params["p_chunks"]
                    ]
                )
            append_attempts += 1
            raise httpx.ReadError("Response dropped after server commit")

        return SimpleNamespace(execute=_exec)

    mock_client = MagicMock()
    mock_client.rpc.side_effect = fake_rpc
    repo = SupabaseDocumentChunkRepository(mock_client, max_transport_retries=2, sleep_fn=lambda _: None)

    with pytest.raises(httpx.ReadError):
        repo.replace_for_document(doc_id, chunks, batch_size=2)
    assert append_attempts == 1


def test_document_status_and_job_completion_recover_from_write_and_read_errors() -> None:
    """Keyed status updates and mark_succeeded recover cleanly from transient transport errors."""
    doc_id = uuid4()
    owner_id = uuid4()
    job_id = uuid4()
    now_iso = datetime(2026, 12, 12, 17, 0, tzinfo=timezone.utc).isoformat()

    doc_calls = 0
    job_update_calls = 0
    claim_calls = 0

    class _FakeTableQuery:
        def __init__(self, table_name: str) -> None:
            self.table_name = table_name
            self.op = "select"
            self.payload: dict | None = None
            self.filters: dict[str, str] = {}

        def select(self, *_args):
            self.op = "select"
            return self

        def update(self, payload: dict):
            self.op = "update"
            self.payload = payload
            return self

        def insert(self, payload: dict):
            self.op = "insert"
            self.payload = payload
            return self

        def eq(self, key: str, value: str):
            self.filters[key] = value
            return self

        def limit(self, *_args):
            return self

        def execute(self):
            nonlocal doc_calls, job_update_calls, claim_calls
            if self.table_name == "documents":
                doc_calls += 1
                if doc_calls == 1:
                    raise httpx.ConnectError("[WinError 10054] forcible close")
                return SimpleNamespace(
                    data=[
                        {
                            "id": str(doc_id),
                            "owner_id": str(owner_id),
                            "title": "SOP",
                            "original_filename": "sop.pdf",
                            "storage_path": f"{owner_id}/{doc_id}/sop.pdf",
                            "mime_type": PDF_MIME_TYPE,
                            "file_size": 1234,
                            "status": "ready",
                            "created_at": now_iso,
                            "updated_at": now_iso,
                        }
                    ]
                )
            if self.table_name == "ingestion_jobs":
                if self.op == "update" and self.payload and self.payload.get("status") == "processing":
                    claim_calls += 1
                    if claim_calls == 1:
                        raise httpx.WriteError("[WinError 10054] write error while claiming")
                    return SimpleNamespace(
                        data=[
                            {
                                "id": str(job_id),
                                "document_id": str(doc_id),
                                "status": "processing",
                                "attempts": 2,
                                "error_message": None,
                                "next_retry_at": None,
                                "created_at": now_iso,
                                "updated_at": now_iso,
                            }
                        ]
                    )
                if self.op == "update":
                    job_update_calls += 1
                    if job_update_calls == 1:
                        raise httpx.ReadError("Socket closed waiting for response after commit")
                    return SimpleNamespace(data=[])
                return SimpleNamespace(
                    data=[
                        {
                            "id": str(job_id),
                            "document_id": str(doc_id),
                            "status": "succeeded",
                            "attempts": 1,
                            "error_message": None,
                            "next_retry_at": None,
                            "created_at": now_iso,
                            "updated_at": now_iso,
                        }
                    ]
                )
            raise AssertionError(f"Unexpected table {self.table_name}")

    mock_client = MagicMock()
    mock_client.table.side_effect = _FakeTableQuery

    doc_repo = SupabaseDocumentRepository(mock_client, max_transport_retries=2, sleep_fn=lambda _: None)
    updated_doc = doc_repo.update_status(doc_id, DocumentStatus.READY)
    assert doc_calls == 2
    assert updated_doc.status == DocumentStatus.READY

    job_repo = SupabaseIngestionJobRepository(mock_client, max_transport_retries=1, sleep_fn=lambda _: None)
    prior_failed = IngestionJobRecord(
        id=job_id,
        document_id=doc_id,
        status=IngestionJobStatus.FAILED,
        attempts=1,
        error_message="Ingestion error (WriteError).",
        next_retry_at=datetime(2026, 12, 12, 17, 0, tzinfo=timezone.utc),
        created_at=datetime(2026, 12, 12, 16, 50, tzinfo=timezone.utc),
        updated_at=datetime(2026, 12, 12, 16, 55, tzinfo=timezone.utc),
    )
    claimed = job_repo.try_claim_job(prior_failed)
    assert claim_calls == 2
    assert claimed is not None and claimed.status == IngestionJobStatus.PROCESSING
    assert claimed.attempts == 2

    succeeded = job_repo.mark_succeeded(job_id)
    assert job_update_calls == 2
    assert succeeded.status == IngestionJobStatus.SUCCEEDED
    assert succeeded.id == job_id


def test_audit_repo_retries_write_error_but_not_read_error() -> None:
    """Audit append retries pre-response WriteError without risking duplicate audit inserts."""
    from app.models.domain import AuditLogEntry

    attempts = 0

    def _table(_name: str):
        def _insert(_payload: dict):
            def _exec():
                nonlocal attempts
                attempts += 1
                if attempts == 1:
                    raise httpx.WriteError("Write dropped before send")
                return SimpleNamespace(data=[{"id": str(uuid4())}])

            return SimpleNamespace(execute=_exec)

        return SimpleNamespace(insert=_insert)

    mock_client = MagicMock()
    mock_client.table.side_effect = _table
    repo = SupabaseAuditLogRepository(mock_client, max_transport_retries=2, sleep_fn=lambda _: None)
    repo.append(
        AuditLogEntry(
            actor_id=None,
            action="document.status_changed",
            resource_type="document",
            resource_id=uuid4(),
            metadata={"new_status": "ready"},
        )
    )
    assert attempts == 2

    read_err_attempts = 0

    def _table_read_err(_name: str):
        def _insert(_payload: dict):
            def _exec():
                nonlocal read_err_attempts
                read_err_attempts += 1
                raise httpx.ReadError("Response dropped after insert")

            return SimpleNamespace(execute=_exec)

        return SimpleNamespace(insert=_insert)

    mock_client.table.side_effect = _table_read_err
    with pytest.raises(httpx.ReadError):
        repo.append(
            AuditLogEntry(
                actor_id=None,
                action="document.status_changed",
                resource_type="document",
                resource_id=uuid4(),
                metadata={"new_status": "ready"},
            )
        )
    assert read_err_attempts == 1


def test_worker_completes_when_transient_write_error_recovers_during_chunk_persist() -> None:
    """Worker completes single run_once cleanly if chunk repo recovers from WriteError."""
    docs_repo = InMemoryDocumentRepo()
    inner_chunks = InMemoryChunkRepo(documents_repo=docs_repo)
    jobs_repo = InMemoryJobRepo()
    storage = InMemoryStorage()
    audit_repo = InMemoryAuditRepo()

    doc_id = uuid4()
    owner_id = uuid4()
    path = f"{owner_id}/{doc_id}/sop.docx"
    storage.upload(path, _valid_docx_bytes(), DOCX_MIME_TYPE)
    docs_repo.create(
        document_id=doc_id,
        owner_id=owner_id,
        title="Transient Write Recovery SOP",
        original_filename="sop.docx",
        storage_path=path,
        mime_type=DOCX_MIME_TYPE,
        file_size=len(storage.objects[path][0]),
    )
    jobs_repo.create_queued(doc_id)

    from app.repositories.base import IDEMPOTENT_TRANSPORT_EXCEPTIONS, execute_with_transport_retry

    class _FlakyThenHealthyChunkRepo:
        def __init__(self) -> None:
            self.calls = 0

        def replace_for_document(self, document_id, chunks, *, batch_size=500):
            def _op():
                self.calls += 1
                if self.calls == 1:
                    raise httpx.WriteError("[WinError 10054] socket reset")
                return inner_chunks.replace_for_document(document_id, chunks, batch_size=batch_size)

            return execute_with_transport_retry(
                _op,
                operation_name="replace_document_chunks",
                max_retries=2,
                retry_exceptions=IDEMPOTENT_TRANSPORT_EXCEPTIONS,
                sleep_fn=lambda _: None,
            )

        def list_for_document(self, document_id):
            return inner_chunks.list_for_document(document_id)

        def match_authorized(self, **kwargs):
            return inner_chunks.match_authorized(**kwargs)

    flaky_chunks = _FlakyThenHealthyChunkRepo()
    worker = IngestionWorker(
        settings=make_test_settings(),
        documents_repo=docs_repo,
        chunks_repo=flaky_chunks,
        jobs_repo=jobs_repo,
        storage=storage,
        audit=AuditService(audit_repo),
        embedding_service=FakeEmbeddingService(),
    )

    result = worker.run_once()
    assert flaky_chunks.calls == 2
    assert result is not None and result.status == IngestionJobStatus.SUCCEEDED
    assert result.attempts == 1
    assert docs_repo.get_by_id(doc_id).status == DocumentStatus.READY
    assert len(inner_chunks.list_for_document(doc_id)) >= 1

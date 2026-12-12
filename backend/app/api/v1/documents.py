"""Document management, sharing, status, and ingestion retry endpoints."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends, File, Form, Response, UploadFile, status

from app.api.dependencies import get_current_user, get_document_service
from app.models.domain import (
    DocumentPermissionRecord,
    DocumentRecord,
    IngestionJobRecord,
    UserProfile,
)
from app.schemas.documents import (
    DocumentArchiveResponse,
    DocumentDownloadResponse,
    DocumentListResponse,
    DocumentProcessingStatusResponse,
    DocumentResponse,
    DocumentUpdateRequest,
    IngestionJobResponse,
    PermissionCreateRequest,
    PermissionListResponse,
    PermissionResponse,
    PermissionUpdateRequest,
    RetryIngestionResponse,
)
from app.services.documents import DocumentService

router = APIRouter(prefix="/documents", tags=["documents"])


def _to_doc_response(doc: DocumentRecord) -> DocumentResponse:
    return DocumentResponse(
        id=doc.id,
        owner_id=doc.owner_id,
        title=doc.title,
        original_filename=doc.original_filename,
        mime_type=doc.mime_type,
        file_size=doc.file_size,
        status=doc.status,
        created_at=doc.created_at,
        updated_at=doc.updated_at,
    )


def _to_perm_response(perm: DocumentPermissionRecord) -> PermissionResponse:
    return PermissionResponse(
        id=perm.id,
        document_id=perm.document_id,
        user_id=perm.user_id,
        granted_by=perm.granted_by,
        permission_level=perm.permission_level,
        created_at=perm.created_at,
    )


def _to_job_response(job: IngestionJobRecord) -> IngestionJobResponse:
    return IngestionJobResponse(
        id=job.id,
        document_id=job.document_id,
        status=job.status,
        attempts=job.attempts,
        error_message=job.error_message,
        next_retry_at=job.next_retry_at,
        created_at=job.created_at,
        updated_at=job.updated_at,
    )


@router.post(
    "",
    response_model=DocumentResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload a pharmaceutical PDF or DOCX document",
)
async def upload_document(
    file: UploadFile = File(...),
    title: str | None = Form(default=None),
    current_user: UserProfile = Depends(get_current_user),
    doc_service: DocumentService = Depends(get_document_service),
) -> DocumentResponse:
    """Upload a PDF/DOCX into private storage and enqueue an ingestion job."""
    max_bytes = doc_service.max_upload_size_bytes
    # Read at most max_bytes + 1 to fail fast on oversized uploads without unbounded buffering.
    data = await file.read(max_bytes + 1)
    doc = doc_service.upload_document(
        actor=current_user,
        filename=file.filename,
        content_type=file.content_type,
        data=data,
        title=title,
    )
    return _to_doc_response(doc)


@router.get("", response_model=DocumentListResponse, summary="List accessible documents")
def list_documents(
    current_user: UserProfile = Depends(get_current_user),
    doc_service: DocumentService = Depends(get_document_service),
) -> DocumentListResponse:
    """List documents owned by or shared with the caller (or all for admins)."""
    docs = doc_service.list_documents(current_user)
    items = [_to_doc_response(doc) for doc in docs]
    return DocumentListResponse(items=items, total=len(items))


@router.get("/{document_id}", response_model=DocumentResponse, summary="Get document metadata")
def get_document(
    document_id: UUID,
    current_user: UserProfile = Depends(get_current_user),
    doc_service: DocumentService = Depends(get_document_service),
) -> DocumentResponse:
    """Retrieve metadata for a single authorized document."""
    doc = doc_service.get_document(document_id, current_user)
    return _to_doc_response(doc)


@router.patch(
    "/{document_id}",
    response_model=DocumentResponse,
    summary="Update document metadata",
)
def update_document_title(
    document_id: UUID,
    payload: DocumentUpdateRequest,
    current_user: UserProfile = Depends(get_current_user),
    doc_service: DocumentService = Depends(get_document_service),
) -> DocumentResponse:
    """Update editable document title."""
    doc = doc_service.update_title(document_id, payload.title, current_user)
    return _to_doc_response(doc)


@router.get(
    "/{document_id}/download",
    response_model=DocumentDownloadResponse,
    summary="Get a short-lived signed download URL",
)
def download_document(
    document_id: UUID,
    current_user: UserProfile = Depends(get_current_user),
    doc_service: DocumentService = Depends(get_document_service),
) -> DocumentDownloadResponse:
    """Issue a short-lived signed download URL from private storage."""
    signed_url, expires_in = doc_service.create_download_url(document_id, current_user)
    return DocumentDownloadResponse(
        document_id=document_id,
        signed_url=signed_url,
        expires_in=expires_in,
    )


@router.post(
    "/{document_id}/archive",
    response_model=DocumentArchiveResponse,
    summary="Archive a document",
)
def archive_document(
    document_id: UUID,
    current_user: UserProfile = Depends(get_current_user),
    doc_service: DocumentService = Depends(get_document_service),
) -> DocumentArchiveResponse:
    """Archive a document (owner or admin only)."""
    doc = doc_service.archive_document(document_id, current_user)
    return DocumentArchiveResponse(
        document=_to_doc_response(doc),
        message="Document archived.",
    )


@router.delete(
    "/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a document",
)
def delete_document(
    document_id: UUID,
    current_user: UserProfile = Depends(get_current_user),
    doc_service: DocumentService = Depends(get_document_service),
) -> Response:
    """Permanently delete a document and its stored file (owner or admin only)."""
    doc_service.delete_document(document_id, current_user)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get(
    "/{document_id}/permissions",
    response_model=PermissionListResponse,
    summary="List document sharing permissions",
)
def list_document_permissions(
    document_id: UUID,
    current_user: UserProfile = Depends(get_current_user),
    doc_service: DocumentService = Depends(get_document_service),
) -> PermissionListResponse:
    """List explicit permissions on a document (owner or admin only)."""
    perms = doc_service.list_permissions(document_id, current_user)
    items = [_to_perm_response(perm) for perm in perms]
    return PermissionListResponse(document_id=document_id, items=items, total=len(items))


@router.post(
    "/{document_id}/permissions",
    response_model=PermissionResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Grant document access to a user",
)
def grant_document_permission(
    document_id: UUID,
    payload: PermissionCreateRequest,
    current_user: UserProfile = Depends(get_current_user),
    doc_service: DocumentService = Depends(get_document_service),
) -> PermissionResponse:
    """Grant access to another user (owner or admin only)."""
    perm = doc_service.grant_permission(
        document_id=document_id,
        target_user_id=payload.user_id,
        permission_level=payload.permission_level,
        actor=current_user,
    )
    return _to_perm_response(perm)


@router.patch(
    "/{document_id}/permissions/{user_id}",
    response_model=PermissionResponse,
    summary="Update a user's document permission level",
)
def update_document_permission(
    document_id: UUID,
    user_id: UUID,
    payload: PermissionUpdateRequest,
    current_user: UserProfile = Depends(get_current_user),
    doc_service: DocumentService = Depends(get_document_service),
) -> PermissionResponse:
    """Update a user's permission level on a document (owner or admin only)."""
    perm = doc_service.update_permission(
        document_id=document_id,
        target_user_id=user_id,
        permission_level=payload.permission_level,
        actor=current_user,
    )
    return _to_perm_response(perm)


@router.delete(
    "/{document_id}/permissions/{user_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Revoke a user's document permission",
)
def revoke_document_permission(
    document_id: UUID,
    user_id: UUID,
    current_user: UserProfile = Depends(get_current_user),
    doc_service: DocumentService = Depends(get_document_service),
) -> Response:
    """Revoke explicit document access (owner or admin only)."""
    doc_service.revoke_permission(
        document_id=document_id,
        target_user_id=user_id,
        actor=current_user,
    )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get(
    "/{document_id}/status",
    response_model=DocumentProcessingStatusResponse,
    summary="Get document processing status",
)
def get_document_processing_status(
    document_id: UUID,
    current_user: UserProfile = Depends(get_current_user),
    doc_service: DocumentService = Depends(get_document_service),
) -> DocumentProcessingStatusResponse:
    """Retrieve document lifecycle status and latest ingestion job (owner or admin)."""
    doc, latest_job = doc_service.get_processing_status(document_id, current_user)
    return DocumentProcessingStatusResponse(
        document_id=doc.id,
        document_status=doc.status,
        latest_job=_to_job_response(latest_job) if latest_job is not None else None,
    )


@router.post(
    "/{document_id}/retry",
    response_model=RetryIngestionResponse,
    summary="Retry a failed document ingestion job",
)
def retry_document_ingestion(
    document_id: UUID,
    current_user: UserProfile = Depends(get_current_user),
    doc_service: DocumentService = Depends(get_document_service),
) -> RetryIngestionResponse:
    """Re-queue ingestion for a failed document (owner or admin)."""
    updated_doc, job = doc_service.retry_failed_ingestion(document_id, current_user)
    return RetryIngestionResponse(
        document_id=updated_doc.id,
        document_status=updated_doc.status,
        job=_to_job_response(job),
    )

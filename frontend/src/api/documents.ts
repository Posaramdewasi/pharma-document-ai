import { getApiClient } from '../lib/apiClient';
import type {
  DocumentArchiveResponse,
  DocumentDownloadResponse,
  DocumentListResponse,
  DocumentProcessingStatusResponse,
  DocumentResponse,
  DocumentUpdateRequest,
  PermissionCreateRequest,
  PermissionListResponse,
  PermissionResponse,
  PermissionUpdateRequest,
  RetryIngestionResponse,
} from '../types/api';

export async function listDocuments(): Promise<DocumentListResponse> {
  const response = await getApiClient().get<DocumentListResponse>('/api/v1/documents');
  return response.data;
}

export async function getDocument(documentId: string): Promise<DocumentResponse> {
  const response = await getApiClient().get<DocumentResponse>(
    `/api/v1/documents/${encodeURIComponent(documentId)}`,
  );
  return response.data;
}

export async function uploadDocument(
  file: File,
  title?: string,
  onProgress?: (percent: number) => void,
): Promise<DocumentResponse> {
  const formData = new FormData();
  formData.append('file', file);
  if (title && title.trim()) {
    formData.append('title', title.trim());
  }
  const response = await getApiClient().post<DocumentResponse>(
    '/api/v1/documents',
    formData,
    {
      timeout: 60_000,
      onUploadProgress: onProgress
        ? (event) => {
            if (event.total && event.total > 0) {
              const pct = Math.min(100, Math.round((event.loaded * 100) / event.total));
              onProgress(pct);
            }
          }
        : undefined,
    },
  );
  return response.data;
}

export async function updateDocumentTitle(
  documentId: string,
  payload: DocumentUpdateRequest,
): Promise<DocumentResponse> {
  const response = await getApiClient().patch<DocumentResponse>(
    `/api/v1/documents/${encodeURIComponent(documentId)}`,
    payload,
  );
  return response.data;
}

export async function getDocumentDownloadUrl(
  documentId: string,
): Promise<DocumentDownloadResponse> {
  const response = await getApiClient().get<DocumentDownloadResponse>(
    `/api/v1/documents/${encodeURIComponent(documentId)}/download`,
  );
  return response.data;
}

export async function archiveDocument(
  documentId: string,
): Promise<DocumentArchiveResponse> {
  const response = await getApiClient().post<DocumentArchiveResponse>(
    `/api/v1/documents/${encodeURIComponent(documentId)}/archive`,
  );
  return response.data;
}

export async function deleteDocument(documentId: string): Promise<void> {
  await getApiClient().delete(
    `/api/v1/documents/${encodeURIComponent(documentId)}`,
  );
}

export async function getDocumentProcessingStatus(
  documentId: string,
): Promise<DocumentProcessingStatusResponse> {
  const response = await getApiClient().get<DocumentProcessingStatusResponse>(
    `/api/v1/documents/${encodeURIComponent(documentId)}/status`,
  );
  return response.data;
}

export async function retryDocumentIngestion(
  documentId: string,
): Promise<RetryIngestionResponse> {
  const response = await getApiClient().post<RetryIngestionResponse>(
    `/api/v1/documents/${encodeURIComponent(documentId)}/retry`,
  );
  return response.data;
}

export async function listDocumentPermissions(
  documentId: string,
): Promise<PermissionListResponse> {
  const response = await getApiClient().get<PermissionListResponse>(
    `/api/v1/documents/${encodeURIComponent(documentId)}/permissions`,
  );
  return response.data;
}

export async function grantDocumentPermission(
  documentId: string,
  payload: PermissionCreateRequest,
): Promise<PermissionResponse> {
  const response = await getApiClient().post<PermissionResponse>(
    `/api/v1/documents/${encodeURIComponent(documentId)}/permissions`,
    payload,
  );
  return response.data;
}

export async function updateDocumentPermission(
  documentId: string,
  userId: string,
  payload: PermissionUpdateRequest,
): Promise<PermissionResponse> {
  const response = await getApiClient().patch<PermissionResponse>(
    `/api/v1/documents/${encodeURIComponent(documentId)}/permissions/${encodeURIComponent(userId)}`,
    payload,
  );
  return response.data;
}

export async function revokeDocumentPermission(
  documentId: string,
  userId: string,
): Promise<void> {
  await getApiClient().delete(
    `/api/v1/documents/${encodeURIComponent(documentId)}/permissions/${encodeURIComponent(userId)}`,
  );
}

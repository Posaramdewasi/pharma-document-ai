import { DOCX_MIME_TYPE, MAX_UPLOAD_SIZE_BYTES, PDF_MIME_TYPE } from './constants';

const UUID_REGEX =
  /^[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i;

export function isValidUuid(value: string): boolean {
  return UUID_REGEX.test(value.trim());
}

export function formatFileSize(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 0) {
    return '0 B';
  }
  if (bytes < 1024) {
    return `${bytes} B`;
  }
  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(1)} KB`;
  }
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function formatTimestamp(iso: string | null | undefined): string {
  if (!iso) {
    return '—';
  }
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) {
    return '—';
  }
  return new Intl.DateTimeFormat(undefined, {
    dateStyle: 'medium',
    timeStyle: 'short',
  }).format(date);
}

export function formatMimeLabel(mimeType: string): string {
  if (mimeType === PDF_MIME_TYPE) {
    return 'PDF';
  }
  if (mimeType === DOCX_MIME_TYPE) {
    return 'DOCX';
  }
  return mimeType;
}

export function validateUploadCandidate(file: File): string | null {
  const lowerName = file.name.toLowerCase();
  const isPdf = lowerName.endsWith('.pdf');
  const isDocx = lowerName.endsWith('.docx');

  if (!isPdf && !isDocx) {
    return 'Only .pdf and .docx pharmaceutical documents are supported.';
  }

  const expectedMime = isPdf ? PDF_MIME_TYPE : DOCX_MIME_TYPE;
  const reportedType = file.type.split(';', 1)[0]?.trim().toLowerCase() ?? '';
  if (reportedType && reportedType !== expectedMime) {
    return `File MIME type (${reportedType}) does not match extension (${isPdf ? '.pdf' : '.docx'}).`;
  }

  if (file.size <= 0) {
    return 'Selected file is empty.';
  }

  if (file.size > MAX_UPLOAD_SIZE_BYTES) {
    return `File exceeds the maximum allowed upload size of 25 MiB (${formatFileSize(MAX_UPLOAD_SIZE_BYTES)}).`;
  }

  return null;
}

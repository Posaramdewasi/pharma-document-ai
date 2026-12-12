import { useCallback, useEffect, useMemo, useState } from 'react';
import { Link, useSearchParams } from 'react-router-dom';

import {
  archiveDocument,
  deleteDocument,
  getDocumentDownloadUrl,
  listDocuments,
} from '../api/documents';
import { useAuth } from '../auth/useAuth';
import { ConfirmDialog } from '../components/ui/ConfirmDialog';
import { EmptyState } from '../components/ui/EmptyState';
import { ErrorAlert } from '../components/ui/ErrorAlert';
import { LoadingSpinner } from '../components/ui/LoadingSpinner';
import { StatusBadge } from '../components/ui/StatusBadge';
import { normalizeApiError } from '../lib/apiClient';
import type { DocumentResponse, DocumentStatus } from '../types/api';
import { formatFileSize, formatMimeLabel, formatTimestamp } from '../utils/format';

type StatusFilter = 'all' | DocumentStatus;

const VALID_FILTERS: readonly StatusFilter[] = [
  'all',
  'ready',
  'pending',
  'processing',
  'failed',
  'archived',
];

function parseInitialStatus(raw: string | null): StatusFilter {
  if (raw && (VALID_FILTERS as readonly string[]).includes(raw)) {
    return raw as StatusFilter;
  }
  return 'all';
}

export function DocumentLibraryPage() {
  const { profile, isAdmin } = useAuth();
  const [searchParams, setSearchParams] = useSearchParams();

  const [documents, setDocuments] = useState<DocumentResponse[]>([]);
  const [loading, setLoading] = useState(true);
  const [reloadTick, setReloadTick] = useState(0);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [searchQuery, setSearchQuery] = useState('');
  const [statusFilter, setStatusFilter] = useState<StatusFilter>(() =>
    parseInitialStatus(searchParams.get('status')),
  );

  const [pendingAction, setPendingAction] = useState<{
    type: 'archive' | 'delete';
    doc: DocumentResponse;
  } | null>(null);
  const [actionBusy, setActionBusy] = useState(false);

  const fetchDocuments = useCallback(() => {
    setLoading(true);
    setReloadTick((n) => n + 1);
  }, []);

  useEffect(() => {
    let active = true;
    void (async () => {
      try {
        const result = await listDocuments();
        if (!active) {
          return;
        }
        setDocuments(result.items);
        setErrorMessage(null);
      } catch (err) {
        if (!active) {
          return;
        }
        setErrorMessage(normalizeApiError(err).message);
      } finally {
        if (active) {
          setLoading(false);
        }
      }
    })();
    return () => {
      active = false;
    };
  }, [reloadTick]);

  const handleStatusFilterChange = (nextFilter: StatusFilter) => {
    setStatusFilter(nextFilter);
    if (nextFilter === 'all') {
      searchParams.delete('status');
    } else {
      searchParams.set('status', nextFilter);
    }
    setSearchParams(searchParams, { replace: true });
  };

  const filteredDocuments = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return documents.filter((doc) => {
      if (statusFilter !== 'all' && doc.status !== statusFilter) {
        return false;
      }
      if (!q) {
        return true;
      }
      return (
        doc.title.toLowerCase().includes(q) ||
        doc.original_filename.toLowerCase().includes(q) ||
        doc.owner_id.toLowerCase().includes(q) ||
        doc.id.toLowerCase().includes(q)
      );
    });
  }, [documents, searchQuery, statusFilter]);

  const handleDownload = async (doc: DocumentResponse) => {
    setActionError(null);
    try {
      const res = await getDocumentDownloadUrl(doc.id);
      window.open(res.signed_url, '_blank', 'noopener,noreferrer');
    } catch (err) {
      setActionError(normalizeApiError(err).message);
    }
  };

  const handleConfirmMutation = async () => {
    if (!pendingAction) {
      return;
    }
    setActionBusy(true);
    setActionError(null);
    try {
      if (pendingAction.type === 'archive') {
        const res = await archiveDocument(pendingAction.doc.id);
        setDocuments((prev) =>
          prev.map((d) => (d.id === res.document.id ? res.document : d)),
        );
      } else {
        await deleteDocument(pendingAction.doc.id);
        setDocuments((prev) => prev.filter((d) => d.id !== pendingAction.doc.id));
      }
      setPendingAction(null);
    } catch (err) {
      setActionError(normalizeApiError(err).message);
      setPendingAction(null);
    } finally {
      setActionBusy(false);
    }
  };

  const isOwnerOrAdmin = (doc: DocumentResponse): boolean =>
    Boolean(isAdmin || (profile && doc.owner_id === profile.id));

  return (
    <div className="page-container">
      <div className="page-header">
        <div>
          <h1>Document Library</h1>
          <p className="muted-text">
            {isAdmin
              ? 'All documents across the workspace (administrator scope).'
              : 'Documents you own or have been explicitly granted access to.'}
          </p>
        </div>
        <div className="header-actions">
          <button
            type="button"
            className="btn btn-secondary"
            disabled={loading}
            onClick={() => void fetchDocuments()}
          >
            Refresh
          </button>
          <Link to="/documents/upload" className="btn btn-primary">
            Upload Document
          </Link>
        </div>
      </div>

      {errorMessage ? (
        <ErrorAlert
          title="Unable to load document library"
          message={errorMessage}
          onRetry={() => void fetchDocuments()}
        />
      ) : null}

      {actionError ? (
        <ErrorAlert
          title="Document action failed"
          message={actionError}
          onDismiss={() => setActionError(null)}
        />
      ) : null}

      <div className="panel toolbar-panel">
        <div className="toolbar-controls">
          <div className="form-field toolbar-search">
            <label htmlFor="doc-library-search">Search documents</label>
            <input
              id="doc-library-search"
              type="search"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Filter by title, filename, document ID, or owner UUID"
            />
          </div>

          <div className="form-field toolbar-filter">
            <label htmlFor="doc-library-status">Status</label>
            <select
              id="doc-library-status"
              value={statusFilter}
              onChange={(e) =>
                handleStatusFilterChange(e.target.value as StatusFilter)
              }
            >
              <option value="all">All statuses</option>
              <option value="ready">Ready</option>
              <option value="pending">Pending</option>
              <option value="processing">Processing</option>
              <option value="failed">Failed</option>
              <option value="archived">Archived</option>
            </select>
          </div>
        </div>
      </div>

      {loading ? (
        <div className="panel">
          <LoadingSpinner label="Loading documents..." size="lg" />
        </div>
      ) : filteredDocuments.length === 0 ? (
        <div className="panel">
          <EmptyState
            title={
              documents.length === 0
                ? 'No documents available'
                : 'No documents match your filter'
            }
            description={
              documents.length === 0
                ? 'Upload a PDF or DOCX document to begin ingestion and semantic indexing.'
                : 'Try clearing the search term or selecting a different status filter.'
            }
            action={
              documents.length === 0 ? (
                <Link to="/documents/upload" className="btn btn-primary">
                  Upload Document
                </Link>
              ) : (
                <button
                  type="button"
                  className="btn btn-secondary"
                  onClick={() => {
                    setSearchQuery('');
                    handleStatusFilterChange('all');
                  }}
                >
                  Reset Filters
                </button>
              )
            }
          />
        </div>
      ) : (
        <>
          <div className="panel table-panel desktop-only">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Title</th>
                  <th>File</th>
                  <th>Owner</th>
                  <th>Size</th>
                  <th>Status</th>
                  <th>Created</th>
                  <th>Actions</th>
                </tr>
              </thead>
              <tbody>
                {filteredDocuments.map((doc) => {
                  const canManage = isOwnerOrAdmin(doc);
                  return (
                    <tr key={doc.id}>
                      <td>
                        <Link to={`/documents/${doc.id}`} className="item-title-link">
                          {doc.title}
                        </Link>
                      </td>
                      <td>
                        <div className="cell-stack">
                          <span>{doc.original_filename}</span>
                          <span className="cell-sub">{formatMimeLabel(doc.mime_type)}</span>
                        </div>
                      </td>
                      <td className="mono-cell">
                        {profile && doc.owner_id === profile.id
                          ? 'You'
                          : `${doc.owner_id.slice(0, 8)}…`}
                      </td>
                      <td>{formatFileSize(doc.file_size)}</td>
                      <td>
                        <StatusBadge value={doc.status} />
                      </td>
                      <td>{formatTimestamp(doc.created_at)}</td>
                      <td>
                        <div className="table-actions">
                          <Link
                            to={`/documents/${doc.id}`}
                            className="btn btn-sm btn-secondary"
                          >
                            Details
                          </Link>
                          <button
                            type="button"
                            className="btn btn-sm btn-secondary"
                            onClick={() => void handleDownload(doc)}
                          >
                            Download
                          </button>
                          {canManage && doc.status !== 'archived' ? (
                            <button
                              type="button"
                              className="btn btn-sm btn-secondary"
                              onClick={() =>
                                setPendingAction({ type: 'archive', doc })
                              }
                            >
                              Archive
                            </button>
                          ) : null}
                          {canManage ? (
                            <button
                              type="button"
                              className="btn btn-sm btn-danger"
                              onClick={() =>
                                setPendingAction({ type: 'delete', doc })
                              }
                            >
                              Delete
                            </button>
                          ) : null}
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          <div className="mobile-card-list mobile-only">
            {filteredDocuments.map((doc) => {
              const canManage = isOwnerOrAdmin(doc);
              return (
                <article key={doc.id} className="panel mobile-doc-card">
                  <div className="mobile-card-top">
                    <Link to={`/documents/${doc.id}`} className="item-title-link">
                      {doc.title}
                    </Link>
                    <StatusBadge value={doc.status} />
                  </div>
                  <p className="item-subtext">
                    {formatMimeLabel(doc.mime_type)} · {doc.original_filename} ·{' '}
                    {formatFileSize(doc.file_size)}
                  </p>
                  <p className="item-subtext">
                    Owner:{' '}
                    {profile && doc.owner_id === profile.id
                      ? 'You'
                      : `${doc.owner_id.slice(0, 8)}…`}{' '}
                    · {formatTimestamp(doc.created_at)}
                  </p>
                  <div className="mobile-card-actions">
                    <Link
                      to={`/documents/${doc.id}`}
                      className="btn btn-sm btn-primary"
                    >
                      Details
                    </Link>
                    <button
                      type="button"
                      className="btn btn-sm btn-secondary"
                      onClick={() => void handleDownload(doc)}
                    >
                      Download
                    </button>
                    {canManage && doc.status !== 'archived' ? (
                      <button
                        type="button"
                        className="btn btn-sm btn-secondary"
                        onClick={() =>
                          setPendingAction({ type: 'archive', doc })
                        }
                      >
                        Archive
                      </button>
                    ) : null}
                    {canManage ? (
                      <button
                        type="button"
                        className="btn btn-sm btn-danger"
                        onClick={() =>
                          setPendingAction({ type: 'delete', doc })
                        }
                      >
                        Delete
                      </button>
                    ) : null}
                  </div>
                </article>
              );
            })}
          </div>
        </>
      )}

      <ConfirmDialog
        open={pendingAction !== null}
        title={
          pendingAction?.type === 'archive'
            ? 'Archive document?'
            : 'Permanently delete document?'
        }
        description={
          pendingAction?.type === 'archive'
            ? `Archiving "${pendingAction.doc.title}" cancels queued ingestion jobs and removes it from AI search.`
            : `Deleting "${pendingAction?.doc.title ?? ''}" removes the stored file, chunks, and metadata permanently.`
        }
        confirmLabel={
          pendingAction?.type === 'archive' ? 'Archive Document' : 'Delete Document'
        }
        destructive={pendingAction?.type === 'delete'}
        busy={actionBusy}
        onCancel={() => setPendingAction(null)}
        onConfirm={() => void handleConfirmMutation()}
      />
    </div>
  );
}

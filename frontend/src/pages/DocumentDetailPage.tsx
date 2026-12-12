import { useCallback, useEffect, useState, type FormEvent } from 'react';
import { Link, useLocation, useNavigate, useParams } from 'react-router-dom';

import {
  archiveDocument,
  deleteDocument,
  getDocument,
  getDocumentDownloadUrl,
  getDocumentProcessingStatus,
  grantDocumentPermission,
  listDocumentPermissions,
  retryDocumentIngestion,
  revokeDocumentPermission,
  updateDocumentPermission,
  updateDocumentTitle,
} from '../api/documents';
import { useAuth } from '../auth/useAuth';
import { ConfirmDialog } from '../components/ui/ConfirmDialog';
import { EmptyState } from '../components/ui/EmptyState';
import { ErrorAlert } from '../components/ui/ErrorAlert';
import { LoadingSpinner } from '../components/ui/LoadingSpinner';
import { StatusBadge } from '../components/ui/StatusBadge';
import { normalizeApiError } from '../lib/apiClient';
import type {
  DocumentProcessingStatusResponse,
  DocumentResponse,
  PermissionLevel,
  PermissionResponse,
} from '../types/api';
import {
  formatFileSize,
  formatMimeLabel,
  formatTimestamp,
  isValidUuid,
} from '../utils/format';

interface DetailLocationState {
  justUploaded?: boolean;
}

export function DocumentDetailPage() {
  const { id } = useParams<{ id: string }>();
  const location = useLocation();
  const navigate = useNavigate();
  const { profile, isAdmin } = useAuth();

  const justUploaded = Boolean(
    (location.state as DetailLocationState | null)?.justUploaded,
  );

  const [document, setDocument] = useState<DocumentResponse | null>(null);
  const [processing, setProcessing] =
    useState<DocumentProcessingStatusResponse | null>(null);
  const [permissions, setPermissions] = useState<PermissionResponse[]>([]);
  const [loading, setLoading] = useState(true);
  const [reloadTick, setReloadTick] = useState(0);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [actionSuccess, setActionSuccess] = useState<string | null>(null);

  // Inline title edit state
  const [editingTitle, setEditingTitle] = useState(false);
  const [titleDraft, setTitleDraft] = useState('');
  const [savingTitle, setSavingTitle] = useState(false);

  // Status refresh / retry state
  const [refreshingStatus, setRefreshingStatus] = useState(false);
  const [retrying, setRetrying] = useState(false);

  // Archive / delete dialog state
  const [docConfirm, setDocConfirm] = useState<'archive' | 'delete' | null>(null);
  const [docMutationBusy, setDocMutationBusy] = useState(false);

  // Permission grant / update / revoke state
  const [grantUserId, setGrantUserId] = useState('');
  const [grantLevel, setGrantLevel] = useState<PermissionLevel>('read');
  const [grantBusy, setGrantBusy] = useState(false);
  const [permPendingRevoke, setPermPendingRevoke] =
    useState<PermissionResponse | null>(null);
  const [permBusyUserId, setPermBusyUserId] = useState<string | null>(null);

  const canManage = Boolean(
    document && (isAdmin || (profile && document.owner_id === profile.id)),
  );

  const loadDocumentAndOwnerData = useCallback(() => {
    setLoading(true);
    setActionError(null);
    setReloadTick((n) => n + 1);
  }, []);

  useEffect(() => {
    let active = true;
    void (async () => {
      if (!id) {
        if (active) {
          setLoadError('Document ID is missing.');
          setLoading(false);
        }
        return;
      }

      try {
        const doc = await getDocument(id);
        if (!active) {
          return;
        }
        setDocument(doc);
        setTitleDraft(doc.title);
        setLoadError(null);

        const ownerOrAdmin = Boolean(
          isAdmin || (profile && doc.owner_id === profile.id),
        );
        if (ownerOrAdmin) {
          const [statusRes, permsRes] = await Promise.allSettled([
            getDocumentProcessingStatus(doc.id),
            listDocumentPermissions(doc.id),
          ]);
          if (!active) {
            return;
          }
          if (statusRes.status === 'fulfilled') {
            setProcessing(statusRes.value);
          }
          if (permsRes.status === 'fulfilled') {
            setPermissions(permsRes.value.items);
          }
        }
      } catch (err) {
        if (!active) {
          return;
        }
        setLoadError(normalizeApiError(err).message);
      } finally {
        if (active) {
          setLoading(false);
        }
      }
    })();

    return () => {
      active = false;
    };
  }, [id, isAdmin, profile, reloadTick]);

  const refreshStatus = useCallback(
    async (silent = false) => {
      if (!document || !canManage) {
        return;
      }
      if (!silent) {
        setRefreshingStatus(true);
      }
      try {
        const res = await getDocumentProcessingStatus(document.id);
        setProcessing(res);
        setDocument((prev) =>
          prev && prev.status !== res.document_status
            ? { ...prev, status: res.document_status }
            : prev,
        );
      } catch (err) {
        if (!silent) {
          setActionError(normalizeApiError(err).message);
        }
      } finally {
        if (!silent) {
          setRefreshingStatus(false);
        }
      }
    },
    [document, canManage],
  );

  // Poll processing status only while owner/admin views a pending/processing doc.
  useEffect(() => {
    if (
      !document ||
      !canManage ||
      (document.status !== 'pending' && document.status !== 'processing')
    ) {
      return;
    }

    let active = true;
    const intervalId = window.setInterval(() => {
      if (!active) {
        return;
      }
      void refreshStatus(true);
    }, 5000);

    return () => {
      active = false;
      window.clearInterval(intervalId);
    };
  }, [document, canManage, refreshStatus]);

  const handleSaveTitle = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (!document) {
      return;
    }
    const cleaned = titleDraft.trim();
    if (!cleaned) {
      setActionError('Document title must not be blank.');
      return;
    }

    setSavingTitle(true);
    setActionError(null);
    setActionSuccess(null);
    try {
      const updated = await updateDocumentTitle(document.id, { title: cleaned });
      setDocument(updated);
      setTitleDraft(updated.title);
      setEditingTitle(false);
      setActionSuccess('Document title updated.');
    } catch (err) {
      setActionError(normalizeApiError(err).message);
    } finally {
      setSavingTitle(false);
    }
  };

  const handleDownload = async () => {
    if (!document) {
      return;
    }
    setActionError(null);
    try {
      const res = await getDocumentDownloadUrl(document.id);
      window.open(res.signed_url, '_blank', 'noopener,noreferrer');
    } catch (err) {
      setActionError(normalizeApiError(err).message);
    }
  };

  const handleArchiveOrDelete = async () => {
    if (!document || !docConfirm) {
      return;
    }
    setDocMutationBusy(true);
    setActionError(null);
    setActionSuccess(null);
    try {
      if (docConfirm === 'archive') {
        const res = await archiveDocument(document.id);
        setDocument(res.document);
        setDocConfirm(null);
        setActionSuccess(res.message);
        await refreshStatus(true);
      } else {
        await deleteDocument(document.id);
        setDocConfirm(null);
        navigate('/documents', { replace: true });
      }
    } catch (err) {
      setActionError(normalizeApiError(err).message);
      setDocConfirm(null);
    } finally {
      setDocMutationBusy(false);
    }
  };

  const handleRetryIngestion = async () => {
    if (!document) {
      return;
    }
    setRetrying(true);
    setActionError(null);
    setActionSuccess(null);
    try {
      const res = await retryDocumentIngestion(document.id);
      setDocument((prev) =>
        prev ? { ...prev, status: res.document_status } : prev,
      );
      setProcessing({
        document_id: res.document_id,
        document_status: res.document_status,
        latest_job: res.job,
      });
      setActionSuccess('Ingestion job queued for retry.');
    } catch (err) {
      setActionError(normalizeApiError(err).message);
    } finally {
      setRetrying(false);
    }
  };

  const handleGrantPermission = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (!document) {
      return;
    }
    const targetId = grantUserId.trim();
    setActionError(null);
    setActionSuccess(null);

    if (!isValidUuid(targetId)) {
      setActionError('Please enter a valid user UUID.');
      return;
    }
    if (targetId === document.owner_id) {
      setActionError('The document owner already has full access.');
      return;
    }

    setGrantBusy(true);
    try {
      const created = await grantDocumentPermission(document.id, {
        user_id: targetId,
        permission_level: grantLevel,
      });
      setPermissions((prev) => [...prev, created]);
      setGrantUserId('');
      setGrantLevel('read');
      setActionSuccess('Permission granted.');
    } catch (err) {
      setActionError(normalizeApiError(err).message);
    } finally {
      setGrantBusy(false);
    }
  };

  const handleUpdatePermissionLevel = async (
    perm: PermissionResponse,
    nextLevel: PermissionLevel,
  ) => {
    if (!document || perm.permission_level === nextLevel) {
      return;
    }
    setPermBusyUserId(perm.user_id);
    setActionError(null);
    setActionSuccess(null);
    try {
      const updated = await updateDocumentPermission(document.id, perm.user_id, {
        permission_level: nextLevel,
      });
      setPermissions((prev) =>
        prev.map((item) => (item.id === updated.id ? updated : item)),
      );
      setActionSuccess('Permission level updated.');
    } catch (err) {
      setActionError(normalizeApiError(err).message);
    } finally {
      setPermBusyUserId(null);
    }
  };

  const handleConfirmRevoke = async () => {
    if (!document || !permPendingRevoke) {
      return;
    }
    setPermBusyUserId(permPendingRevoke.user_id);
    setActionError(null);
    setActionSuccess(null);
    try {
      await revokeDocumentPermission(document.id, permPendingRevoke.user_id);
      setPermissions((prev) =>
        prev.filter((item) => item.user_id !== permPendingRevoke.user_id),
      );
      setPermPendingRevoke(null);
      setActionSuccess('Document permission revoked.');
    } catch (err) {
      setActionError(normalizeApiError(err).message);
      setPermPendingRevoke(null);
    } finally {
      setPermBusyUserId(null);
    }
  };

  if (loading) {
    return (
      <div className="page-container">
        <div className="panel">
          <LoadingSpinner label="Loading document details..." size="lg" />
        </div>
      </div>
    );
  }

  if (loadError || !document) {
    return (
      <div className="page-container">
        <div className="page-header">
          <h1>Document Details</h1>
          <Link to="/documents" className="btn btn-secondary">
            Back to Library
          </Link>
        </div>
        <ErrorAlert
          title="Unable to load document"
          message={loadError ?? 'Document was not found.'}
          onRetry={() => void loadDocumentAndOwnerData()}
        />
      </div>
    );
  }

  return (
    <div className="page-container">
      <div className="page-header">
        <div>
          <div className="title-badge-row">
            <h1>{document.title}</h1>
            <StatusBadge value={document.status} />
          </div>
          <p className="muted-text">
            {formatMimeLabel(document.mime_type)} · {document.original_filename} ·{' '}
            {formatFileSize(document.file_size)}
          </p>
        </div>
        <div className="header-actions">
          <Link to="/documents" className="btn btn-secondary">
            Back to Library
          </Link>
          <button
            type="button"
            className="btn btn-primary"
            onClick={() => void handleDownload()}
          >
            Download File
          </button>
        </div>
      </div>

      {justUploaded ? (
        <div className="alert-banner alert-info" role="status" aria-live="polite">
          <div className="alert-content">
            <strong className="alert-title">Upload Received</strong>
            <p className="alert-message">
              Your file was stored in private storage and queued for background
              extraction and embedding. Current status: <strong>{document.status}</strong>.
            </p>
          </div>
        </div>
      ) : null}

      {actionSuccess ? (
        <div className="alert-banner alert-info" role="status" aria-live="polite">
          <div className="alert-content">
            <p className="alert-message">{actionSuccess}</p>
          </div>
          <button
            type="button"
            className="btn btn-sm btn-ghost"
            onClick={() => setActionSuccess(null)}
          >
            Dismiss
          </button>
        </div>
      ) : null}

      {actionError ? (
        <ErrorAlert
          title="Operation Failed"
          message={actionError}
          onDismiss={() => setActionError(null)}
        />
      ) : null}

      <section className="panel">
        <div className="section-header">
          <h2>Metadata & Actions</h2>
          {!editingTitle ? (
            <button
              type="button"
              className="btn btn-sm btn-secondary"
              onClick={() => {
                setTitleDraft(document.title);
                setEditingTitle(true);
              }}
            >
              Edit Title
            </button>
          ) : null}
        </div>

        {editingTitle ? (
          <form className="inline-edit-form" onSubmit={(e) => void handleSaveTitle(e)}>
            <div className="form-field inline-edit-input">
              <label htmlFor="edit-doc-title">Document title</label>
              <input
                id="edit-doc-title"
                type="text"
                maxLength={255}
                required
                disabled={savingTitle}
                value={titleDraft}
                onChange={(e) => setTitleDraft(e.target.value)}
              />
            </div>
            <div className="form-actions-row">
              <button
                type="submit"
                className="btn btn-primary"
                disabled={savingTitle}
              >
                {savingTitle ? 'Saving...' : 'Save Title'}
              </button>
              <button
                type="button"
                className="btn btn-secondary"
                disabled={savingTitle}
                onClick={() => {
                  setEditingTitle(false);
                  setTitleDraft(document.title);
                }}
              >
                Cancel
              </button>
            </div>
          </form>
        ) : null}

        <dl className="metadata-grid">
          <div>
            <dt>Document ID</dt>
            <dd className="mono-cell">{document.id}</dd>
          </div>
          <div>
            <dt>Owner UUID</dt>
            <dd className="mono-cell">
              {profile && document.owner_id === profile.id
                ? `${document.owner_id} (You)`
                : document.owner_id}
            </dd>
          </div>
          <div>
            <dt>Original Filename</dt>
            <dd>{document.original_filename}</dd>
          </div>
          <div>
            <dt>MIME Type</dt>
            <dd className="mono-cell">{document.mime_type}</dd>
          </div>
          <div>
            <dt>Created</dt>
            <dd>{formatTimestamp(document.created_at)}</dd>
          </div>
          <div>
            <dt>Last Updated</dt>
            <dd>{formatTimestamp(document.updated_at)}</dd>
          </div>
        </dl>

        {canManage ? (
          <div className="danger-actions-row">
            {document.status !== 'archived' ? (
              <button
                type="button"
                className="btn btn-secondary"
                onClick={() => setDocConfirm('archive')}
              >
                Archive Document
              </button>
            ) : null}
            <button
              type="button"
              className="btn btn-danger"
              onClick={() => setDocConfirm('delete')}
            >
              Delete Permanently
            </button>
          </div>
        ) : (
          <p className="muted-text management-note">
            Ingestion diagnostics, archival, deletion, and sharing management are restricted
            to the document owner or administrators.
          </p>
        )}
      </section>

      {canManage ? (
        <>
          <section className="panel">
            <div className="section-header">
              <h2>Processing Status & Ingestion Job</h2>
              <div className="header-actions">
                <button
                  type="button"
                  className="btn btn-sm btn-secondary"
                  disabled={refreshingStatus}
                  onClick={() => void refreshStatus(false)}
                >
                  {refreshingStatus ? 'Refreshing...' : 'Refresh Status'}
                </button>
                {document.status === 'failed' ? (
                  <button
                    type="button"
                    className="btn btn-sm btn-primary"
                    disabled={retrying}
                    onClick={() => void handleRetryIngestion()}
                  >
                    {retrying ? 'Queuing Retry...' : 'Retry Ingestion'}
                  </button>
                ) : null}
              </div>
            </div>

            {processing?.latest_job ? (
              <dl className="metadata-grid">
                <div>
                  <dt>Job Status</dt>
                  <dd>
                    <StatusBadge value={processing.latest_job.status} />
                  </dd>
                </div>
                <div>
                  <dt>Attempts</dt>
                  <dd>{processing.latest_job.attempts}</dd>
                </div>
                <div>
                  <dt>Next Retry</dt>
                  <dd>{formatTimestamp(processing.latest_job.next_retry_at)}</dd>
                </div>
                <div>
                  <dt>Job Updated</dt>
                  <dd>{formatTimestamp(processing.latest_job.updated_at)}</dd>
                </div>
                {processing.latest_job.error_message ? (
                  <div className="metadata-span-full">
                    <dt>Recorded Error</dt>
                    <dd className="error-text">{processing.latest_job.error_message}</dd>
                  </div>
                ) : null}
              </dl>
            ) : (
              <p className="muted-text">
                No detailed ingestion job record was returned for this document.
              </p>
            )}

            {(document.status === 'pending' || document.status === 'processing') ? (
              <p className="muted-text polling-hint">
                Automatically checking status every 5 seconds until ingestion finishes…
              </p>
            ) : null}
          </section>

          <section className="panel">
            <div className="section-header">
              <h2>Sharing Permissions</h2>
            </div>
            <p className="muted-text permissions-help">
              Grant explicit document access by entering a collaborator&apos;s{' '}
              <strong>User UUID</strong> (email directory lookup is not exposed in the
              current API).
            </p>

            <form
              className="permission-grant-form"
              onSubmit={(e) => void handleGrantPermission(e)}
              noValidate
            >
              <div className="form-field permission-uuid-field">
                <label htmlFor="grant-user-id">Target User UUID</label>
                <input
                  id="grant-user-id"
                  type="text"
                  required
                  disabled={grantBusy}
                  value={grantUserId}
                  onChange={(e) => setGrantUserId(e.target.value)}
                  placeholder="xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx"
                />
              </div>

              <div className="form-field permission-level-field">
                <label htmlFor="grant-level">Permission Level</label>
                <select
                  id="grant-level"
                  disabled={grantBusy}
                  value={grantLevel}
                  onChange={(e) => setGrantLevel(e.target.value as PermissionLevel)}
                >
                  <option value="read">read</option>
                  <option value="write">write</option>
                  <option value="admin">admin</option>
                </select>
              </div>

              <button
                type="submit"
                className="btn btn-primary permission-submit-btn"
                disabled={grantBusy}
              >
                {grantBusy ? 'Granting...' : 'Grant Access'}
              </button>
            </form>

            {permissions.length === 0 ? (
              <EmptyState
                title="Not shared with additional users"
                description="Only the document owner and workspace administrators currently have access."
              />
            ) : (
              <>
                <div className="desktop-only">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>User UUID</th>
                        <th>Level</th>
                        <th>Granted By</th>
                        <th>Granted At</th>
                        <th>Actions</th>
                      </tr>
                    </thead>
                    <tbody>
                      {permissions.map((perm) => {
                        const busy = permBusyUserId === perm.user_id;
                        return (
                          <tr key={perm.id}>
                            <td className="mono-cell">{perm.user_id}</td>
                            <td>
                              <select
                                aria-label={`Permission level for ${perm.user_id}`}
                                disabled={busy}
                                value={perm.permission_level}
                                onChange={(e) =>
                                  void handleUpdatePermissionLevel(
                                    perm,
                                    e.target.value as PermissionLevel,
                                  )
                                }
                              >
                                <option value="read">read</option>
                                <option value="write">write</option>
                                <option value="admin">admin</option>
                              </select>
                            </td>
                            <td className="mono-cell">{perm.granted_by.slice(0, 8)}…</td>
                            <td>{formatTimestamp(perm.created_at)}</td>
                            <td>
                              <button
                                type="button"
                                className="btn btn-sm btn-danger"
                                disabled={busy}
                                onClick={() => setPermPendingRevoke(perm)}
                              >
                                Revoke
                              </button>
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>

                <div className="mobile-card-list mobile-only">
                  {permissions.map((perm) => {
                    const busy = permBusyUserId === perm.user_id;
                    return (
                      <article key={perm.id} className="mobile-doc-card perm-mobile-card">
                        <div className="mobile-card-top">
                          <span className="mono-cell">{perm.user_id}</span>
                          <StatusBadge value={perm.permission_level} />
                        </div>
                        <p className="item-subtext">
                          Granted {formatTimestamp(perm.created_at)}
                        </p>
                        <div className="mobile-card-actions">
                          <select
                            aria-label={`Permission level for ${perm.user_id}`}
                            disabled={busy}
                            value={perm.permission_level}
                            onChange={(e) =>
                              void handleUpdatePermissionLevel(
                                perm,
                                e.target.value as PermissionLevel,
                              )
                            }
                          >
                            <option value="read">read</option>
                            <option value="write">write</option>
                            <option value="admin">admin</option>
                          </select>
                          <button
                            type="button"
                            className="btn btn-sm btn-danger"
                            disabled={busy}
                            onClick={() => setPermPendingRevoke(perm)}
                          >
                            Revoke
                          </button>
                        </div>
                      </article>
                    );
                  })}
                </div>
              </>
            )}
          </section>
        </>
      ) : null}

      <ConfirmDialog
        open={docConfirm !== null}
        title={
          docConfirm === 'archive'
            ? 'Archive this document?'
            : 'Permanently delete this document?'
        }
        description={
          docConfirm === 'archive'
            ? `Archiving "${document.title}" cancels queued jobs and hides it from RAG search.`
            : `Deleting "${document.title}" removes its private storage object, chunks, and database record.`
        }
        confirmLabel={docConfirm === 'archive' ? 'Archive' : 'Delete'}
        destructive={docConfirm === 'delete'}
        busy={docMutationBusy}
        onCancel={() => setDocConfirm(null)}
        onConfirm={() => void handleArchiveOrDelete()}
      />

      <ConfirmDialog
        open={permPendingRevoke !== null}
        title="Revoke document access?"
        description={`User ${permPendingRevoke?.user_id ?? ''} will immediately lose access to view or search "${document.title}".`}
        confirmLabel="Revoke Access"
        destructive
        busy={permBusyUserId !== null}
        onCancel={() => setPermPendingRevoke(null)}
        onConfirm={() => void handleConfirmRevoke()}
      />
    </div>
  );
}

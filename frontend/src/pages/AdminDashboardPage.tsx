import { useCallback, useEffect, useState } from 'react';
import { Link } from 'react-router-dom';

import { listAdminUsers } from '../api/admin';
import { listDocuments } from '../api/documents';
import { EmptyState } from '../components/ui/EmptyState';
import { ErrorAlert } from '../components/ui/ErrorAlert';
import { LoadingSpinner } from '../components/ui/LoadingSpinner';
import { StatusBadge } from '../components/ui/StatusBadge';
import { normalizeApiError } from '../lib/apiClient';
import type { DocumentResponse, UserProfileResponse } from '../types/api';
import { formatTimestamp } from '../utils/format';

export function AdminDashboardPage() {
  const [users, setUsers] = useState<UserProfileResponse[]>([]);
  const [documents, setDocuments] = useState<DocumentResponse[]>([]);
  const [loading, setLoading] = useState(true);
  const [reloadTick, setReloadTick] = useState(0);
  const [usersError, setUsersError] = useState<string | null>(null);
  const [docsError, setDocsError] = useState<string | null>(null);

  const loadAdminOverview = useCallback(() => {
    setLoading(true);
    setReloadTick((n) => n + 1);
  }, []);

  useEffect(() => {
    let active = true;
    void (async () => {
      const [usersResult, docsResult] = await Promise.allSettled([
        listAdminUsers(),
        listDocuments(),
      ]);
      if (!active) {
        return;
      }

      if (usersResult.status === 'fulfilled') {
        setUsers(usersResult.value.items);
        setUsersError(null);
      } else {
        setUsersError(normalizeApiError(usersResult.reason).message);
      }

      if (docsResult.status === 'fulfilled') {
        setDocuments(docsResult.value.items);
        setDocsError(null);
      } else {
        setDocsError(normalizeApiError(docsResult.reason).message);
      }

      setLoading(false);
    })();
    return () => {
      active = false;
    };
  }, [reloadTick]);

  const adminCount = users.filter((u) => u.role === 'admin').length;
  const employeeCount = users.filter((u) => u.role === 'employee').length;

  const readyDocs = documents.filter((d) => d.status === 'ready').length;
  const pendingDocs = documents.filter((d) => d.status === 'pending').length;
  const processingDocs = documents.filter((d) => d.status === 'processing').length;
  const failedDocs = documents.filter((d) => d.status === 'failed');
  const archivedDocs = documents.filter((d) => d.status === 'archived').length;

  return (
    <div className="page-container">
      <div className="page-header">
        <div>
          <h1>Admin Dashboard</h1>
          <p className="muted-text">
            System-wide user roles and admin-scoped document status overview.
          </p>
        </div>
        <div className="header-actions">
          <Link to="/documents?status=failed" className="btn btn-secondary">
            Review Failed Documents ({failedDocs.length})
          </Link>
          <Link to="/admin/users" className="btn btn-primary">
            Manage Users
          </Link>
        </div>
      </div>

      {usersError ? (
        <ErrorAlert
          title="Unable to load user directory"
          message={usersError}
          onRetry={() => void loadAdminOverview()}
        />
      ) : null}

      {docsError ? (
        <ErrorAlert
          title="Unable to load system documents"
          message={docsError}
          onRetry={() => void loadAdminOverview()}
        />
      ) : null}

      <div className="alert-banner alert-info" role="note">
        <div className="alert-content">
          <strong className="alert-title">Scope & Telemetry Note</strong>
          <p className="alert-message">
            Counts below are derived directly from <code>GET /api/v1/admin/users</code>{' '}
            and admin-scoped <code>GET /api/v1/documents</code>. Dedicated audit-log
            viewer and aggregate queue metrics endpoints are not exposed in the backend
            API yet.
          </p>
        </div>
      </div>

      {loading ? (
        <div className="panel">
          <LoadingSpinner label="Loading administrator metrics..." size="lg" />
        </div>
      ) : (
        <>
          <section aria-label="User role counts">
            <h2 className="subsection-title">Provisioned Profiles</h2>
            <div className="stats-grid">
              <div className="stat-card">
                <span className="stat-label">Total Users</span>
                <strong className="stat-value">{users.length}</strong>
              </div>
              <div className="stat-card">
                <span className="stat-label">Administrators</span>
                <strong className="stat-value stat-primary">{adminCount}</strong>
              </div>
              <div className="stat-card">
                <span className="stat-label">Employees</span>
                <strong className="stat-value">{employeeCount}</strong>
              </div>
            </div>
          </section>

          <section aria-label="System-wide document status counts">
            <h2 className="subsection-title">Document Corpus Status</h2>
            <div className="stats-grid">
              <div className="stat-card">
                <span className="stat-label">Total Documents</span>
                <strong className="stat-value">{documents.length}</strong>
              </div>
              <div className="stat-card">
                <span className="stat-label">Ready</span>
                <strong className="stat-value stat-success">{readyDocs}</strong>
              </div>
              <div className="stat-card">
                <span className="stat-label">Pending</span>
                <strong className="stat-value stat-warning">{pendingDocs}</strong>
              </div>
              <div className="stat-card">
                <span className="stat-label">Processing</span>
                <strong className="stat-value stat-info">{processingDocs}</strong>
              </div>
              <div className="stat-card">
                <span className="stat-label">Failed</span>
                <strong className="stat-value stat-danger">{failedDocs.length}</strong>
              </div>
              <div className="stat-card">
                <span className="stat-label">Archived</span>
                <strong className="stat-value">{archivedDocs}</strong>
              </div>
            </div>
          </section>

          <section className="panel">
            <div className="section-header">
              <h2>Failed Documents Requiring Attention</h2>
              <Link to="/documents?status=failed" className="section-link">
                Open filtered library
              </Link>
            </div>
            {failedDocs.length === 0 ? (
              <EmptyState
                title="No failed documents"
                description="All accessible system documents are healthy, pending, processing, or archived."
              />
            ) : (
              <ul className="compact-list">
                {failedDocs.slice(0, 6).map((doc) => (
                  <li key={doc.id} className="compact-list-item">
                    <div className="compact-item-main">
                      <Link to={`/documents/${doc.id}`} className="item-title-link">
                        {doc.title}
                      </Link>
                      <span className="item-subtext">
                        {doc.original_filename} · Owner {doc.owner_id.slice(0, 8)}… ·
                        Updated {formatTimestamp(doc.updated_at)}
                      </span>
                    </div>
                    <div className="compact-item-actions">
                      <StatusBadge value={doc.status} />
                      <Link
                        to={`/documents/${doc.id}`}
                        className="btn btn-sm btn-secondary"
                      >
                        Inspect / Retry
                      </Link>
                    </div>
                  </li>
                ))}
              </ul>
            )}
          </section>
        </>
      )}
    </div>
  );
}

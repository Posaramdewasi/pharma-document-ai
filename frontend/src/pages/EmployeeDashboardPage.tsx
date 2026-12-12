import { useCallback, useEffect, useState } from 'react';
import { Link } from 'react-router-dom';

import { listDocuments } from '../api/documents';
import { listConversations } from '../api/rag';
import { useAuth } from '../auth/useAuth';
import { EmptyState } from '../components/ui/EmptyState';
import { ErrorAlert } from '../components/ui/ErrorAlert';
import { LoadingSpinner } from '../components/ui/LoadingSpinner';
import { StatusBadge } from '../components/ui/StatusBadge';
import { normalizeApiError } from '../lib/apiClient';
import type { ConversationSummaryResponse, DocumentResponse } from '../types/api';
import { formatMimeLabel, formatTimestamp } from '../utils/format';

export function EmployeeDashboardPage() {
  const { profile } = useAuth();
  const [documents, setDocuments] = useState<DocumentResponse[]>([]);
  const [conversations, setConversations] = useState<ConversationSummaryResponse[]>([]);
  const [loading, setLoading] = useState(true);
  const [reloadTick, setReloadTick] = useState(0);
  const [docsError, setDocsError] = useState<string | null>(null);
  const [convsError, setConvsError] = useState<string | null>(null);

  const loadDashboard = useCallback(() => {
    setLoading(true);
    setReloadTick((n) => n + 1);
  }, []);

  useEffect(() => {
    let active = true;
    void (async () => {
      const [docsResult, convsResult] = await Promise.allSettled([
        listDocuments(),
        listConversations(),
      ]);
      if (!active) {
        return;
      }

      if (docsResult.status === 'fulfilled') {
        setDocuments(docsResult.value.items);
        setDocsError(null);
      } else {
        setDocsError(normalizeApiError(docsResult.reason).message);
      }

      if (convsResult.status === 'fulfilled') {
        setConversations(convsResult.value.items);
        setConvsError(null);
      } else {
        setConvsError(normalizeApiError(convsResult.reason).message);
      }

      setLoading(false);
    })();
    return () => {
      active = false;
    };
  }, [reloadTick]);

  const readyCount = documents.filter((d) => d.status === 'ready').length;
  const pendingCount = documents.filter((d) => d.status === 'pending').length;
  const processingCount = documents.filter((d) => d.status === 'processing').length;
  const failedCount = documents.filter((d) => d.status === 'failed').length;

  return (
    <div className="page-container">
      <div className="page-header">
        <div>
          <h1>Employee Dashboard</h1>
          <p className="muted-text">
            Overview of documents you own or have shared access to
            {profile?.full_name ? ` — ${profile.full_name}` : ''}.
          </p>
        </div>
        <div className="header-actions">
          <Link to="/documents/upload" className="btn btn-primary">
            Upload Document
          </Link>
          <Link to="/chat" className="btn btn-secondary">
            Open AI Chat
          </Link>
        </div>
      </div>

      {docsError ? (
        <ErrorAlert
          title="Unable to load accessible documents"
          message={docsError}
          onRetry={() => void loadDashboard()}
        />
      ) : null}

      {convsError ? (
        <ErrorAlert
          title="Unable to load recent conversations"
          message={convsError}
          onRetry={() => void loadDashboard()}
        />
      ) : null}

      {loading ? (
        <div className="panel">
          <LoadingSpinner label="Loading workspace overview..." size="lg" />
        </div>
      ) : (
        <>
          <section aria-label="Accessible document summary">
            <div className="stats-grid">
              <div className="stat-card">
                <span className="stat-label">Accessible Total</span>
                <strong className="stat-value">{documents.length}</strong>
              </div>
              <div className="stat-card">
                <span className="stat-label">Ready for Search</span>
                <strong className="stat-value stat-success">{readyCount}</strong>
              </div>
              <div className="stat-card">
                <span className="stat-label">Pending</span>
                <strong className="stat-value stat-warning">{pendingCount}</strong>
              </div>
              <div className="stat-card">
                <span className="stat-label">Processing</span>
                <strong className="stat-value stat-info">{processingCount}</strong>
              </div>
              <div className="stat-card">
                <span className="stat-label">Failed</span>
                <strong className="stat-value stat-danger">{failedCount}</strong>
              </div>
            </div>
          </section>

          <div className="dashboard-two-col">
            <section className="panel">
              <div className="section-header">
                <h2>Recent Accessible Documents</h2>
                <Link to="/documents" className="section-link">
                  View all
                </Link>
              </div>
              {documents.length === 0 ? (
                <EmptyState
                  title="No accessible documents yet"
                  description="Upload a PDF or DOCX pharmaceutical specification, or ask an owner to share one with you."
                  action={
                    <Link to="/documents/upload" className="btn btn-primary">
                      Upload PDF / DOCX
                    </Link>
                  }
                />
              ) : (
                <ul className="compact-list">
                  {documents.slice(0, 5).map((doc) => (
                    <li key={doc.id} className="compact-list-item">
                      <div className="compact-item-main">
                        <Link to={`/documents/${doc.id}`} className="item-title-link">
                          {doc.title}
                        </Link>
                        <span className="item-subtext">
                          {formatMimeLabel(doc.mime_type)} · {doc.original_filename} ·{' '}
                          {formatTimestamp(doc.created_at)}
                        </span>
                      </div>
                      <StatusBadge value={doc.status} />
                    </li>
                  ))}
                </ul>
              )}
            </section>

            <section className="panel">
              <div className="section-header">
                <h2>Recent AI Conversations</h2>
                <Link to="/conversations" className="section-link">
                  View history
                </Link>
              </div>
              {conversations.length === 0 ? (
                <EmptyState
                  title="No conversations yet"
                  description="Start a grounded pharmaceutical Q&A session once at least one document reaches ready status."
                  action={
                    <Link to="/chat" className="btn btn-secondary">
                      Go to AI Chat
                    </Link>
                  }
                />
              ) : (
                <ul className="compact-list">
                  {conversations.slice(0, 5).map((conv) => (
                    <li key={conv.id} className="compact-list-item">
                      <div className="compact-item-main">
                        <Link to={`/chat/${conv.id}`} className="item-title-link">
                          {conv.title}
                        </Link>
                        <span className="item-subtext">
                          Updated {formatTimestamp(conv.updated_at)}
                        </span>
                      </div>
                    </li>
                  ))}
                </ul>
              )}
            </section>
          </div>
        </>
      )}
    </div>
  );
}

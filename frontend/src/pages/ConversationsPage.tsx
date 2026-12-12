import { useCallback, useEffect, useMemo, useState } from 'react';
import { Link } from 'react-router-dom';

import { deleteConversation, listConversations } from '../api/rag';
import { ConfirmDialog } from '../components/ui/ConfirmDialog';
import { EmptyState } from '../components/ui/EmptyState';
import { ErrorAlert } from '../components/ui/ErrorAlert';
import { LoadingSpinner } from '../components/ui/LoadingSpinner';
import { normalizeApiError } from '../lib/apiClient';
import type { ConversationSummaryResponse } from '../types/api';
import { formatTimestamp } from '../utils/format';

export function ConversationsPage() {
  const [conversations, setConversations] = useState<ConversationSummaryResponse[]>([]);
  const [loading, setLoading] = useState(true);
  const [reloadTick, setReloadTick] = useState(0);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [searchQuery, setSearchQuery] = useState('');

  const [pendingDelete, setPendingDelete] =
    useState<ConversationSummaryResponse | null>(null);
  const [deleting, setDeleting] = useState(false);

  const reloadConversations = useCallback(() => {
    setLoading(true);
    setReloadTick((n) => n + 1);
  }, []);

  useEffect(() => {
    let active = true;
    void (async () => {
      try {
        const res = await listConversations();
        if (!active) {
          return;
        }
        setConversations(res.items);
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

  const filteredConversations = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    if (!q) {
      return conversations;
    }
    return conversations.filter((conv) => conv.title.toLowerCase().includes(q));
  }, [conversations, searchQuery]);

  const handleConfirmDelete = async () => {
    if (!pendingDelete) {
      return;
    }
    setDeleting(true);
    setActionError(null);
    try {
      await deleteConversation(pendingDelete.id);
      setConversations((prev) => prev.filter((c) => c.id !== pendingDelete.id));
      setPendingDelete(null);
    } catch (err) {
      setActionError(normalizeApiError(err).message);
      setPendingDelete(null);
    } finally {
      setDeleting(false);
    }
  };

  return (
    <div className="page-container">
      <div className="page-header">
        <div>
          <h1>Conversation History</h1>
          <p className="muted-text">
            Your private AI Q&amp;A threads across accessible pharmaceutical documents.
          </p>
        </div>
        <div className="header-actions">
          <button
            type="button"
            className="btn btn-secondary"
            disabled={loading}
            onClick={reloadConversations}
          >
            Refresh
          </button>
          <Link to="/chat" className="btn btn-primary">
            New AI Chat
          </Link>
        </div>
      </div>

      <div className="alert-banner alert-info" role="note">
        <div className="alert-content">
          <p className="alert-message">
            Persisted conversation records store message text only. Structured source
            citations are displayed for responses generated during active chat sessions.
          </p>
        </div>
      </div>

      {errorMessage ? (
        <ErrorAlert
          title="Unable to load conversations"
          message={errorMessage}
          onRetry={reloadConversations}
        />
      ) : null}

      {actionError ? (
        <ErrorAlert
          title="Conversation deletion failed"
          message={actionError}
          onDismiss={() => setActionError(null)}
        />
      ) : null}

      <div className="panel toolbar-panel">
        <div className="form-field">
          <label htmlFor="conversation-search">Search conversations</label>
          <input
            id="conversation-search"
            type="search"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            placeholder="Filter conversations by title"
          />
        </div>
      </div>

      {loading ? (
        <div className="panel">
          <LoadingSpinner label="Loading conversation history..." size="lg" />
        </div>
      ) : filteredConversations.length === 0 ? (
        <div className="panel">
          <EmptyState
            title={
              conversations.length === 0
                ? 'No saved conversations yet'
                : 'No conversations match your search'
            }
            description={
              conversations.length === 0
                ? 'Start a new grounded AI chat to ask questions across your ready documents.'
                : 'Clear your search query to view all saved threads.'
            }
            action={
              conversations.length === 0 ? (
                <Link to="/chat" className="btn btn-primary">
                  Start AI Chat
                </Link>
              ) : (
                <button
                  type="button"
                  className="btn btn-secondary"
                  onClick={() => setSearchQuery('')}
                >
                  Clear Search
                </button>
              )
            }
          />
        </div>
      ) : (
        <div className="panel">
          <ul className="compact-list">
            {filteredConversations.map((conv) => (
              <li key={conv.id} className="compact-list-item">
                <div className="compact-item-main">
                  <Link to={`/chat/${conv.id}`} className="item-title-link">
                    {conv.title}
                  </Link>
                  <span className="item-subtext">
                    Updated {formatTimestamp(conv.updated_at)} · Created{' '}
                    {formatTimestamp(conv.created_at)}
                  </span>
                </div>
                <div className="compact-item-actions">
                  <Link to={`/chat/${conv.id}`} className="btn btn-sm btn-secondary">
                    Open &amp; Continue
                  </Link>
                  <button
                    type="button"
                    className="btn btn-sm btn-danger"
                    onClick={() => setPendingDelete(conv)}
                  >
                    Delete
                  </button>
                </div>
              </li>
            ))}
          </ul>
        </div>
      )}

      <ConfirmDialog
        open={pendingDelete !== null}
        title="Delete conversation?"
        description={`Delete "${pendingDelete?.title ?? ''}" and all of its stored messages? This cannot be undone.`}
        confirmLabel="Delete Conversation"
        destructive
        busy={deleting}
        onCancel={() => setPendingDelete(null)}
        onConfirm={() => void handleConfirmDelete()}
      />
    </div>
  );
}

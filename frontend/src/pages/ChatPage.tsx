import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type FormEvent,
  type KeyboardEvent,
} from 'react';
import { Link, useNavigate, useParams } from 'react-router-dom';

import { listDocuments } from '../api/documents';
import {
  deleteConversation,
  getConversationDetail,
  listConversations,
  sendRagChat,
} from '../api/rag';
import { CitationList } from '../components/rag/CitationList';
import { DocumentScopeSelector } from '../components/rag/DocumentScopeSelector';
import { ConfirmDialog } from '../components/ui/ConfirmDialog';
import { EmptyState } from '../components/ui/EmptyState';
import { ErrorAlert } from '../components/ui/ErrorAlert';
import { LoadingSpinner } from '../components/ui/LoadingSpinner';
import { normalizeApiError } from '../lib/apiClient';
import type {
  CitationResponse,
  ConversationSummaryResponse,
  DocumentResponse,
  MessageResponse,
} from '../types/api';
import { formatTimestamp } from '../utils/format';

interface LiveAssistantMeta {
  readonly citations: readonly CitationResponse[];
  readonly insufficientEvidence: boolean;
  readonly provider: string | null;
  readonly model: string | null;
}

export function ChatPage() {
  const { conversationId } = useParams<{ conversationId?: string }>();
  const navigate = useNavigate();

  const [readyDocs, setReadyDocs] = useState<DocumentResponse[]>([]);
  const [docsLoading, setDocsLoading] = useState(true);
  const [selectedDocIds, setSelectedDocIds] = useState<string[]>([]);

  const [conversations, setConversations] = useState<ConversationSummaryResponse[]>([]);
  const [historyLoading, setHistoryLoading] = useState(true);

  const [activeTitle, setActiveTitle] = useState<string>('New Grounded Q&A');
  const [messages, setMessages] = useState<MessageResponse[]>([]);
  const [threadLoading, setThreadLoading] = useState(Boolean(conversationId));
  const [threadError, setThreadError] = useState<string | null>(null);
  const [threadReloadTick, setThreadReloadTick] = useState(0);

  const [liveMetaByMsgId, setLiveMetaByMsgId] = useState<
    Record<string, LiveAssistantMeta>
  >({});

  const [questionInput, setQuestionInput] = useState('');
  const [sending, setSending] = useState(false);
  const [sendError, setSendError] = useState<string | null>(null);
  const [serviceUnavailableNotice, setServiceUnavailableNotice] = useState<
    string | null
  >(null);

  const [mobileToolsOpen, setMobileToolsOpen] = useState(false);
  const [confirmDeleteOpen, setConfirmDeleteOpen] = useState(false);
  const [deletingConv, setDeletingConv] = useState(false);

  const messagesEndRef = useRef<HTMLDivElement | null>(null);

  // Load accessible ready documents & conversation sidebar list.
  useEffect(() => {
    let active = true;
    void (async () => {
      const [docsRes, convsRes] = await Promise.allSettled([
        listDocuments(),
        listConversations(),
      ]);
      if (!active) {
        return;
      }

      if (docsRes.status === 'fulfilled') {
        setReadyDocs(docsRes.value.items.filter((d) => d.status === 'ready'));
      }
      setDocsLoading(false);

      if (convsRes.status === 'fulfilled') {
        setConversations(convsRes.value.items);
      }
      setHistoryLoading(false);
    })();
    return () => {
      active = false;
    };
  }, []);

  // Load selected conversation transcript when conversationId route param changes.
  useEffect(() => {
    let active = true;

    if (!conversationId) {
      return () => {
        active = false;
      };
    }

    void (async () => {
      try {
        const detail = await getConversationDetail(conversationId);
        if (!active) {
          return;
        }
        setActiveTitle(detail.conversation.title);
        setMessages(detail.messages);
        setThreadError(null);
      } catch (err) {
        if (!active) {
          return;
        }
        setThreadError(normalizeApiError(err).message);
        setMessages([]);
      } finally {
        if (active) {
          setThreadLoading(false);
        }
      }
    })();

    return () => {
      active = false;
    };
  }, [conversationId, threadReloadTick]);

  const reloadThread = useCallback(() => {
    if (!conversationId) {
      return;
    }
    setThreadLoading(true);
    setThreadError(null);
    setThreadReloadTick((n) => n + 1);
  }, [conversationId]);

  const handleStartNewChat = () => {
    setSendError(null);
    setServiceUnavailableNotice(null);
    setThreadError(null);
    setThreadLoading(false);
    setMessages([]);
    setActiveTitle('New Grounded Q&A');
    setMobileToolsOpen(false);
    navigate('/chat');
  };

  const handleOpenConversation = (targetId: string) => {
    if (targetId === conversationId) {
      setMobileToolsOpen(false);
      return;
    }
    setSendError(null);
    setServiceUnavailableNotice(null);
    setThreadError(null);
    setThreadLoading(true);
    setMobileToolsOpen(false);
    navigate(`/chat/${targetId}`);
  };

  // Prune any selected IDs that are no longer ready.
  const validSelectedIds = useMemo(() => {
    const readyIdSet = new Set(readyDocs.map((d) => d.id));
    return selectedDocIds.filter((id) => readyIdSet.has(id));
  }, [readyDocs, selectedDocIds]);

  const submitQuestion = async () => {
    const cleaned = questionInput.trim();
    if (!cleaned || sending) {
      return;
    }

    setSending(true);
    setSendError(null);
    setServiceUnavailableNotice(null);

    try {
      const response = await sendRagChat({
        question: cleaned,
        conversation_id: conversationId ?? undefined,
        // Omit document_ids when empty so backend uses its authorized default scope.
        document_ids: validSelectedIds.length > 0 ? validSelectedIds : undefined,
      });

      const nowIso = new Date().toISOString();
      const userMsg: MessageResponse = {
        id: response.user_message_id,
        conversation_id: response.conversation_id,
        role: 'user',
        content: cleaned,
        created_at: nowIso,
      };
      const assistantMsg: MessageResponse = {
        id: response.assistant_message_id,
        conversation_id: response.conversation_id,
        role: 'assistant',
        content: response.answer,
        created_at: nowIso,
      };

      setLiveMetaByMsgId((prev) => ({
        ...prev,
        [response.assistant_message_id]: {
          citations: response.citations,
          insufficientEvidence: response.insufficient_evidence,
          provider: response.provider,
          model: response.model,
        },
      }));

      setQuestionInput('');
      setMessages((prev) => [...prev, userMsg, assistantMsg]);
      if (!conversationId) {
        setActiveTitle(cleaned.length <= 80 ? cleaned : `${cleaned.slice(0, 77)}...`);
        navigate(`/chat/${response.conversation_id}`, { replace: true });
      }

      void listConversations()
        .then((res) => setConversations(res.items))
        .catch(() => undefined);

      window.setTimeout(() => {
        messagesEndRef.current?.scrollIntoView({ behavior: 'auto' });
      }, 0);
    } catch (err) {
      const apiError = normalizeApiError(err);
      if (apiError.isServiceUnavailable) {
        // Preserve questionInput so the user does not lose their query on 503.
        setServiceUnavailableNotice(
          'AI service is currently unavailable or not configured. Your question has been preserved so you can retry once an LLM provider is configured.',
        );
      } else {
        setSendError(apiError.message);
      }
    } finally {
      setSending(false);
    }
  };

  const handleFormSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    void submitQuestion();
  };

  const handleComposerKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault();
      void submitQuestion();
    }
  };

  const handleDeleteCurrentConversation = async () => {
    if (!conversationId) {
      return;
    }
    setDeletingConv(true);
    try {
      await deleteConversation(conversationId);
      setConversations((prev) => prev.filter((c) => c.id !== conversationId));
      setConfirmDeleteOpen(false);
      handleStartNewChat();
    } catch (err) {
      setSendError(normalizeApiError(err).message);
      setConfirmDeleteOpen(false);
    } finally {
      setDeletingConv(false);
    }
  };

  const visibleMessages = conversationId ? messages : [];
  const hasHistoricalUnannotatedAssistant = visibleMessages.some(
    (m) => m.role === 'assistant' && !liveMetaByMsgId[m.id],
  );

  return (
    <div className="page-container">
      <div className="page-header">
        <div>
          <h1>{conversationId ? activeTitle : 'AI Pharmaceutical Q&A'}</h1>
          <p className="muted-text">
            Grounded answers retrieved exclusively from your authorized ready documents.
          </p>
        </div>
        <div className="header-actions">
          <button
            type="button"
            className="btn btn-secondary mobile-only"
            onClick={() => setMobileToolsOpen((prev) => !prev)}
          >
            {mobileToolsOpen ? 'Hide Scope & History' : 'Scope & History'}
          </button>
          <button
            type="button"
            className="btn btn-secondary"
            disabled={sending}
            onClick={handleStartNewChat}
          >
            New Conversation
          </button>
          {conversationId ? (
            <button
              type="button"
              className="btn btn-danger"
              disabled={sending}
              onClick={() => setConfirmDeleteOpen(true)}
            >
              Delete Thread
            </button>
          ) : null}
        </div>
      </div>

      <div className="chat-workspace-grid">
        <aside
          className={`chat-side-panel ${mobileToolsOpen ? 'chat-side-panel-open' : ''}`}
          aria-label="Scope and conversation history"
        >
          <DocumentScopeSelector
            readyDocuments={readyDocs}
            selectedIds={validSelectedIds}
            loading={docsLoading}
            disabled={sending}
            onChange={setSelectedDocIds}
          />

          <section className="panel history-rail-panel" aria-label="Recent conversations">
            <div className="section-header">
              <h2>History</h2>
              <Link to="/conversations" className="section-link">
                Manage all
              </Link>
            </div>
            {historyLoading ? (
              <LoadingSpinner label="Loading threads..." size="sm" />
            ) : conversations.length === 0 ? (
              <p className="muted-text">No saved conversations yet.</p>
            ) : (
              <ul className="history-rail-list">
                {conversations.slice(0, 12).map((conv) => (
                  <li key={conv.id}>
                    <button
                      type="button"
                      className={`history-rail-btn ${
                        conv.id === conversationId ? 'history-rail-btn-active' : ''
                      }`}
                      onClick={() => handleOpenConversation(conv.id)}
                    >
                      <span className="history-rail-title">{conv.title}</span>
                      <span className="item-subtext">
                        {formatTimestamp(conv.updated_at)}
                      </span>
                    </button>
                  </li>
                ))}
              </ul>
            )}
          </section>
        </aside>

        <section className="panel chat-main-panel" aria-label="Chat transcript and composer">
          {threadError ? (
            <ErrorAlert
              title="Unable to load conversation"
              message={threadError}
              onRetry={reloadThread}
            />
          ) : null}

          {hasHistoricalUnannotatedAssistant ? (
            <div className="alert-banner alert-info" role="note">
              <div className="alert-content">
                <p className="alert-message">
                  Saved transcript messages store question and answer text only; detailed
                  source citation cards appear on responses generated during your active
                  session.
                </p>
              </div>
            </div>
          ) : null}

          <div className="chat-transcript">
            {threadLoading ? (
              <LoadingSpinner label="Loading conversation transcript..." size="lg" />
            ) : visibleMessages.length === 0 && !threadError ? (
              <EmptyState
                title="Ask a grounded pharmaceutical question"
                description="Ask about USP test criteria, ICH stability protocols, SOP procedures, or batch requirements across your authorized ready documents."
              />
            ) : (
              <div className="chat-message-list">
                {visibleMessages.map((msg) => {
                  const meta = liveMetaByMsgId[msg.id];
                  const isUser = msg.role === 'user';
                  const isInsufficient = Boolean(meta?.insufficientEvidence);

                  return (
                    <article
                      key={msg.id}
                      className={`chat-bubble ${
                        isUser
                          ? 'chat-bubble-user'
                          : isInsufficient
                            ? 'chat-bubble-insufficient'
                            : 'chat-bubble-assistant'
                      }`}
                    >
                      <div className="chat-bubble-meta">
                        <span className="chat-speaker">
                          {isUser ? 'You' : 'Pharma Document AI'}
                        </span>
                        <span className="chat-timestamp">
                          {formatTimestamp(msg.created_at)}
                        </span>
                      </div>

                      {isInsufficient ? (
                        <div
                          className="insufficient-banner"
                          role="status"
                          aria-live="polite"
                        >
                          <strong>Insufficient Evidence Warning:</strong> The available
                          documents did not contain enough verified evidence to support an
                          authoritative answer. Do not treat this response as
                          pharmaceutical or regulatory guidance.
                        </div>
                      ) : null}

                      <div className="chat-message-text">{msg.content}</div>

                      {meta && (meta.provider || meta.model) ? (
                        <div className="chat-model-meta">
                          Model:{' '}
                          {[meta.provider, meta.model].filter(Boolean).join(' / ')}
                        </div>
                      ) : null}

                      {meta && meta.citations.length > 0 ? (
                        <CitationList citations={meta.citations} />
                      ) : null}
                    </article>
                  );
                })}
                <div ref={messagesEndRef} />
              </div>
            )}
          </div>

          {serviceUnavailableNotice ? (
            <div className="alert-banner alert-warning" role="alert">
              <div className="alert-content">
                <strong className="alert-title">AI Service Unavailable</strong>
                <p className="alert-message">{serviceUnavailableNotice}</p>
              </div>
              <button
                type="button"
                className="btn btn-sm btn-secondary"
                onClick={() => setServiceUnavailableNotice(null)}
              >
                Dismiss
              </button>
            </div>
          ) : null}

          {sendError ? (
            <ErrorAlert
              title="Unable to send question"
              message={sendError}
              onDismiss={() => setSendError(null)}
            />
          ) : null}

          <form className="chat-composer" onSubmit={handleFormSubmit}>
            <label htmlFor="rag-question-input" className="sr-only">
              Ask a question across your accessible pharmaceutical documents
            </label>
            <textarea
              id="rag-question-input"
              rows={3}
              maxLength={2000}
              disabled={sending}
              value={questionInput}
              onChange={(e) => setQuestionInput(e.target.value)}
              onKeyDown={handleComposerKeyDown}
              placeholder="Ask a question about your authorized ready documents (Enter to send, Shift+Enter for newline)…"
            />
            <div className="chat-composer-footer">
              <span className="muted-text">
                {validSelectedIds.length > 0
                  ? `Searching ${validSelectedIds.length} selected document${validSelectedIds.length === 1 ? '' : 's'}`
                  : 'Searching all accessible ready documents'}
              </span>
              <button
                type="submit"
                className="btn btn-primary"
                disabled={sending || !questionInput.trim()}
              >
                {sending ? 'Retrieving & Answering…' : 'Send Question'}
              </button>
            </div>
          </form>
        </section>
      </div>

      <ConfirmDialog
        open={confirmDeleteOpen}
        title="Delete conversation?"
        description="This permanently deletes the conversation and all persisted Q&A messages."
        confirmLabel="Delete Conversation"
        destructive
        busy={deletingConv}
        onCancel={() => setConfirmDeleteOpen(false)}
        onConfirm={() => void handleDeleteCurrentConversation()}
      />
    </div>
  );
}

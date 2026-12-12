import { Link } from 'react-router-dom';

import type { DocumentResponse } from '../../types/api';
import { formatMimeLabel } from '../../utils/format';

export const MAX_SCOPED_DOCUMENTS = 25;

interface DocumentScopeSelectorProps {
  readonly readyDocuments: readonly DocumentResponse[];
  readonly selectedIds: readonly string[];
  readonly loading: boolean;
  readonly disabled?: boolean;
  readonly onChange: (nextIds: string[]) => void;
}

export function DocumentScopeSelector({
  readyDocuments,
  selectedIds,
  loading,
  disabled = false,
  onChange,
}: DocumentScopeSelectorProps) {
  const selectedSet = new Set(selectedIds);
  const atLimit = selectedIds.length >= MAX_SCOPED_DOCUMENTS;

  const toggleDocument = (docId: string) => {
    if (selectedSet.has(docId)) {
      onChange(selectedIds.filter((id) => id !== docId));
      return;
    }
    if (atLimit) {
      return;
    }
    onChange([...selectedIds, docId]);
  };

  return (
    <section className="scope-panel" aria-label="Document search scope">
      <div className="scope-header">
        <div>
          <h2 className="scope-title">Document Scope</h2>
          <p className="item-subtext">
            {selectedIds.length === 0
              ? 'All accessible ready documents (default authorized scope).'
              : `Scoped to ${selectedIds.length} selected ready document${selectedIds.length === 1 ? '' : 's'} (max ${MAX_SCOPED_DOCUMENTS}).`}
          </p>
        </div>
        {selectedIds.length > 0 ? (
          <button
            type="button"
            className="btn btn-sm btn-secondary"
            disabled={disabled}
            onClick={() => onChange([])}
          >
            Clear Scope
          </button>
        ) : null}
      </div>

      {loading ? (
        <p className="muted-text">Loading ready documents…</p>
      ) : readyDocuments.length === 0 ? (
        <div className="scope-empty-notice">
          <p className="muted-text">
            No <strong>ready</strong> documents are currently available. Documents must
            complete ingestion and embedding before AI retrieval can search them.
          </p>
          <Link to="/documents" className="section-link">
            Check Document Library
          </Link>
        </div>
      ) : (
        <ul className="scope-list">
          {readyDocuments.map((doc) => {
            const checked = selectedSet.has(doc.id);
            const checkboxDisabled = disabled || (!checked && atLimit);
            return (
              <li key={doc.id} className="scope-item">
                <label className="scope-checkbox-label">
                  <input
                    type="checkbox"
                    checked={checked}
                    disabled={checkboxDisabled}
                    onChange={() => toggleDocument(doc.id)}
                  />
                  <span className="scope-doc-copy">
                    <span className="scope-doc-title">{doc.title}</span>
                    <span className="scope-doc-meta">
                      {formatMimeLabel(doc.mime_type)} · {doc.original_filename}
                    </span>
                  </span>
                </label>
              </li>
            );
          })}
        </ul>
      )}
    </section>
  );
}

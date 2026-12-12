import { Link } from 'react-router-dom';

import type { CitationResponse } from '../../types/api';
import { DOCX_MIME_TYPE, PDF_MIME_TYPE } from '../../utils/constants';

interface CitationListProps {
  readonly citations: readonly CitationResponse[];
}

function formatCitationLocation(citation: CitationResponse): string {
  if (citation.mime_type === PDF_MIME_TYPE) {
    return citation.page_number !== null
      ? `PDF · Page ${citation.page_number}`
      : 'PDF · Page number not reported';
  }

  if (citation.mime_type === DOCX_MIME_TYPE || citation.section || citation.paragraph_start !== null) {
    const parts: string[] = ['DOCX'];
    if (citation.section) {
      parts.push(`Section: ${citation.section}`);
    }
    if (citation.paragraph_start !== null) {
      if (
        citation.paragraph_end !== null &&
        citation.paragraph_end !== citation.paragraph_start
      ) {
        parts.push(`Paragraphs ${citation.paragraph_start}–${citation.paragraph_end}`);
      } else {
        parts.push(`Paragraph ${citation.paragraph_start}`);
      }
    }
    if (parts.length === 1) {
      parts.push(`Chunk #${citation.chunk_index}`);
    }
    return parts.join(' · ');
  }

  return `Chunk #${citation.chunk_index}`;
}

export function CitationList({ citations }: CitationListProps) {
  if (citations.length === 0) {
    return null;
  }

  return (
    <div className="citations-section" aria-label="Verified source citations">
      <span className="citations-heading">Sources ({citations.length})</span>
      <ul className="citations-list">
        {citations.map((citation) => (
          <li key={`${citation.chunk_id}-${citation.citation_number}`} className="citation-card">
            <div className="citation-header">
              <div className="citation-title-group">
                <span className="citation-number">[{citation.citation_number}]</span>
                <Link
                  to={`/documents/${citation.document_id}`}
                  className="citation-doc-link"
                >
                  {citation.document_title}
                </Link>
              </div>
              <span className="citation-similarity" title="Cosine similarity">
                {(citation.similarity * 100).toFixed(1)}% match
              </span>
            </div>

            <div className="citation-meta-row">
              <span>{citation.original_filename}</span>
              <span>·</span>
              <span>{formatCitationLocation(citation)}</span>
            </div>

            {citation.excerpt ? (
              <blockquote className="citation-excerpt">{citation.excerpt}</blockquote>
            ) : null}
          </li>
        ))}
      </ul>
    </div>
  );
}

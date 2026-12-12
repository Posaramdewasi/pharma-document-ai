import { useRef, useState, type ChangeEvent, type DragEvent, type FormEvent } from 'react';
import { Link, useNavigate } from 'react-router-dom';

import { uploadDocument } from '../api/documents';
import { ErrorAlert } from '../components/ui/ErrorAlert';
import { normalizeApiError } from '../lib/apiClient';
import { formatFileSize, validateUploadCandidate } from '../utils/format';

export function DocumentUploadPage() {
  const navigate = useNavigate();
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [title, setTitle] = useState('');
  const [dragActive, setDragActive] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadPercent, setUploadPercent] = useState<number>(0);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const handleCandidateFile = (file: File | undefined) => {
    setErrorMessage(null);
    if (!file) {
      return;
    }
    const validationError = validateUploadCandidate(file);
    if (validationError) {
      setSelectedFile(null);
      setErrorMessage(validationError);
      return;
    }
    setSelectedFile(file);
  };

  const handleFileChange = (event: ChangeEvent<HTMLInputElement>) => {
    handleCandidateFile(event.target.files?.[0]);
  };

  const handleDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    event.stopPropagation();
    setDragActive(false);
    if (uploading) {
      return;
    }
    handleCandidateFile(event.dataTransfer.files?.[0]);
  };

  const handleSubmit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    setErrorMessage(null);

    if (!selectedFile) {
      setErrorMessage('Please select a PDF or DOCX file to upload.');
      return;
    }

    const validationError = validateUploadCandidate(selectedFile);
    if (validationError) {
      setErrorMessage(validationError);
      return;
    }

    setUploading(true);
    setUploadPercent(0);
    try {
      const created = await uploadDocument(
        selectedFile,
        title.trim() || undefined,
        (pct) => setUploadPercent(pct),
      );
      navigate(`/documents/${created.id}`, {
        replace: true,
        state: { justUploaded: true },
      });
    } catch (err) {
      setErrorMessage(normalizeApiError(err).message);
    } finally {
      setUploading(false);
    }
  };

  return (
    <div className="page-container">
      <div className="page-header">
        <div>
          <h1>Upload Pharmaceutical Document</h1>
          <p className="muted-text">
            Files are stored in private Storage and queued asynchronously for text
            extraction and 1024-dim embedding generation.
          </p>
        </div>
        <Link to="/documents" className="btn btn-secondary">
          Back to Library
        </Link>
      </div>

      <div className="panel upload-panel">
        {errorMessage ? (
          <ErrorAlert
            title="Upload Validation or Transfer Error"
            message={errorMessage}
            onDismiss={() => setErrorMessage(null)}
          />
        ) : null}

        <form className="stack-form" onSubmit={(e) => void handleSubmit(e)} noValidate>
          <div
            className={`dropzone ${dragActive ? 'dropzone-active' : ''}`}
            role="button"
            tabIndex={uploading ? -1 : 0}
            aria-label="Choose or drop a PDF or DOCX file (max 25 MiB)"
            onClick={() => {
              if (!uploading) {
                fileInputRef.current?.click();
              }
            }}
            onKeyDown={(e) => {
              if (!uploading && (e.key === 'Enter' || e.key === ' ')) {
                e.preventDefault();
                fileInputRef.current?.click();
              }
            }}
            onDragOver={(e) => {
              e.preventDefault();
              if (!uploading) {
                setDragActive(true);
              }
            }}
            onDragLeave={(e) => {
              e.preventDefault();
              setDragActive(false);
            }}
            onDrop={handleDrop}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept=".pdf,.docx,application/pdf,application/vnd.openxmlformats-officedocument.wordprocessingml.document"
              className="sr-only"
              disabled={uploading}
              onChange={handleFileChange}
            />
            <div className="dropzone-content">
              <strong className="dropzone-title">
                {selectedFile
                  ? selectedFile.name
                  : 'Drag and drop a PDF or DOCX file here, or click to browse'}
              </strong>
              <span className="muted-text">
                {selectedFile
                  ? `${formatFileSize(selectedFile.size)} selected · Click or drop to replace`
                  : 'Supported formats: .pdf, .docx (digital text; OCR/scanned PDFs unsupported) · Maximum 25 MiB'}
              </span>
            </div>
          </div>

          <div className="form-field">
            <label htmlFor="upload-title">Document title (optional)</label>
            <input
              id="upload-title"
              name="title"
              type="text"
              maxLength={255}
              disabled={uploading}
              value={title}
              onChange={(e) => setTitle(e.target.value)}
              placeholder="Defaults to uploaded filename stem if left blank"
            />
          </div>

          {uploading ? (
            <div className="upload-progress-block" role="status" aria-live="polite">
              <div className="upload-progress-meta">
                <span>Uploading to private storage…</span>
                <span>{uploadPercent}%</span>
              </div>
              <div className="progress-track">
                <div
                  className="progress-fill"
                  style={{ width: `${uploadPercent}%` }}
                />
              </div>
            </div>
          ) : null}

          <div className="form-actions-row">
            <button
              type="submit"
              className="btn btn-primary"
              disabled={uploading || selectedFile === null}
            >
              {uploading ? 'Uploading…' : 'Upload & Queue Ingestion'}
            </button>
            {selectedFile && !uploading ? (
              <button
                type="button"
                className="btn btn-secondary"
                onClick={() => {
                  setSelectedFile(null);
                  if (fileInputRef.current) {
                    fileInputRef.current.value = '';
                  }
                }}
              >
                Clear File
              </button>
            ) : null}
          </div>
        </form>
      </div>
    </div>
  );
}

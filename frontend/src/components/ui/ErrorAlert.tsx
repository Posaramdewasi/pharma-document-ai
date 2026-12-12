interface ErrorAlertProps {
  readonly message: string;
  readonly title?: string;
  readonly onRetry?: () => void;
  readonly onDismiss?: () => void;
}

export function ErrorAlert({
  message,
  title = 'Action could not be completed',
  onRetry,
  onDismiss,
}: ErrorAlertProps) {
  return (
    <div className="alert-banner alert-error" role="alert">
      <div className="alert-content">
        <strong className="alert-title">{title}</strong>
        <p className="alert-message">{message}</p>
      </div>
      {(onRetry || onDismiss) ? (
        <div className="alert-actions">
          {onRetry ? (
            <button type="button" className="btn btn-sm btn-secondary" onClick={onRetry}>
              Retry
            </button>
          ) : null}
          {onDismiss ? (
            <button
              type="button"
              className="btn btn-sm btn-ghost"
              onClick={onDismiss}
              aria-label="Dismiss error"
            >
              Dismiss
            </button>
          ) : null}
        </div>
      ) : null}
    </div>
  );
}

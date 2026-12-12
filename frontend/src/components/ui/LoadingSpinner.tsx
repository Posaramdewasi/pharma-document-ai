interface LoadingSpinnerProps {
  readonly label?: string;
  readonly size?: 'sm' | 'md' | 'lg';
}

export function LoadingSpinner({
  label = 'Loading...',
  size = 'md',
}: LoadingSpinnerProps) {
  return (
    <div className={`loading-spinner-wrap loading-${size}`} role="status" aria-live="polite">
      <span className="spinner-ring" aria-hidden="true" />
      {label ? <span className="spinner-label">{label}</span> : null}
    </div>
  );
}

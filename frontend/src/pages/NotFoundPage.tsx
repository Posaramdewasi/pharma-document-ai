import { Link } from 'react-router-dom';

export function NotFoundPage() {
  return (
    <div className="centered-status-screen">
      <div className="status-card">
        <h1>Page Not Found</h1>
        <p className="muted-text">
          The requested page does not exist or you do not have access to view it.
        </p>
        <div className="status-card-actions">
          <Link to="/dashboard" className="btn btn-primary">
            Return to Workspace
          </Link>
        </div>
      </div>
    </div>
  );
}

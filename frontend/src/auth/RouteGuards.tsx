import { Navigate, Outlet, useLocation } from 'react-router-dom';

import { ErrorAlert } from '../components/ui/ErrorAlert';
import { LoadingSpinner } from '../components/ui/LoadingSpinner';
import { ProvisioningPendingPage } from '../pages/ProvisioningPendingPage';
import { useAuth } from './useAuth';

export function ProtectedRoute() {
  const { status, errorMessage, logout, refreshProfile } = useAuth();
  const location = useLocation();

  if (status === 'loading') {
    return (
      <div className="centered-status-screen">
        <LoadingSpinner label="Verifying your session and profile..." size="lg" />
      </div>
    );
  }

  if (status === 'config_error') {
    return (
      <div className="centered-status-screen">
        <div className="status-card">
          <h1>Frontend Configuration Error</h1>
          <ErrorAlert
            message={
              errorMessage ??
              'Missing or invalid VITE_SUPABASE_URL, VITE_SUPABASE_ANON_KEY, or VITE_API_BASE_URL.'
            }
          />
        </div>
      </div>
    );
  }

  if (status === 'unauthenticated') {
    return <Navigate to="/login" replace state={{ from: location.pathname }} />;
  }

  if (status === 'unprovisioned') {
    return <ProvisioningPendingPage />;
  }

  if (status === 'profile_error') {
    return (
      <div className="centered-status-screen">
        <div className="status-card">
          <h1>Unable to Load Account Profile</h1>
          <ErrorAlert
            message={
              errorMessage ?? 'Unable to verify your profile with the backend API.'
            }
            onRetry={() => void refreshProfile()}
          />
          <div className="status-card-actions">
            <button
              type="button"
              className="btn btn-secondary"
              onClick={() => void logout()}
            >
              Sign Out
            </button>
          </div>
        </div>
      </div>
    );
  }

  return <Outlet />;
}

export function AdminRoute() {
  const { status, profile } = useAuth();

  if (status !== 'authenticated' || profile === null) {
    return <Navigate to="/login" replace />;
  }

  // UX guard only: backend require_admin + audit_logs enforce true authorization.
  if (profile.role !== 'admin') {
    return (
      <div className="page-container">
        <div className="panel">
          <h1>Administrator Access Required</h1>
          <p className="muted-text">
            Your current role ({profile.role}) does not allow access to administrator
            management screens.
          </p>
        </div>
      </div>
    );
  }

  return <Outlet />;
}

export function PublicOnlyRoute() {
  const { status, profile } = useAuth();

  if (status === 'loading') {
    return (
      <div className="centered-status-screen">
        <LoadingSpinner label="Checking existing session..." size="lg" />
      </div>
    );
  }

  if (status === 'authenticated' && profile !== null) {
    return <Navigate to={profile.role === 'admin' ? '/admin' : '/dashboard'} replace />;
  }

  if (status === 'unprovisioned') {
    return <ProvisioningPendingPage />;
  }

  return <Outlet />;
}

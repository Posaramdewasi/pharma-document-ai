import { useState } from 'react';

import { UNPROVISIONED_PROVISIONING_NOTICE } from '../auth/authContextStore';
import { useAuth } from '../auth/useAuth';

export function ProvisioningPendingPage() {
  const { session, logout, refreshProfile } = useAuth();
  const [checking, setChecking] = useState(false);

  const handleRecheck = async () => {
    setChecking(true);
    try {
      await refreshProfile();
    } finally {
      setChecking(false);
    }
  };

  return (
    <div className="centered-status-screen">
      <div className="status-card">
        <div className="auth-brand-row">
          <span className="brand-mark" aria-hidden="true">
            Rx
          </span>
          <span className="auth-brand-title">Pharma Document AI</span>
        </div>
        <h1>Access Pending Provisioning</h1>
        <div className="alert-banner alert-info" role="status" aria-live="polite">
          <div className="alert-content">
            <p className="alert-message">{UNPROVISIONED_PROVISIONING_NOTICE}</p>
          </div>
        </div>
        {session?.user.email ? (
          <p className="muted-text">Signed in as {session.user.email}</p>
        ) : null}
        <div className="status-card-actions">
          <button
            type="button"
            className="btn btn-primary"
            disabled={checking}
            onClick={() => void handleRecheck()}
          >
            {checking ? 'Checking...' : 'Check Provisioning Status'}
          </button>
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

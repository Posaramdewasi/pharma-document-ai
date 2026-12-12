import { useState, type FormEvent } from 'react';
import { Link } from 'react-router-dom';

import { useAuth } from '../auth/useAuth';
import { ErrorAlert } from '../components/ui/ErrorAlert';

export function SignupPage() {
  const { status, errorMessage: authError, signup } = useAuth();
  const [fullName, setFullName] = useState('');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [showPassword, setShowPassword] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [formError, setFormError] = useState<string | null>(null);
  const [provisioningNotice, setProvisioningNotice] = useState<string | null>(null);

  const handleSubmit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    setFormError(null);
    setProvisioningNotice(null);

    const cleanedEmail = email.trim();
    if (!cleanedEmail || !cleanedEmail.includes('@')) {
      setFormError('Please enter a valid work email address.');
      return;
    }
    if (password.length < 8) {
      setFormError('Password must be at least 8 characters long.');
      return;
    }

    setSubmitting(true);
    try {
      const result = await signup(cleanedEmail, password, fullName.trim() || undefined);
      if (result.outcome !== 'authenticated') {
        setProvisioningNotice(result.message);
      }
    } catch (err) {
      setFormError(
        err instanceof Error
          ? err.message
          : 'Unable to complete signup. Please check your details.',
      );
    } finally {
      setSubmitting(false);
    }
  };

  const isConfigError = status === 'config_error';
  const displayedError = formError ?? (isConfigError ? authError : null);

  return (
    <div className="auth-layout">
      <div className="auth-card">
        <div className="auth-header">
          <div className="auth-brand-row">
            <span className="brand-mark" aria-hidden="true">
              Rx
            </span>
            <span className="auth-brand-title">Pharma Document AI</span>
          </div>
          <h1>Create account</h1>
          <p className="muted-text">
            Register credentials with Supabase Auth. Organization access requires administrator provisioning.
          </p>
        </div>

        {displayedError ? (
          <ErrorAlert
            title={isConfigError ? 'Configuration Error' : 'Signup Failed'}
            message={displayedError}
            onDismiss={formError ? () => setFormError(null) : undefined}
          />
        ) : null}

        {provisioningNotice ? (
          <div className="alert-banner alert-info" role="status" aria-live="polite">
            <div className="alert-content">
              <strong className="alert-title">Provisioning Required</strong>
              <p className="alert-message">{provisioningNotice}</p>
            </div>
          </div>
        ) : null}

        <form className="auth-form" onSubmit={(e) => void handleSubmit(e)} noValidate>
          <div className="form-field">
            <label htmlFor="signup-full-name">Full name (optional)</label>
            <input
              id="signup-full-name"
              name="fullName"
              type="text"
              autoComplete="name"
              disabled={submitting || isConfigError}
              value={fullName}
              onChange={(e) => setFullName(e.target.value)}
              placeholder="Dr. Jordan Patel"
            />
          </div>

          <div className="form-field">
            <label htmlFor="signup-email">Email address</label>
            <input
              id="signup-email"
              name="email"
              type="email"
              autoComplete="email"
              required
              disabled={submitting || isConfigError}
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              placeholder="name@pharma-org.com"
            />
          </div>

          <div className="form-field">
            <label htmlFor="signup-password">Password</label>
            <div className="password-input-wrap">
              <input
                id="signup-password"
                name="password"
                type={showPassword ? 'text' : 'password'}
                autoComplete="new-password"
                required
                minLength={8}
                disabled={submitting || isConfigError}
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder="At least 8 characters"
              />
              <button
                type="button"
                className="password-toggle-btn"
                aria-label={showPassword ? 'Hide password' : 'Show password'}
                aria-pressed={showPassword}
                disabled={submitting || isConfigError}
                onClick={() => setShowPassword((prev) => !prev)}
              >
                {showPassword ? (
                  <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                    <path d="M17.94 17.94A10.07 10.07 0 0 1 12 20c-7 0-11-8-11-8a18.45 18.45 0 0 1 5.06-5.94" />
                    <path d="M9.9 4.24A9.12 9.12 0 0 1 12 4c7 0 11 8 11 8a18.5 18.5 0 0 1-2.16 3.19" />
                    <line x1="1" y1="1" x2="23" y2="23" />
                  </svg>
                ) : (
                  <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                    <path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z" />
                    <circle cx="12" cy="12" r="3" />
                  </svg>
                )}
              </button>
            </div>
          </div>

          <button
            type="submit"
            className="btn btn-primary btn-full"
            disabled={submitting || isConfigError}
          >
            {submitting ? 'Creating account...' : 'Create Account'}
          </button>
        </form>

        <div className="auth-footer">
          <p className="muted-text">
            Already have access? <Link to="/login">Sign in</Link>
          </p>
        </div>
      </div>
    </div>
  );
}

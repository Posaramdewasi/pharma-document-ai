import { useState, type FormEvent } from 'react';
import { Link } from 'react-router-dom';

import { useAuth } from '../auth/useAuth';
import { ErrorAlert } from '../components/ui/ErrorAlert';

export function LoginPage() {
  const { status, errorMessage: authError, login } = useAuth();
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [showPassword, setShowPassword] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [formError, setFormError] = useState<string | null>(null);

  const handleSubmit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    setFormError(null);

    const cleanedEmail = email.trim();
    if (!cleanedEmail || !cleanedEmail.includes('@')) {
      setFormError('Please enter a valid work email address.');
      return;
    }
    if (!password) {
      setFormError('Please enter your password.');
      return;
    }

    setSubmitting(true);
    try {
      await login(cleanedEmail, password);
    } catch (err) {
      setFormError(
        err instanceof Error
          ? err.message
          : 'Unable to sign in. Please check your credentials.',
      );
    } finally {
      setSubmitting(false);
    }
  };

  const isConfigError = status === 'config_error';
  const displayedError =
    submitting || status === 'authenticated'
      ? null
      : formError ??
        (isConfigError || status === 'profile_error' || status === 'unauthenticated'
          ? authError
          : null);
  const alertTitle = isConfigError
    ? 'Configuration Error'
    : !formError && status === 'unauthenticated' && authError
      ? 'Session Notice'
      : 'Sign-in Failed';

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
          <h1>Sign in to your workspace</h1>
          <p className="muted-text">
            Access controlled pharmaceutical SOPs, specifications, and grounded AI search.
          </p>
        </div>

        {displayedError ? (
          <ErrorAlert
            title={alertTitle}
            message={displayedError}
            onDismiss={formError ? () => setFormError(null) : undefined}
          />
        ) : null}

        <form className="auth-form" onSubmit={(e) => void handleSubmit(e)} noValidate>
          <div className="form-field">
            <label htmlFor="login-email">Email address</label>
            <input
              id="login-email"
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
            <label htmlFor="login-password">Password</label>
            <div className="password-input-wrap">
              <input
                id="login-password"
                name="password"
                type={showPassword ? 'text' : 'password'}
                autoComplete="current-password"
                required
                disabled={submitting || isConfigError}
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder="Enter your password"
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
            {submitting ? 'Signing in...' : 'Sign In'}
          </button>
        </form>

        <div className="auth-footer">
          <p className="muted-text">
            Need an account? <Link to="/signup">Request access / Sign up</Link>
          </p>
        </div>
      </div>
    </div>
  );
}

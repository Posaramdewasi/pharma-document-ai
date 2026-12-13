import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from 'react';
import type { Session } from '@supabase/supabase-js';

import { fetchCurrentUserProfile } from '../api/auth';
import { EnvConfigurationError, getEnvConfig } from '../config/env';
import { normalizeApiError, setAuthExpiredHandler } from '../lib/apiClient';
import { getSupabaseClient } from '../lib/supabase';
import type { UserProfileResponse } from '../types/api';
import {
  AuthContext,
  type AuthContextValue,
  type AuthStatus,
  type SignupResult,
  UNPROVISIONED_PROVISIONING_NOTICE,
} from './authContextStore';
import {
  createProfileSyncCoordinator,
  formatLoginProfileError,
  type ProfileSyncCoordinator,
} from './profileSync';

interface AuthProviderProps {
  readonly children: ReactNode;
}

function getInitialConfigError(): string | null {
  try {
    getEnvConfig();
    return null;
  } catch (err) {
    return err instanceof EnvConfigurationError
      ? err.message
      : 'Invalid frontend environment configuration.';
  }
}

export function AuthProvider({ children }: AuthProviderProps) {
  const [initialConfigError] = useState<string | null>(() => getInitialConfigError());
  const [status, setStatus] = useState<AuthStatus>(() =>
    initialConfigError ? 'config_error' : 'loading',
  );
  const [session, setSession] = useState<Session | null>(null);
  const [profile, setProfile] = useState<UserProfileResponse | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(initialConfigError);
  const mountedRef = useRef(true);
  const coordinatorRef = useRef<ProfileSyncCoordinator | null>(null);

  const getCoordinator = useCallback((): ProfileSyncCoordinator => {
    if (coordinatorRef.current === null) {
      coordinatorRef.current = createProfileSyncCoordinator({
        fetchProfile: (accessToken) => fetchCurrentUserProfile(accessToken),
        normalizeError: normalizeApiError,
        onStateChange: (nextState) => {
          if (!mountedRef.current) {
            return;
          }
          setSession(nextState.session as Session | null);
          setProfile(nextState.profile);
          setErrorMessage(nextState.errorMessage);
          setStatus(nextState.status);
        },
        onSessionOnlyUpdate: (nextSession) => {
          if (!mountedRef.current) {
            return;
          }
          setSession(nextSession as Session);
        },
      });
    }
    return coordinatorRef.current;
  }, []);

  useEffect(() => {
    mountedRef.current = true;
    if (initialConfigError) {
      return () => {
        mountedRef.current = false;
      };
    }

    const supabase = getSupabaseClient();
    const coordinator = getCoordinator();

    setAuthExpiredHandler(() => {
      if (!mountedRef.current) {
        return;
      }
      coordinator.invalidate('unauthenticated', 'Your session expired. Please sign in again.');
      void supabase.auth.signOut().catch(() => undefined);
    });

    void supabase.auth
      .getSession()
      .then(({ data, error }) => {
        if (!mountedRef.current) {
          return;
        }
        if (error) {
          coordinator.invalidate('unauthenticated', error.message);
          return;
        }
        void coordinator.syncSession(data.session, { skipIfAlreadyLoaded: true });
      })
      .catch(() => {
        if (mountedRef.current) {
          coordinator.invalidate(
            'unauthenticated',
            'Unable to initialize authentication session.',
          );
        }
      });

    const { data: authListener } = supabase.auth.onAuthStateChange(
      (event, nextSession) => {
        if (!mountedRef.current) {
          return;
        }
        if (event === 'SIGNED_OUT' || !nextSession) {
          coordinator.invalidate('unauthenticated', null);
          return;
        }
        if (event === 'TOKEN_REFRESHED') {
          coordinator.updateSessionOnly(nextSession);
          return;
        }
        if (event === 'SIGNED_IN') {
          void coordinator.syncSession(nextSession, { skipIfAlreadyLoaded: true });
          return;
        }
        if (event === 'USER_UPDATED') {
          void coordinator.syncSession(nextSession, { force: true });
        }
      },
    );

    return () => {
      mountedRef.current = false;
      setAuthExpiredHandler(null);
      authListener.subscription.unsubscribe();
    };
  }, [getCoordinator, initialConfigError]);

  const login = useCallback(
    async (email: string, password: string): Promise<void> => {
      const supabase = getSupabaseClient();
      const coordinator = getCoordinator();
      const { data, error } = await supabase.auth.signInWithPassword({
        email: email.trim(),
        password,
      });
      if (error) {
        throw new Error(error.message);
      }
      if (!data.session) {
        throw new Error('Authentication succeeded without an active session.');
      }

      const outcome = await coordinator.syncSession(data.session);
      if (outcome.status === 'profile_error') {
        throw new Error(formatLoginProfileError(outcome.errorMessage));
      }
      if (outcome.status === 'unauthenticated') {
        throw new Error(
          outcome.errorMessage ?? 'Unable to verify your session. Please sign in again.',
        );
      }
      if (outcome.status === 'stale' && !coordinator.isAuthenticated()) {
        throw new Error('Sign-in was interrupted before profile loading completed.');
      }
    },
    [getCoordinator],
  );

  const signup = useCallback(
    async (
      email: string,
      password: string,
      fullName?: string,
    ): Promise<SignupResult> => {
      const supabase = getSupabaseClient();
      const coordinator = getCoordinator();
      const cleanedName = fullName?.trim();
      const { data, error } = await supabase.auth.signUp({
        email: email.trim(),
        password,
        options: cleanedName ? { data: { full_name: cleanedName } } : undefined,
      });
      if (error) {
        throw new Error(error.message);
      }

      if (data.session) {
        const outcome = await coordinator.syncSession(data.session);
        if (outcome.status === 'authenticated') {
          return {
            outcome: 'authenticated',
            message: 'Account verified and profile ready.',
          };
        }
        if (outcome.status === 'profile_error') {
          return {
            outcome: 'unprovisioned',
            message: formatLoginProfileError(outcome.errorMessage),
          };
        }
        return {
          outcome: 'unprovisioned',
          message: UNPROVISIONED_PROVISIONING_NOTICE,
        };
      }

      return {
        outcome: 'pending_verification',
        message: UNPROVISIONED_PROVISIONING_NOTICE,
      };
    },
    [getCoordinator],
  );

  const logout = useCallback(async (): Promise<void> => {
    const supabase = getSupabaseClient();
    const coordinator = getCoordinator();
    coordinator.invalidate('unauthenticated', null);
    try {
      await supabase.auth.signOut();
    } finally {
      if (mountedRef.current && coordinator.isAuthenticated()) {
        coordinator.invalidate('unauthenticated', null);
      }
    }
  }, [getCoordinator]);

  const refreshProfile = useCallback(async (): Promise<void> => {
    const supabase = getSupabaseClient();
    const coordinator = getCoordinator();
    setStatus('loading');
    const { data, error } = await supabase.auth.getSession();
    if (error || !data.session) {
      coordinator.invalidate('unauthenticated', error?.message ?? null);
      return;
    }
    await coordinator.syncSession(data.session, { force: true });
  }, [getCoordinator]);

  const value = useMemo<AuthContextValue>(
    () => ({
      status,
      session,
      profile,
      errorMessage,
      isAdmin: profile?.role === 'admin',
      login,
      signup,
      logout,
      refreshProfile,
    }),
    [status, session, profile, errorMessage, login, signup, logout, refreshProfile],
  );

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

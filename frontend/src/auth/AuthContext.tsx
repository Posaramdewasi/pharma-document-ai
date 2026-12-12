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
  const activeSyncId = useRef(0);

  const syncProfileForSession = useCallback(
    async (nextSession: Session | null): Promise<AuthStatus> => {
      const syncId = ++activeSyncId.current;
      if (!nextSession) {
        setSession(null);
        setProfile(null);
        setErrorMessage(null);
        setStatus('unauthenticated');
        return 'unauthenticated';
      }

      setSession(nextSession);
      setErrorMessage(null);

      try {
        const fetchedProfile = await fetchCurrentUserProfile(nextSession.access_token);
        if (syncId !== activeSyncId.current) {
          return 'loading';
        }
        setProfile(fetchedProfile);
        setStatus('authenticated');
        return 'authenticated';
      } catch (err) {
        if (syncId !== activeSyncId.current) {
          return 'loading';
        }
        const apiError = normalizeApiError(err);
        setProfile(null);

        if (apiError.isUnprovisionedProfile) {
          setErrorMessage(UNPROVISIONED_PROVISIONING_NOTICE);
          setStatus('unprovisioned');
          return 'unprovisioned';
        }

        if (apiError.isAuthError) {
          setSession(null);
          setErrorMessage(apiError.message);
          setStatus('unauthenticated');
          return 'unauthenticated';
        }

        setErrorMessage(apiError.message);
        setStatus('profile_error');
        return 'profile_error';
      }
    },
    [],
  );

  useEffect(() => {
    if (initialConfigError) {
      return;
    }

    const supabase = getSupabaseClient();
    let mounted = true;

    setAuthExpiredHandler(() => {
      if (!mounted) {
        return;
      }
      void supabase.auth.signOut().catch(() => undefined);
      setSession(null);
      setProfile(null);
      setErrorMessage('Your session expired. Please sign in again.');
      setStatus('unauthenticated');
    });

    void supabase.auth
      .getSession()
      .then(({ data, error }) => {
        if (!mounted) {
          return;
        }
        if (error) {
          setErrorMessage(error.message);
          setStatus('unauthenticated');
          return;
        }
        void syncProfileForSession(data.session);
      })
      .catch(() => {
        if (mounted) {
          setErrorMessage('Unable to initialize authentication session.');
          setStatus('unauthenticated');
        }
      });

    const { data: authListener } = supabase.auth.onAuthStateChange(
      (event, nextSession) => {
        if (!mounted) {
          return;
        }
        if (event === 'SIGNED_OUT' || !nextSession) {
          activeSyncId.current += 1;
          setSession(null);
          setProfile(null);
          setErrorMessage(null);
          setStatus('unauthenticated');
          return;
        }
        if (event === 'TOKEN_REFRESHED') {
          setSession(nextSession);
          return;
        }
        if (event === 'SIGNED_IN' || event === 'USER_UPDATED') {
          void syncProfileForSession(nextSession);
        }
      },
    );

    return () => {
      mounted = false;
      setAuthExpiredHandler(null);
      authListener.subscription.unsubscribe();
    };
  }, [initialConfigError, syncProfileForSession]);

  const login = useCallback(
    async (email: string, password: string): Promise<void> => {
      const supabase = getSupabaseClient();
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
      const nextStatus = await syncProfileForSession(data.session);
      if (nextStatus === 'profile_error') {
        throw new Error('Signed in, but unable to load your backend profile.');
      }
    },
    [syncProfileForSession],
  );

  const signup = useCallback(
    async (
      email: string,
      password: string,
      fullName?: string,
    ): Promise<SignupResult> => {
      const supabase = getSupabaseClient();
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
        const nextStatus = await syncProfileForSession(data.session);
        if (nextStatus === 'authenticated') {
          return {
            outcome: 'authenticated',
            message: 'Account verified and profile ready.',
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
    [syncProfileForSession],
  );

  const logout = useCallback(async (): Promise<void> => {
    const supabase = getSupabaseClient();
    activeSyncId.current += 1;
    try {
      await supabase.auth.signOut();
    } finally {
      setSession(null);
      setProfile(null);
      setErrorMessage(null);
      setStatus('unauthenticated');
    }
  }, []);

  const refreshProfile = useCallback(async (): Promise<void> => {
    const supabase = getSupabaseClient();
    setStatus('loading');
    const { data, error } = await supabase.auth.getSession();
    if (error || !data.session) {
      setSession(null);
      setProfile(null);
      setStatus('unauthenticated');
      return;
    }
    await syncProfileForSession(data.session);
  }, [syncProfileForSession]);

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

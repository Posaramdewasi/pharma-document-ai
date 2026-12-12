import { createContext } from 'react';
import type { Session } from '@supabase/supabase-js';

import type { UserProfileResponse } from '../types/api';

export const UNPROVISIONED_PROVISIONING_NOTICE =
  'Your account was created, but application access is pending administrator provisioning. Please contact your administrator.';

export type AuthStatus =
  | 'loading'
  | 'config_error'
  | 'unauthenticated'
  | 'unprovisioned'
  | 'profile_error'
  | 'authenticated';

export interface SignupResult {
  readonly outcome: 'authenticated' | 'unprovisioned' | 'pending_verification';
  readonly message: string;
}

export interface AuthContextValue {
  readonly status: AuthStatus;
  readonly session: Session | null;
  readonly profile: UserProfileResponse | null;
  readonly errorMessage: string | null;
  readonly isAdmin: boolean;
  login: (email: string, password: string) => Promise<void>;
  signup: (email: string, password: string, fullName?: string) => Promise<SignupResult>;
  logout: () => Promise<void>;
  refreshProfile: () => Promise<void>;
}

export const AuthContext = createContext<AuthContextValue | null>(null);

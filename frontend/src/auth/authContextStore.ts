import { createContext } from 'react';
import type { Session } from '@supabase/supabase-js';

import type { UserProfileResponse } from '../types/api';
import { type AuthStatus, UNPROVISIONED_PROVISIONING_NOTICE } from './profileSync';

export { type AuthStatus, UNPROVISIONED_PROVISIONING_NOTICE };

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

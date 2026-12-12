import { createClient, type SupabaseClient } from '@supabase/supabase-js';

import { getEnvConfig } from '../config/env';

let supabaseInstance: SupabaseClient | null = null;

/**
 * Return the singleton Supabase browser client configured strictly with the public anon key.
 * Backend `service_role` credentials are never permitted in frontend code.
 */
export function getSupabaseClient(): SupabaseClient {
  if (supabaseInstance === null) {
    const env = getEnvConfig();
    supabaseInstance = createClient(env.supabaseUrl, env.supabaseAnonKey, {
      auth: {
        persistSession: true,
        autoRefreshToken: true,
        detectSessionInUrl: true,
      },
    });
  }
  return supabaseInstance;
}

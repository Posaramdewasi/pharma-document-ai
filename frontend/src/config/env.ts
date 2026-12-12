/**
 * Validated public frontend environment configuration.
 *
 * Security invariant: Only public client variables (`VITE_*`) belong here.
 * Backend secrets such as `SUPABASE_SERVICE_ROLE_KEY` must never exist in
 * frontend configuration or runtime bundles.
 */

export interface FrontendEnvConfig {
  readonly supabaseUrl: string;
  readonly supabaseAnonKey: string;
  readonly apiBaseUrl: string;
}

export class EnvConfigurationError extends Error {
  readonly missingOrInvalid: readonly string[];

  constructor(message: string, missingOrInvalid: readonly string[] = []) {
    super(message);
    this.name = 'EnvConfigurationError';
    this.missingOrInvalid = missingOrInvalid;
  }
}

function validateHttpUrl(
  raw: unknown,
  fieldName: string,
  allowPath: boolean,
): string {
  if (typeof raw !== 'string' || !raw.trim()) {
    throw new EnvConfigurationError(`${fieldName} is required.`, [fieldName]);
  }
  const trimmed = raw.trim();
  let parsed: URL;
  try {
    parsed = new URL(trimmed);
  } catch {
    throw new EnvConfigurationError(
      `${fieldName} must be a valid http:// or https:// URL.`,
      [fieldName],
    );
  }

  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    throw new EnvConfigurationError(
      `${fieldName} must use http:// or https://.`,
      [fieldName],
    );
  }

  if (!allowPath && (parsed.pathname !== '/' || parsed.search || parsed.hash)) {
    throw new EnvConfigurationError(
      `${fieldName} must be an origin URL without path, query, or fragment.`,
      [fieldName],
    );
  }

  return trimmed.replace(/\/+$/, '');
}

function validatePublicKey(raw: unknown, fieldName: string): string {
  if (typeof raw !== 'string' || !raw.trim()) {
    throw new EnvConfigurationError(`${fieldName} is required.`, [fieldName]);
  }
  const trimmed = raw.trim();
  if (/\s/.test(trimmed)) {
    throw new EnvConfigurationError(
      `${fieldName} must not contain whitespace characters.`,
      [fieldName],
    );
  }
  return trimmed;
}

let cachedEnv: FrontendEnvConfig | null = null;

export function loadFrontendEnv(
  source: Record<string, unknown> = import.meta.env,
): FrontendEnvConfig {
  const errors: string[] = [];
  const invalidFields: string[] = [];

  let supabaseUrl = '';
  let supabaseAnonKey = '';
  let apiBaseUrl = '';

  try {
    supabaseUrl = validateHttpUrl(source.VITE_SUPABASE_URL, 'VITE_SUPABASE_URL', false);
  } catch (err) {
    errors.push(err instanceof Error ? err.message : 'VITE_SUPABASE_URL is invalid.');
    invalidFields.push('VITE_SUPABASE_URL');
  }

  try {
    supabaseAnonKey = validatePublicKey(
      source.VITE_SUPABASE_ANON_KEY,
      'VITE_SUPABASE_ANON_KEY',
    );
  } catch (err) {
    errors.push(
      err instanceof Error ? err.message : 'VITE_SUPABASE_ANON_KEY is invalid.',
    );
    invalidFields.push('VITE_SUPABASE_ANON_KEY');
  }

  try {
    apiBaseUrl = validateHttpUrl(source.VITE_API_BASE_URL, 'VITE_API_BASE_URL', true);
  } catch (err) {
    errors.push(err instanceof Error ? err.message : 'VITE_API_BASE_URL is invalid.');
    invalidFields.push('VITE_API_BASE_URL');
  }

  if (errors.length > 0) {
    throw new EnvConfigurationError(
      `Invalid frontend configuration: ${errors.join(' ')}`,
      invalidFields,
    );
  }

  return {
    supabaseUrl,
    supabaseAnonKey,
    apiBaseUrl,
  };
}

export function getEnvConfig(): FrontendEnvConfig {
  if (cachedEnv === null) {
    cachedEnv = loadFrontendEnv();
  }
  return cachedEnv;
}

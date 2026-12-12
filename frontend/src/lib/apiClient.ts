import axios, {
  AxiosHeaders,
  type AxiosError,
  type AxiosInstance,
  type InternalAxiosRequestConfig,
} from 'axios';

import { getEnvConfig } from '../config/env';
import { getSupabaseClient } from './supabase';

export const UNPROVISIONED_PROFILE_DETAIL = 'User profile is not provisioned.';

export class ApiError extends Error {
  readonly status: number;
  readonly isNetworkError: boolean;
  readonly isAuthError: boolean;
  readonly isUnprovisionedProfile: boolean;
  readonly isForbidden: boolean;
  readonly isNotFound: boolean;
  readonly isValidationError: boolean;
  readonly isServiceUnavailable: boolean;

  constructor(
    message: string,
    options: {
      status: number;
      isNetworkError?: boolean;
      isUnprovisionedProfile?: boolean;
    },
  ) {
    super(message);
    this.name = 'ApiError';
    this.status = options.status;
    this.isNetworkError = Boolean(options.isNetworkError);
    this.isAuthError = options.status === 401;
    this.isUnprovisionedProfile = Boolean(options.isUnprovisionedProfile);
    this.isForbidden = options.status === 403;
    this.isNotFound = options.status === 404;
    this.isValidationError = options.status === 400 || options.status === 422;
    this.isServiceUnavailable = options.status === 503;
  }
}

interface RetryableRequestConfig extends InternalAxiosRequestConfig {
  _retriedAfterRefresh?: boolean;
  _skipAuthRefresh?: boolean;
}

type AuthExpiredCallback = () => void;

let authExpiredCallback: AuthExpiredCallback | null = null;
let sharedRefreshPromise: Promise<string | null> | null = null;
let clientInstance: AxiosInstance | null = null;

export function setAuthExpiredHandler(handler: AuthExpiredCallback | null): void {
  authExpiredCallback = handler;
}

interface FastApiValidationItem {
  loc?: unknown[];
  msg?: unknown;
}

function extractBackendDetail(data: unknown): string | null {
  if (typeof data !== 'object' || data === null) {
    return null;
  }
  const detail = (data as { detail?: unknown }).detail;
  if (typeof detail === 'string' && detail.trim()) {
    return detail.trim();
  }
  if (Array.isArray(detail) && detail.length > 0) {
    const messages = detail
      .map((item) => {
        if (typeof item === 'object' && item !== null) {
          const entry = item as FastApiValidationItem;
          const msg = typeof entry.msg === 'string' ? entry.msg.trim() : '';
          const loc = Array.isArray(entry.loc)
            ? entry.loc.filter((part) => part !== 'body').join('.')
            : '';
          if (msg) {
            return loc ? `${loc}: ${msg}` : msg;
          }
        }
        return '';
      })
      .filter(Boolean);
    if (messages.length > 0) {
      return messages.join('; ');
    }
  }
  return null;
}

export function normalizeApiError(error: unknown): ApiError {
  if (error instanceof ApiError) {
    return error;
  }

  if (axios.isAxiosError(error)) {
    const axiosErr = error as AxiosError<unknown>;
    if (!axiosErr.response) {
      const msg =
        axiosErr.code === 'ECONNABORTED'
          ? 'The request timed out. Please try again.'
          : 'Unable to reach the backend service. Please verify connectivity and try again.';
      return new ApiError(msg, { status: 0, isNetworkError: true });
    }

    const status = axiosErr.response.status;
    const rawDetail = extractBackendDetail(axiosErr.response.data);
    const isUnprovisioned =
      status === 401 && rawDetail === UNPROVISIONED_PROFILE_DETAIL;

    if (rawDetail) {
      return new ApiError(rawDetail, {
        status,
        isUnprovisionedProfile: isUnprovisioned,
      });
    }

    switch (status) {
      case 401:
        return new ApiError('Your session is invalid or has expired. Please sign in again.', {
          status,
        });
      case 403:
        return new ApiError('You do not have permission to perform this action.', {
          status,
        });
      case 404:
        return new ApiError('The requested resource was not found.', { status });
      case 422:
        return new ApiError('The submitted input failed validation.', { status });
      case 503:
        return new ApiError(
          'Service is temporarily unavailable. Please try again shortly.',
          { status },
        );
      default:
        return new ApiError(`Request failed (HTTP ${status}).`, { status });
    }
  }

  return new ApiError('An unexpected client error occurred.', { status: 0 });
}

async function refreshAccessTokenOnce(): Promise<string | null> {
  if (sharedRefreshPromise !== null) {
    return sharedRefreshPromise;
  }

  sharedRefreshPromise = (async () => {
    try {
      const supabase = getSupabaseClient();
      const { data, error } = await supabase.auth.refreshSession();
      if (error || !data.session?.access_token) {
        return null;
      }
      return data.session.access_token;
    } catch {
      return null;
    } finally {
      sharedRefreshPromise = null;
    }
  })();

  return sharedRefreshPromise;
}

function attachBearerHeader(
  config: InternalAxiosRequestConfig,
  accessToken: string,
): InternalAxiosRequestConfig {
  const headers = AxiosHeaders.from(config.headers);
  headers.set('Authorization', `Bearer ${accessToken}`);
  config.headers = headers;
  return config;
}

export function getApiClient(): AxiosInstance {
  if (clientInstance !== null) {
    return clientInstance;
  }

  const env = getEnvConfig();
  const instance = axios.create({
    baseURL: env.apiBaseUrl,
    timeout: 30_000,
    headers: {
      Accept: 'application/json',
    },
  });

  instance.interceptors.request.use(async (config) => {
    const existingAuth = AxiosHeaders.from(config.headers).get('Authorization');
    if (existingAuth) {
      return config;
    }

    const { data } = await getSupabaseClient().auth.getSession();
    const token = data.session?.access_token;
    if (token) {
      attachBearerHeader(config, token);
    }
    return config;
  });

  instance.interceptors.response.use(
    (response) => response,
    async (error: unknown) => {
      if (!axios.isAxiosError(error) || !error.response || !error.config) {
        return Promise.reject(normalizeApiError(error));
      }

      const originalConfig = error.config as RetryableRequestConfig;
      const status = error.response.status;
      const detail = extractBackendDetail(error.response.data);
      const isUnprovisioned =
        status === 401 && detail === UNPROVISIONED_PROFILE_DETAIL;

      // Never retry unprovisioned profiles or already-retried requests.
      if (
        status === 401 &&
        !isUnprovisioned &&
        !originalConfig._retriedAfterRefresh &&
        !originalConfig._skipAuthRefresh
      ) {
        originalConfig._retriedAfterRefresh = true;
        const freshToken = await refreshAccessTokenOnce();
        if (freshToken) {
          attachBearerHeader(originalConfig, freshToken);
          return instance.request(originalConfig);
        }
        authExpiredCallback?.();
      } else if (status === 401 && !isUnprovisioned && originalConfig._retriedAfterRefresh) {
        authExpiredCallback?.();
      }

      return Promise.reject(normalizeApiError(error));
    },
  );

  clientInstance = instance;
  return clientInstance;
}

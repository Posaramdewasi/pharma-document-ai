export const PROFILE_FETCH_MAX_RETRIES = 2;
export const PROFILE_FETCH_RETRY_BASE_MS = 600;

export interface ProfileRetryOptions {
  readonly maxRetries?: number;
  readonly baseDelayMs?: number;
  readonly sleepFn?: (ms: number) => Promise<void>;
}

function defaultSleep(ms: number): Promise<void> {
  return new Promise((resolve) => {
    setTimeout(resolve, ms);
  });
}

/**
 * Only transient network errors, timeouts (`status === 0`), and gateway/cold-start
 * unavailability (`502`, `503`, `504`) are retryable for `GET /api/v1/auth/me`.
 * Client/auth failures (`401`, `403`, `400`, `404`, `422`) and `500` are never retried.
 */
export function isRetryableProfileFetchError(error: unknown): boolean {
  if (typeof error !== 'object' || error === null) {
    return false;
  }

  const candidate = error as { status?: unknown; isNetworkError?: unknown };
  if (candidate.isNetworkError === true || candidate.status === 0) {
    return true;
  }

  return candidate.status === 502 || candidate.status === 503 || candidate.status === 504;
}

export async function retryProfileFetch<T>(
  operation: () => Promise<T>,
  options: ProfileRetryOptions = {},
): Promise<T> {
  const maxRetries = options.maxRetries ?? PROFILE_FETCH_MAX_RETRIES;
  const baseDelayMs = options.baseDelayMs ?? PROFILE_FETCH_RETRY_BASE_MS;
  const sleepFn = options.sleepFn ?? defaultSleep;

  if (maxRetries < 0) {
    throw new Error('maxRetries must be non-negative.');
  }

  let attempt = 0;
  while (true) {
    try {
      return await operation();
    } catch (error) {
      if (!isRetryableProfileFetchError(error) || attempt >= maxRetries) {
        throw error;
      }
      const delayMs = Math.min(baseDelayMs * 2 ** attempt, 2500);
      attempt += 1;
      await sleepFn(delayMs);
    }
  }
}

import assert from 'node:assert/strict';
import test from 'node:test';

import {
  isRetryableProfileFetchError,
  retryProfileFetch,
} from '../src/api/profileRetry.ts';
import {
  createProfileSyncCoordinator,
  formatLoginProfileError,
  type NormalizedProfileErrorLike,
  type ProfileSyncState,
  type SessionLike,
  UNPROVISIONED_PROVISIONING_NOTICE,
} from '../src/auth/profileSync.ts';
import type { UserProfileResponse } from '../src/types/api.ts';

function makeSession(userId: string, accessToken: string): SessionLike {
  return {
    access_token: accessToken,
    user: { id: userId },
  };
}

function makeProfile(userId: string, role: 'admin' | 'employee' = 'employee'): UserProfileResponse {
  return {
    id: userId,
    full_name: 'Test User',
    role,
    created_at: '2026-12-13T00:00:00Z',
    updated_at: '2026-12-13T00:00:00Z',
  };
}

function makeDeferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

function normalizeTestError(err: unknown): NormalizedProfileErrorLike {
  if (typeof err === 'object' && err !== null && 'status' in err && 'message' in err) {
    const e = err as { status: number; message: string; isUnprovisionedProfile?: boolean };
    return {
      status: e.status,
      message: e.message,
      isAuthError: e.status === 401,
      isUnprovisionedProfile: Boolean(e.isUnprovisionedProfile),
    };
  }
  return {
    status: 0,
    message: err instanceof Error ? err.message : 'Unknown error',
    isAuthError: false,
    isUnprovisionedProfile: false,
  };
}

test('SIGNED_IN plus login() deduplicates concurrent /auth/me calls and preserves success', async () => {
  const userId = '024523a3-79c2-4397-b00c-0b678119d86e';
  const session = makeSession(userId, 'tok-session-1');
  const deferred = makeDeferred<UserProfileResponse>();
  let fetchCalls = 0;
  let latestState: ProfileSyncState | null = null;

  const coordinator = createProfileSyncCoordinator({
    fetchProfile: async () => {
      fetchCalls += 1;
      return deferred.promise;
    },
    normalizeError: normalizeTestError,
    onStateChange: (next) => {
      latestState = next;
    },
  });

  // Simulate Supabase SIGNED_IN firing first, then login() calling syncSession concurrently.
  const signedInPromise = coordinator.syncSession(session, { skipIfAlreadyLoaded: true });
  const loginPromise = coordinator.syncSession(session);

  assert.equal(fetchCalls, 1);

  deferred.resolve(makeProfile(userId, 'employee'));
  const [signedInResult, loginResult] = await Promise.all([signedInPromise, loginPromise]);

  assert.equal(signedInResult.status, 'authenticated');
  assert.equal(loginResult.status, 'authenticated');
  assert.equal(loginResult.deduplicated, true);
  assert.equal(latestState?.status, 'authenticated');
  assert.equal(latestState?.profile?.id, userId);

  // Subsequent redundant SIGNED_IN for same loaded user reuses loaded state without extra fetch.
  const extraResult = await coordinator.syncSession(session, { skipIfAlreadyLoaded: true });
  assert.equal(extraResult.status, 'authenticated');
  assert.equal(extraResult.deduplicated, true);
  assert.equal(fetchCalls, 1);
});

test('failed profile sync propagates detailed diagnostic message instead of masked string', async () => {
  const userId = '024523a3-79c2-4397-b00c-0b678119d86e';
  const session = makeSession(userId, 'tok-timeout');
  let latestState: ProfileSyncState | null = null;

  const coordinator = createProfileSyncCoordinator({
    fetchProfile: async () => {
      throw { status: 503, message: 'Service is temporarily unavailable. Please try again shortly.' };
    },
    normalizeError: normalizeTestError,
    onStateChange: (next) => {
      latestState = next;
    },
  });

  const outcome = await coordinator.syncSession(session);
  assert.equal(outcome.status, 'profile_error');
  assert.equal(
    outcome.errorMessage,
    'Service is temporarily unavailable. Please try again shortly.',
  );
  assert.equal(latestState?.status, 'profile_error');
  assert.equal(
    formatLoginProfileError(outcome.errorMessage),
    'Signed in, but unable to load your backend profile: Service is temporarily unavailable. Please try again shortly.',
  );
});

test('stale request for older session cannot overwrite newer session state', async () => {
  const oldUser = '11111111-1111-1111-1111-111111111111';
  const newUser = '22222222-2222-2222-2222-222222222222';
  const oldDeferred = makeDeferred<UserProfileResponse>();
  const newDeferred = makeDeferred<UserProfileResponse>();
  let latestState: ProfileSyncState | null = null;

  const coordinator = createProfileSyncCoordinator({
    fetchProfile: async (token) => (token === 'tok-old' ? oldDeferred.promise : newDeferred.promise),
    normalizeError: normalizeTestError,
    onStateChange: (next) => {
      latestState = next;
    },
  });

  const oldPromise = coordinator.syncSession(makeSession(oldUser, 'tok-old'));
  const newPromise = coordinator.syncSession(makeSession(newUser, 'tok-new'));

  newDeferred.resolve(makeProfile(newUser, 'admin'));
  const newResult = await newPromise;
  assert.equal(newResult.status, 'authenticated');
  assert.equal(latestState?.profile?.id, newUser);
  assert.equal(latestState?.profile?.role, 'admin');

  // Even after old request resolves later, it must be ignored as stale.
  oldDeferred.resolve(makeProfile(oldUser, 'employee'));
  const oldResult = await oldPromise;
  assert.equal(oldResult.status, 'stale');
  assert.equal(latestState?.profile?.id, newUser);
  assert.equal(latestState?.profile?.role, 'admin');
});

test('logout invalidates in-flight profile request', async () => {
  const userId = '024523a3-79c2-4397-b00c-0b678119d86e';
  const deferred = makeDeferred<UserProfileResponse>();
  let latestState: ProfileSyncState | null = null;

  const coordinator = createProfileSyncCoordinator({
    fetchProfile: async () => deferred.promise,
    normalizeError: normalizeTestError,
    onStateChange: (next) => {
      latestState = next;
    },
  });

  const pendingSync = coordinator.syncSession(makeSession(userId, 'tok-active'));
  coordinator.invalidate('unauthenticated', null);

  deferred.resolve(makeProfile(userId, 'employee'));
  const outcome = await pendingSync;

  assert.equal(outcome.status, 'stale');
  assert.equal(coordinator.isAuthenticated(), false);
  assert.equal(latestState?.status, 'unauthenticated');
  assert.equal(latestState?.profile, null);
  assert.equal(latestState?.session, null);
});

test('session expiry invalidates in-flight profile request and preserves expiry message', async () => {
  const userId = '024523a3-79c2-4397-b00c-0b678119d86e';
  const deferred = makeDeferred<UserProfileResponse>();
  let latestState: ProfileSyncState | null = null;

  const coordinator = createProfileSyncCoordinator({
    fetchProfile: async () => deferred.promise,
    normalizeError: normalizeTestError,
    onStateChange: (next) => {
      latestState = next;
    },
  });

  const pendingSync = coordinator.syncSession(makeSession(userId, 'tok-expiring'));
  coordinator.invalidate('unauthenticated', 'Your session expired. Please sign in again.');

  deferred.resolve(makeProfile(userId, 'employee'));
  const outcome = await pendingSync;

  assert.equal(outcome.status, 'stale');
  assert.equal(latestState?.status, 'unauthenticated');
  assert.equal(latestState?.errorMessage, 'Your session expired. Please sign in again.');
});

test('unprovisioned 401 never maps to authenticated or profile_error', async () => {
  const userId = '33333333-3333-3333-3333-333333333333';
  let latestState: ProfileSyncState | null = null;

  const coordinator = createProfileSyncCoordinator({
    fetchProfile: async () => {
      throw {
        status: 401,
        message: 'User profile is not provisioned.',
        isUnprovisionedProfile: true,
      };
    },
    normalizeError: normalizeTestError,
    onStateChange: (next) => {
      latestState = next;
    },
  });

  const outcome = await coordinator.syncSession(makeSession(userId, 'tok-unprov'));
  assert.equal(outcome.status, 'unprovisioned');
  assert.equal(outcome.errorMessage, UNPROVISIONED_PROVISIONING_NOTICE);
  assert.equal(latestState?.status, 'unprovisioned');
  assert.equal(latestState?.profile, null);
});

test('retryProfileFetch retries transient network/503 errors within limit and recovers', async () => {
  let attempts = 0;
  const delays: number[] = [];

  const result = await retryProfileFetch(
    async () => {
      attempts += 1;
      if (attempts === 1) {
        throw { status: 0, isNetworkError: true, message: 'The request timed out.' };
      }
      if (attempts === 2) {
        throw { status: 503, isNetworkError: false, message: 'Service unavailable.' };
      }
      return makeProfile('024523a3-79c2-4397-b00c-0b678119d86e', 'employee');
    },
    {
      maxRetries: 2,
      baseDelayMs: 600,
      sleepFn: async (ms) => {
        delays.push(ms);
      },
    },
  );

  assert.equal(attempts, 3);
  assert.deepEqual(delays, [600, 1200]);
  assert.equal(result.role, 'employee');

  // Exhausting retry limit stops cleanly after maxRetries + 1 attempts.
  let exhaustedCalls = 0;
  await assert.rejects(
    () =>
      retryProfileFetch(
        async () => {
          exhaustedCalls += 1;
          throw { status: 502, message: 'Bad Gateway' };
        },
        { maxRetries: 2, baseDelayMs: 10, sleepFn: async () => undefined },
      ),
    (err: { status: number }) => err.status === 502,
  );
  assert.equal(exhaustedCalls, 3);
});

test('retryProfileFetch never retries 401, 403, 400, 422, or 500 errors', async () => {
  for (const status of [400, 401, 403, 404, 422, 500]) {
    let attempts = 0;
    assert.equal(isRetryableProfileFetchError({ status }), false);
    await assert.rejects(
      () =>
        retryProfileFetch(
          async () => {
            attempts += 1;
            throw { status, message: `HTTP ${status}` };
          },
          { maxRetries: 2, sleepFn: async () => undefined },
        ),
      (err: { status: number }) => err.status === status,
    );
    assert.equal(attempts, 1, `Expected zero retries for HTTP ${status}`);
  }
});

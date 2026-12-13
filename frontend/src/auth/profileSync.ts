import type { UserProfileResponse } from '../types/api.ts';

export const UNPROVISIONED_PROVISIONING_NOTICE =
  'Your account was created, but application access is pending administrator provisioning. Please contact your administrator.';

export type AuthStatus =
  | 'loading'
  | 'config_error'
  | 'unauthenticated'
  | 'unprovisioned'
  | 'profile_error'
  | 'authenticated';

export interface SessionLike {
  readonly access_token: string;
  readonly user: {
    readonly id: string;
  };
}

export interface NormalizedProfileErrorLike {
  readonly status: number;
  readonly message: string;
  readonly isAuthError: boolean;
  readonly isUnprovisionedProfile: boolean;
}

export interface ProfileSyncState {
  readonly status: AuthStatus;
  readonly session: SessionLike | null;
  readonly profile: UserProfileResponse | null;
  readonly errorMessage: string | null;
}

export interface ProfileSyncResult {
  readonly status: AuthStatus | 'stale';
  readonly errorMessage: string | null;
  readonly deduplicated: boolean;
}

export interface SyncSessionOptions {
  readonly force?: boolean;
  readonly skipIfAlreadyLoaded?: boolean;
}

export interface ProfileSyncCoordinatorDeps {
  readonly fetchProfile: (accessToken: string) => Promise<UserProfileResponse>;
  readonly normalizeError: (error: unknown) => NormalizedProfileErrorLike;
  readonly onStateChange: (nextState: ProfileSyncState) => void;
  readonly onSessionOnlyUpdate?: (session: SessionLike) => void;
}

export interface ProfileSyncCoordinator {
  syncSession: (
    nextSession: SessionLike | null,
    options?: SyncSessionOptions,
  ) => Promise<ProfileSyncResult>;
  invalidate: (status?: 'unauthenticated' | 'loading', errorMessage?: string | null) => void;
  updateSessionOnly: (nextSession: SessionLike) => void;
  getGeneration: () => number;
  isAuthenticated: () => boolean;
}

export function formatLoginProfileError(detail: string | null): string {
  const prefix = 'Signed in, but unable to load your backend profile';
  if (!detail || !detail.trim()) {
    return `${prefix}.`;
  }
  const cleanDetail = detail.trim();
  if (cleanDetail.toLowerCase().startsWith(prefix.toLowerCase())) {
    return cleanDetail;
  }
  return `${prefix}: ${cleanDetail}`;
}

/**
 * Coordinates single-flight backend profile synchronization so concurrent `login()`
 * and `SIGNED_IN` events reuse the active `/api/v1/auth/me` call, while `logout()`,
 * session expiration, and newer sessions safely invalidate stale in-flight results.
 */
export function createProfileSyncCoordinator(
  deps: ProfileSyncCoordinatorDeps,
): ProfileSyncCoordinator {
  let generation = 0;
  let currentStatus: AuthStatus = 'loading';
  let loadedUserId: string | null = null;
  let inFlight: {
    readonly userId: string;
    readonly accessToken: string;
    readonly generation: number;
    readonly promise: Promise<ProfileSyncResult>;
  } | null = null;

  const commitState = (nextState: ProfileSyncState) => {
    currentStatus = nextState.status;
    deps.onStateChange(nextState);
  };

  const invalidate = (
    nextStatus: 'unauthenticated' | 'loading' = 'unauthenticated',
    errorMessage: string | null = null,
  ) => {
    generation += 1;
    inFlight = null;
    loadedUserId = null;
    commitState({
      status: nextStatus,
      session: null,
      profile: null,
      errorMessage,
    });
  };

  const updateSessionOnly = (nextSession: SessionLike) => {
    deps.onSessionOnlyUpdate?.(nextSession);
  };

  const syncSession = async (
    nextSession: SessionLike | null,
    options: SyncSessionOptions = {},
  ): Promise<ProfileSyncResult> => {
    if (!nextSession) {
      invalidate('unauthenticated', null);
      return {
        status: 'unauthenticated',
        errorMessage: null,
        deduplicated: false,
      };
    }

    if (
      options.skipIfAlreadyLoaded &&
      !options.force &&
      currentStatus === 'authenticated' &&
      loadedUserId === nextSession.user.id &&
      (inFlight === null || inFlight.userId === nextSession.user.id)
    ) {
      updateSessionOnly(nextSession);
      return {
        status: 'authenticated',
        errorMessage: null,
        deduplicated: true,
      };
    }

    if (
      inFlight !== null &&
      inFlight.userId === nextSession.user.id &&
      inFlight.accessToken === nextSession.access_token
    ) {
      const sharedResult = await inFlight.promise;
      return {
        status: sharedResult.status,
        errorMessage: sharedResult.errorMessage,
        deduplicated: true,
      };
    }

    const syncGen = ++generation;
    const isDifferentUser = loadedUserId !== null && loadedUserId !== nextSession.user.id;
    if (isDifferentUser) {
      loadedUserId = null;
    }

    deps.onSessionOnlyUpdate?.(nextSession);

    const promise = (async (): Promise<ProfileSyncResult> => {
      try {
        const fetchedProfile = await deps.fetchProfile(nextSession.access_token);
        if (syncGen !== generation) {
          return {
            status: 'stale',
            errorMessage: null,
            deduplicated: false,
          };
        }

        loadedUserId = nextSession.user.id;
        commitState({
          status: 'authenticated',
          session: nextSession,
          profile: fetchedProfile,
          errorMessage: null,
        });
        return {
          status: 'authenticated',
          errorMessage: null,
          deduplicated: false,
        };
      } catch (err) {
        if (syncGen !== generation) {
          return {
            status: 'stale',
            errorMessage: null,
            deduplicated: false,
          };
        }

        const apiError = deps.normalizeError(err);
        loadedUserId = null;

        if (apiError.isUnprovisionedProfile) {
          commitState({
            status: 'unprovisioned',
            session: nextSession,
            profile: null,
            errorMessage: UNPROVISIONED_PROVISIONING_NOTICE,
          });
          return {
            status: 'unprovisioned',
            errorMessage: UNPROVISIONED_PROVISIONING_NOTICE,
            deduplicated: false,
          };
        }

        if (apiError.isAuthError) {
          commitState({
            status: 'unauthenticated',
            session: null,
            profile: null,
            errorMessage: apiError.message,
          });
          return {
            status: 'unauthenticated',
            errorMessage: apiError.message,
            deduplicated: false,
          };
        }

        commitState({
          status: 'profile_error',
          session: nextSession,
          profile: null,
          errorMessage: apiError.message,
        });
        return {
          status: 'profile_error',
          errorMessage: apiError.message,
          deduplicated: false,
        };
      } finally {
        if (inFlight !== null && inFlight.generation === syncGen) {
          inFlight = null;
        }
      }
    })();

    inFlight = {
      userId: nextSession.user.id,
      accessToken: nextSession.access_token,
      generation: syncGen,
      promise,
    };

    return promise;
  };

  return {
    syncSession,
    invalidate,
    updateSessionOnly,
    getGeneration: () => generation,
    isAuthenticated: () => currentStatus === 'authenticated',
  };
}

import { getApiClient } from '../lib/apiClient';
import type { UserProfileResponse } from '../types/api';
import { type ProfileRetryOptions, retryProfileFetch } from './profileRetry';

export async function fetchCurrentUserProfile(
  accessToken?: string,
  retryOptions?: ProfileRetryOptions,
): Promise<UserProfileResponse> {
  const client = getApiClient();
  const headers = accessToken ? { Authorization: `Bearer ${accessToken}` } : undefined;
  return retryProfileFetch(async () => {
    const response = await client.get<UserProfileResponse>('/api/v1/auth/me', {
      headers,
    });
    return response.data;
  }, retryOptions);
}

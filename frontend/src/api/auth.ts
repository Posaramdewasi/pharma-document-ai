import { getApiClient } from '../lib/apiClient';
import type { UserProfileResponse } from '../types/api';

export async function fetchCurrentUserProfile(
  accessToken?: string,
): Promise<UserProfileResponse> {
  const client = getApiClient();
  const headers = accessToken ? { Authorization: `Bearer ${accessToken}` } : undefined;
  const response = await client.get<UserProfileResponse>('/api/v1/auth/me', {
    headers,
  });
  return response.data;
}
